"""Tests for the Stage 2 selector diagnostic (ctle_v2_selector.py).

Two small label runs are written with a fake measure function on a known
score surface: a Stage 1b run (base, extended and stress scenarios) and a
Stage 2 label run (continuous and stress-drift). A fake per-scenario
function stands in for the selector, so every regret, baseline and gate value
can be worked out by hand. One test runs the real per-scenario function on
one scenario (without the slow oracle).
"""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from serdes_sim import ctle_physics_v2 as physics
from serdes_sim import ctle_v2_selector as selector
from serdes_sim import ctle_v2_validation_labels as labels
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import (
    CandidateEvaluationV2,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CrosstalkImpairment,
    coarse_to_fine_search_v2,
)

# The evaluator settings of the label runs.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# The 1715-candidate catalog, its IDs and the reference CTLE's column.
CATALOG = diag.stage1b_catalog(CONFIG.shelf_zero)
CATALOG_IDS = tuple(candidate.candidate_id for candidate in CATALOG)
REFERENCE_COLUMN = CATALOG_IDS.index(physics.REFERENCE_A_ID)
# The codes (shelf, low, mid, high) of the reference CTLE and of a far target.
REFERENCE_CODES = (0, 2, 2, 2)
FAR_TARGET = (2, -2, 2, 2)
# The candidate whose label the "invalid" fake measure marks invalid.
INVALID_ID = "ctle-S4-L4-M4-H4"


def _score(scenario, codes):
    """Known label surface: 20 dB minus loss / 4 minus the squared code distance to a target.

    The target is the reference CTLE without aggressors and FAR_TARGET with
    them, so the reference CTLE's regret is 0 or 2**2 + 4**2 = 20 dB.
    """
    target = REFERENCE_CODES if scenario.crosstalk is None else FAR_TARGET
    distance = sum((code - goal) ** 2 for code, goal in zip(codes, target))
    return 20.0 - scenario.loss_db / 4 - distance


def _evaluation(candidate_id, snr):
    """A minimal synthetic measurement; an invalid one when snr is -inf."""
    valid = bool(np.isfinite(snr))
    return CandidateEvaluationV2(
        candidate_id=candidate_id,
        per_eye_snr_db=(snr, snr, snr) if valid else (float("nan"),) * 3,
        minimum_eye_snr_db=snr,
        training_mse=0.0,
        sampling_offset_ui=0.1,
        timing_locked=True,
        decision_errors=0,
        measured_symbols=1000,
        valid=valid,
        invalid_reason=None if valid else "fake invalid measurement",
    )


def _measure(profile, scenario, config):
    """Fake measure function: the whole catalog, in catalog order, on the known surface."""
    return tuple(_evaluation(c.candidate_id, _score(scenario, c.indices)) for c in CATALOG)


def _measure_with_invalid(profile, scenario, config):
    """The same surface, with one candidate's measurement invalid."""
    return tuple(
        _evaluation(c.candidate_id, float("-inf") if c.candidate_id == INVALID_ID else _score(scenario, c.indices))
        for c in CATALOG
    )


def _stage1b_subset():
    """Ten Stage 1b scenarios: six extended (three losses, with and without aggressors), two base, two stress."""
    wanted = {f"ext-loss-{loss}-skin-065-noise-low-xt-{xt}" for loss in (12, 20, 28) for xt in ("none", "icn3")}
    wanted |= set(diag.STRESS_CENTER_IDS)
    wanted |= {f"stress-rlm-{center}" for center in diag.STRESS_CENTER_IDS}
    return tuple(item for item in diag.diagnostic_scenarios(CONFIG) if item.scenario_id in wanted)


def _labels_subset():
    """Three Stage 2 scenarios: a continuous one with aggressors, one without, and a stress-drift one."""
    items = labels.label_scenarios(CONFIG)
    continuous = [item for item in items if item.family == "continuous"]
    with_xt = next(item for item in continuous if item.scenario.crosstalk is not None)
    without_xt = next(item for item in continuous if item.scenario.crosstalk is None)
    drift = next(item for item in items if item.family == "stress-drift")
    return (with_xt, without_xt, drift)


@pytest.fixture(scope="module")
def label_runs(tmp_path_factory):
    """Paths of the two fake label runs (profiles P1 and P4)."""
    root = tmp_path_factory.mktemp("label-runs")
    stage1b = root / "stage1b"
    diag.run_diagnostic(
        stage1b, profiles=("P1", "P4"), config=CONFIG, scenarios=_stage1b_subset(), measure=_measure, progress=None
    )
    stage2 = root / "stage2"
    labels.run_labels(
        stage2, profiles=("P1", "P4"), config=CONFIG, scenarios=_labels_subset(), measure=_measure, progress=None
    )
    return stage1b, stage2


def _prediction(predicted, chosen):
    """A fake selector prediction: the given predicted scores and chosen column."""
    return physics.SelectorPrediction(
        candidate_ids=CATALOG_IDS,
        predicted_db=np.asarray(predicted, dtype=float),
        chosen_index=int(chosen),
        rlm=0.97,
        noise=physics.NoiseSplit(("input", "post"), (0.001, 0.0001), 10.0, 0.01),
        sampling_offset_ui=np.full(len(CATALOG_IDS), 0.1),
        timing_locked=np.ones(len(CATALOG_IDS), dtype=bool),
        transfer_misfit={physics.SETTING_B: 1e-4, physics.SETTING_C: 2e-4},
        acquisition_symbols=physics.acquisition_symbols(physics.SelectorSettings()),
    )


def _evaluate(scenario, scenario_id, config, profiles, designs, with_oracle, swap=False, choose=None):
    """Fake per-scenario work.

    four-setting predicts the label surface exactly (regret 0); three-setting
    predicts the reference CTLE as best (regret 0 or 20 dB). swap exchanges
    the two; choose forces the four-setting choice to one candidate ID. The
    oracle predicts the surface plus 0.5 dB.
    """
    surface = np.array([_score(scenario, candidate.indices) for candidate in CATALOG])
    near_reference = -np.array([sum((c - r) ** 2 for c, r in zip(candidate.indices, REFERENCE_CODES)) for candidate in CATALOG], dtype=float)
    good = _prediction(surface, int(np.argmax(surface)))
    poor = _prediction(near_reference, REFERENCE_COLUMN)
    if swap:
        good, poor = poor, good
    if choose is not None:
        good = _prediction(surface, CATALOG_IDS.index(choose))
    outcomes = {}
    for profile in profiles:
        predictions = {"four-setting": good, "three-setting": poor}
        oracle = surface + 0.5 if with_oracle else None
        outcomes[profile] = selector.ProfileOutcome({name: predictions[name] for name in designs}, oracle)
    return selector.ScenarioOutcome(scenario_id, outcomes, 0.0)


def _expected_reference_regret(items):
    """Mean regret of always choosing the reference CTLE: 20 dB where aggressors are present."""
    return float(np.mean([20.0 if item.scenario.crosstalk is not None else 0.0 for item in items]))


# --------------------------------------------------------------- label runs
def test_rebuild_scenarios_reproduces_both_kinds_of_run(label_runs):
    # Each run's scenarios are rebuilt by their own code, in manifest order.
    for path, expected in zip(label_runs, (_stage1b_subset(), _labels_subset())):
        run = selector.load_label_run(path)
        assert [item.scenario_id for item in run.items] == [item.scenario_id for item in expected]
        assert [item.scenario for item in run.items] == [item.scenario for item in expected]
        assert run.config == CONFIG
        assert set(run.data.candidate_ids) == set(CATALOG_IDS)


def test_rebuild_scenarios_rejects_a_tampered_manifest(label_runs):
    # A changed field, an unknown scenario or an unknown diagnostic is an error.
    manifest = json.loads((label_runs[1] / "manifest.json").read_text(encoding="utf-8"))
    tampered = json.loads(json.dumps(manifest))
    tampered["scenarios"][0]["loss_db"] = 99.0
    with pytest.raises(ValueError, match="does not match"):
        selector.rebuild_scenarios(tampered)
    unknown = json.loads(json.dumps(manifest))
    unknown["scenarios"][0]["scenario_id"] = "cont-99"
    with pytest.raises(ValueError, match="not declared"):
        selector.rebuild_scenarios(unknown)
    other = dict(manifest, diagnostic_version="v2-stage1a-diagnostic-v1")
    with pytest.raises(ValueError, match="not a label run"):
        selector.rebuild_scenarios(other)


def test_load_label_run_needs_a_manifest(tmp_path):
    # A folder without manifest.json is not a label run.
    with pytest.raises(FileNotFoundError):
        selector.load_label_run(tmp_path)


def test_aggressor_kind_and_true_variances():
    # No aggressors, aggressors at a fixed phase, drifting aggressors.
    plain = CtleScenarioV2(loss_db=20.0, skin_fraction=0.5, sigma_in=0.02, sigma_post=0.01, seed=1)
    fixed = replace(plain, crosstalk=CrosstalkImpairment(next_rms=0.01, fext_rms=0.03))
    drifting = replace(plain, crosstalk=CrosstalkImpairment(next_rms=0.01, fext_rms=0.03, frequency_offset_ppm=100.0))
    assert [selector.aggressor_kind(s) for s in (plain, fixed, drifting)] == ["none", "fixed", "drifting"]
    # The true variances in the split's units; no transmitter means no TX noise.
    assert selector.true_variances(plain) == pytest.approx({"input": 0.0004, "hf": 0.0, "post": 0.0001, "tx": 0.0})


# ------------------------------------------------------------------ metrics
def test_replay_coarse_to_fine_matches_the_direct_search():
    # On stored labels the replay chooses what the search chooses, with as many evaluations.
    scenario = CtleScenarioV2(loss_db=20.0, skin_fraction=0.5, sigma_in=0.02, sigma_post=0.01, seed=1)
    scores = np.array([_score(scenario, candidate.indices) for candidate in CATALOG])
    by_id = dict(zip(CATALOG_IDS, scores))
    direct = coarse_to_fine_search_v2(lambda candidate: _evaluation(candidate.candidate_id, by_id[candidate.candidate_id]), CATALOG)
    column, evaluations = selector.replay_coarse_to_fine(scores, CATALOG)
    assert CATALOG_IDS[column] == direct.best.candidate_id
    assert evaluations == len(direct.evaluations)
    # An invalid label is an invalid evaluation, never the choice.
    scores[column] = -np.inf
    column_after, _ = selector.replay_coarse_to_fine(scores, CATALOG)
    assert column_after != column


def test_table_choice_uses_the_nearest_loss_and_leaves_the_scenario_out():
    # Three table rows over four candidates: two at 12 dB, one at 28 dB.
    table = [
        (12.0, "a", np.array([1.0, 3.0, 0.0, 0.0])),
        (12.0, "b", np.array([2.0, 1.0, 0.0, 0.0])),
        (28.0, "c", np.array([0.0, 0.0, 0.0, 5.0])),
    ]
    # Loss 14 is nearest to 12: the best mean over a and b is column 1 (2.0 against 1.5).
    assert selector.table_choice(table, 14.0, "new") == 1
    # Leaving "a" out leaves only "b", whose best column is 0.
    assert selector.table_choice(table, 12.0, "a") == 0
    # Loss 25 is nearest to 28.
    assert selector.table_choice(table, 25.0, "new") == 3
    # A table with only the scenario itself gives no choice.
    assert selector.table_choice(table[:1], 12.0, "a") is None


# ---------------------------------------------------------------------- run
def test_run_scores_every_design_against_the_labels(tmp_path, label_runs):
    # Both runs, two profiles, the fake selector.
    output = tmp_path / "selector"
    lines = []
    summary = selector.run_selector_diagnostic(
        output, label_runs, profiles=("P1", "P4"), evaluate=_evaluate, progress=lines.append
    )
    items = _stage1b_subset() + _labels_subset()
    assert {path.name for path in output.iterdir()} == {"predictions.csv", "manifest.json", "summary.json", "report.md"}
    assert len(lines) == len(items)
    with (output / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    # One row per profile, scenario and design.
    assert len(rows) == 2 * len(items) * 2
    four = [row for row in rows if row["design"] == "four-setting"]
    # The exact prediction: zero regret, perfect rank correlation, no bias, and the oracle 0.5 dB high.
    assert all(float(row["regret_db"]) == 0.0 for row in four)
    assert all(float(row["spearman"]) == pytest.approx(1.0) for row in four)
    assert all(float(row["mean_bias_db"]) == pytest.approx(0.0) for row in four)
    assert all(float(row["oracle_mean_bias_db"]) == pytest.approx(0.5) for row in four)
    assert all(float(row["lock_error_ui"]) == pytest.approx(0.0) for row in four)
    # The reference baseline: 20 dB where aggressors are present.
    for row in four:
        expected = 0.0 if row["aggressors"] == "none" else 20.0
        assert float(row["reference_regret_db"]) == pytest.approx(expected)
        # The loss table exists, because the Stage 1b run has the extended family.
        assert np.isfinite(float(row["loss_table_regret_db"]))
    # Families in report order, and the gate on the validation families.
    assert summary["families"] == ["base", "extended", "stress", "continuous", "stress-drift"]
    validation_items = [item for item in items if item.family in selector.VALIDATION_FAMILIES]
    three = summary["profiles"]["P1"]["three-setting"]["validation"]
    assert three["scenarios"] == len(validation_items)
    assert three["regret_db"]["mean"] == pytest.approx(_expected_reference_regret(validation_items))
    assert summary["gate"]["per_profile"]["P4"] == {"mean_regret_db": 0.0, "invalid_choices": 0, "pass": True}
    assert summary["gate"]["stage_2_pass"] is True
    # The manifest records the inputs and the acquisition cost; the report states the gate.
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert [run["scenarios"] for run in manifest["label_runs"]] == [10, 3]
    assert manifest["acquisition_symbols"] == {"four-setting": 17_600, "three-setting": 13_200}
    assert manifest["operation_count"]["four-setting"]["P1"]["total"] > 0
    assert "**Stage 2 gate: PASS.**" in (output / "report.md").read_text(encoding="utf-8")


def test_gate_fails_on_a_poor_choice(tmp_path, label_runs):
    # With the designs swapped, the gate design always picks the reference CTLE.
    def swapped(*args):
        """The fake selector with the designs exchanged."""
        return _evaluate(*args, swap=True)

    summary = selector.run_selector_diagnostic(
        tmp_path / "out", [label_runs[1]], profiles=("P1",), evaluate=swapped, progress=None
    )
    gate = summary["gate"]["per_profile"]["P1"]
    assert gate["mean_regret_db"] == pytest.approx(_expected_reference_regret(_labels_subset()))
    assert gate["pass"] is False and summary["gate"]["stage_2_pass"] is False
    # Without a Stage 1b run there is no loss table.
    with (tmp_path / "out" / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        assert all(row["loss_table_regret_db"] == "" or row["loss_table_regret_db"] == "nan" for row in csv.DictReader(stream))


def test_gate_fails_when_a_choice_has_an_invalid_label(tmp_path):
    # A label run where one candidate is invalid, and a selector that always chooses it.
    run_path = tmp_path / "labels"
    labels.run_labels(
        run_path, profiles=("P1",), config=CONFIG, scenarios=_labels_subset(), measure=_measure_with_invalid, progress=None
    )

    def invalid_choice(*args):
        """The fake selector, choosing the candidate with the invalid label."""
        return _evaluate(*args, choose=INVALID_ID)

    summary = selector.run_selector_diagnostic(
        tmp_path / "out", [run_path], profiles=("P1",), evaluate=invalid_choice, progress=None
    )
    gate = summary["gate"]["per_profile"]["P1"]
    # Every choice is invalid: no finite mean, three invalid choices, and the gate fails.
    assert gate["invalid_choices"] == 3
    assert gate["pass"] is False


def test_run_rejects_bad_input(tmp_path, label_runs):
    # Bad arguments fail before any work.
    def run(output=tmp_path / "new", paths=label_runs, **changes):
        """run_selector_diagnostic with valid defaults, except for the given changes."""
        arguments = {"profiles": ("P1",), "evaluate": _evaluate, "progress": None}
        arguments.update(changes)
        return selector.run_selector_diagnostic(output, paths, **arguments)

    with pytest.raises(FileExistsError):
        run(output=tmp_path)
    for changes in ({"profiles": ("P5",)}, {"workers": 0}, {"designs": {"three-setting": selector.DESIGNS["three-setting"]}}):
        with pytest.raises(ValueError):
            run(**changes)
    with pytest.raises(ValueError, match="at least one"):
        run(paths=[])
    # The runs hold labels for P1 and P4 only.
    with pytest.raises(ValueError, match="no labels for P2"):
        run(profiles=("P1", "P2"))
    # The same run twice repeats its scenario IDs.
    with pytest.raises(ValueError, match="appears in"):
        run(paths=[label_runs[1], label_runs[1]])
    assert not (tmp_path / "new").exists()


def test_quick_mode_keeps_one_scenario_per_family(tmp_path, label_runs):
    # Quick: the first scenario of every family in every run.
    summary = selector.run_selector_diagnostic(
        tmp_path / "out", label_runs, profiles=("P1",), quick=True, evaluate=_evaluate, progress=None
    )
    four = summary["profiles"]["P1"]["four-setting"]
    assert {name: four[name]["scenarios"] for name in summary["families"]} == {
        "base": 1,
        "extended": 1,
        "stress": 1,
        "continuous": 1,
        "stress-drift": 1,
    }
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["quick"] is True


class _Stop(Exception):
    """Stands for a run that stops (a crash, a kill or a Ctrl+C) in the middle."""


def test_a_stopped_run_resumes_with_the_same_results(tmp_path, label_runs):
    # An uninterrupted run gives the expected files.
    whole = tmp_path / "whole"
    selector.run_selector_diagnostic(whole, label_runs, profiles=("P1",), evaluate=_evaluate, progress=None)
    assert not (tmp_path / "whole.checkpoint").exists()
    total = len(_stage1b_subset()) + len(_labels_subset())

    # A second run stops after five scenarios.
    output = tmp_path / "stopped"
    calls = []

    def stopping(*arguments):
        """The fake selector, stopping the run at the sixth scenario."""
        if len(calls) == 5:
            raise _Stop
        calls.append(arguments[1])
        return _evaluate(*arguments)

    with pytest.raises(_Stop):
        selector.run_selector_diagnostic(output, label_runs, profiles=("P1",), evaluate=stopping, progress=None)
    assert not output.exists()
    assert len(list((tmp_path / "stopped.checkpoint").glob("*.pkl"))) == 5

    # Without --resume the run refuses; with it, only the missing scenarios are evaluated.
    with pytest.raises(FileExistsError, match="--resume"):
        selector.run_selector_diagnostic(output, label_runs, profiles=("P1",), evaluate=_evaluate, progress=None)
    resumed = []
    lines = []

    def counting(*arguments):
        """The fake selector, counting its calls."""
        resumed.append(arguments[1])
        return _evaluate(*arguments)

    selector.run_selector_diagnostic(
        output, label_runs, profiles=("P1",), evaluate=counting, progress=lines.append, resume=True
    )
    # The finished scenarios were not evaluated again; every scenario got its progress line.
    assert len(resumed) == total - 5 and not set(resumed) & set(calls)
    assert len(lines) == total and lines[-1].startswith(f"[{total}/{total}]")
    # The outputs equal the uninterrupted run's, byte for byte, and the checkpoint is gone.
    for name in ("predictions.csv", "manifest.json", "summary.json", "report.md"):
        assert (output / name).read_bytes() == (whole / name).read_bytes()
    assert not (tmp_path / "stopped.checkpoint").exists()


def test_resume_refuses_a_checkpoint_of_other_settings(tmp_path, label_runs):
    # A run stopped with the oracle cannot be resumed without it: the fingerprints differ.
    def stopping(*arguments):
        """Stop at the first scenario."""
        raise _Stop

    with pytest.raises(_Stop):
        selector.run_selector_diagnostic(tmp_path / "out", label_runs, profiles=("P1",), evaluate=stopping, progress=None)
    with pytest.raises(ValueError, match="other settings"):
        selector.run_selector_diagnostic(
            tmp_path / "out", label_runs, profiles=("P1",), with_oracle=False, evaluate=_evaluate, progress=None, resume=True
        )


def test_main_needs_an_output_folder_for_a_full_run(label_runs):
    # A full run must name its output folder, so it never writes into data/ by accident.
    with pytest.raises(SystemExit):
        selector.main(["--labels", str(label_runs[0])])


def test_main_runs_with_the_fake_selector(tmp_path, label_runs, monkeypatch, capsys):
    # The command line, with the fake per-scenario function.
    original = selector.run_selector_diagnostic
    monkeypatch.setattr(
        selector, "run_selector_diagnostic", lambda *args, **kwargs: original(*args, evaluate=_evaluate, **kwargs)
    )
    output = tmp_path / "out"
    arguments = ["--labels", *map(str, label_runs), "--output", str(output), "--profiles", "p1,p4", "--workers", "1"]
    assert selector.main(arguments) == 0
    assert "Stage 2 gate: PASS" in capsys.readouterr().out


def test_main_passes_resume_to_the_run(tmp_path, label_runs, monkeypatch):
    # --resume reaches run_selector_diagnostic; without it, resume stays False.
    seen = []
    original = selector.run_selector_diagnostic
    monkeypatch.setattr(
        selector,
        "run_selector_diagnostic",
        lambda *args, **kwargs: seen.append(kwargs["resume"]) or original(*args, evaluate=_evaluate, **kwargs),
    )
    common = ["--labels", *map(str, label_runs), "--profiles", "p1", "--workers", "1"]
    selector.main(common + ["--output", str(tmp_path / "a")])
    selector.main(common + ["--output", str(tmp_path / "b"), "--resume"])
    assert seen == [False, True]


# ------------------------------------------------------- real selector run
def test_evaluate_scenario_runs_the_real_selector_on_one_scenario(monkeypatch):
    # The real per-scenario function on a continuous scenario without aggressors. The
    # 1715-candidate noise model takes about a minute to build, so the catalog is cut
    # to the 54 candidates with shelf 0 or 2 and stage codes -2, 2 or 4 (A, B and C among them).
    small = tuple(
        candidate
        for candidate in CATALOG
        if candidate.indices[0] in (0, 2) and all(code in (-2, 2, 4) for code in candidate.indices[1:])
    )
    monkeypatch.setattr(diag, "stage1b_catalog", lambda shelf_zero: small)
    item = next(item for item in labels.label_scenarios(CONFIG, ("continuous",)) if item.scenario.crosstalk is None)
    outcome = selector.evaluate_scenario(item.scenario, item.scenario_id, CONFIG, ("P1", "P4"), selector.DESIGNS, True)
    assert outcome.scenario_id == item.scenario_id
    assert set(outcome.profiles) == {"P1", "P4"}
    for profile_outcome in outcome.profiles.values():
        # The oracle predicts every candidate too.
        assert profile_outcome.oracle_db.shape == (len(small),)
        assert set(profile_outcome.predictions) == set(selector.DESIGNS)
        for prediction in profile_outcome.predictions.values():
            # A finite prediction for every candidate, and the RLM near the drawn value.
            assert prediction.predicted_db.shape == (len(small),)
            assert np.isfinite(prediction.predicted_db).all()
            assert prediction.rlm == pytest.approx(item.factors["tx_rlm"], abs=0.01)
            # The choice is close to the oracle's best on this easy scenario.
            oracle = profile_outcome.oracle_db
            assert oracle.max() - oracle[prediction.chosen_index] < 0.2
