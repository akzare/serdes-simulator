"""Tests for the Stage 5 ML gate (ctle_v2_ml_gate.py).

Two small label runs are written with a fake measure function on a known
score surface (as in the Stage 2 and Stage 3 tests). A fake per-scenario
function stands in for the selectors, so every regret, gap and gate value
can be worked out by hand:

* every design predicts the surface itself (regret 0), unless a test boosts
  the second-best candidate for one profile and design: it is then chosen
  and loses exactly 1 dB (the surface falls by 1 dB per code step next to
  its best);
* one far candidate has an invalid label; a test can make a design choose it;
* the half-UI samples and lock offsets are the truth plus known errors.

One test runs the real per-scenario function on a small catalog.
"""

import csv
import json

import numpy as np
import pytest

from serdes_sim import ctle_physics_baud_v2 as baud
from serdes_sim import ctle_physics_v2 as physics
from serdes_sim import ctle_v2_baud_rate_probe as probe
from serdes_sim import ctle_v2_ml_gate as gate
from serdes_sim import ctle_v2_selector as selector
from serdes_sim import ctle_v2_validation_labels as labels
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import RECEIVER_PROFILES, CandidateEvaluationV2, CtleBenchmarkV2Config

# The evaluator settings of the label runs.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# The 1715-candidate catalog, its IDs and the catalog index of every ID.
CATALOG = diag.stage1b_catalog(CONFIG.shelf_zero)
CATALOG_IDS = tuple(candidate.candidate_id for candidate in CATALOG)
INDEX_OF = {candidate_id: k for k, candidate_id in enumerate(CATALOG_IDS)}
# The best codes (shelf, low, mid, high) of the surface without and with aggressors.
REFERENCE_CODES = (0, 2, 2, 2)
FAR_TARGET = (2, -2, 2, 2)
# A far candidate whose label is invalid in every scenario.
INVALID_ID = "ctle-S4-L4-M4-H4"
# Every output file of a run.
OUTPUT_FILES = ("choices.csv", "prior.json", "manifest.json", "summary.json", "report.md")
# The fake truth: a T/2 pulse with its cursor (1.0) at T/2 position 8, and the true lock offsets of B and C.
TAPS = CONFIG.pulse_pre + 1 + CONFIG.pulse_post
TRUE_HALF_SPACED = np.exp(-np.abs(np.arange(2 * TAPS) - 2 * CONFIG.pulse_pre) / 3.0)
TRUE_OFFSETS = {"B": -11 / 32, "C": -18 / 32}
# The fake baud-rate estimate: every half-UI sample 0.001 too high, and the offsets one lock step (1/32 T/2) late.
HALF_ERROR = 0.001
STEP = baud.fine_step(CONFIG.timing_resolution)


def _score(scenario, codes):
    """Known label surface: 20 dB minus loss / 4 minus the squared code distance to the target; one invalid candidate."""
    target = REFERENCE_CODES if scenario.crosstalk is None else FAR_TARGET
    distance = sum((code - goal) ** 2 for code, goal in zip(codes, target))
    return 20.0 - scenario.loss_db / 4 - distance


def _surface(scenario):
    """The label surface of one scenario, in catalog order (-inf for the invalid candidate)."""
    values = np.array([_score(scenario, candidate.indices) for candidate in CATALOG])
    values[INDEX_OF[INVALID_ID]] = float("-inf")
    return values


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
    """Fake label measurement: the whole catalog, in catalog order, on the known surface."""
    surface = _surface(scenario)
    return tuple(_evaluation(candidate.candidate_id, float(surface[k])) for k, candidate in enumerate(CATALOG))


def _stage1b_subset():
    """Five Stage 1b scenarios: three extended (validation), one base and one stress (not validation)."""
    wanted = {f"ext-loss-{loss}-skin-065-noise-low-xt-{xt}" for loss, xt in ((12, "none"), (20, "icn3"), (28, "icn3"))}
    wanted |= {diag.STRESS_CENTER_IDS[0], f"stress-rlm-{diag.STRESS_CENTER_IDS[0]}"}
    return tuple(item for item in diag.diagnostic_scenarios(CONFIG) if item.scenario_id in wanted)


def _labels_subset():
    """Three Stage 2 scenarios: a continuous one with aggressors, one without, and a stress-drift one."""
    items = labels.label_scenarios(CONFIG)
    continuous = [item for item in items if item.family == "continuous"]
    with_xt = next(item for item in continuous if item.scenario.crosstalk is not None)
    without_xt = next(item for item in continuous if item.scenario.crosstalk is None)
    drift = next(item for item in items if item.family == "stress-drift")
    return (with_xt, without_xt, drift)


def _validation_ids():
    """IDs of the validation scenarios of both fake runs, in run order."""
    items = _stage1b_subset() + _labels_subset()
    return [item.scenario_id for item in items if item.family in gate.VALIDATION_FAMILIES]


@pytest.fixture(scope="module")
def label_runs(tmp_path_factory):
    """Paths of the two fake label runs (profiles P1 and P4)."""
    root = tmp_path_factory.mktemp("label-runs")
    stage1b = root / "stage1b"
    diag.run_diagnostic(stage1b, profiles=("P1", "P4"), config=CONFIG, scenarios=_stage1b_subset(), measure=_measure, progress=None)
    stage2 = root / "stage2"
    labels.run_labels(stage2, profiles=("P1", "P4"), config=CONFIG, scenarios=_labels_subset(), measure=_measure, progress=None)
    return stage1b, stage2


def _fake_prior():
    """A valid prior that the fake per-scenario function ignores (its numbers reach the manifest)."""
    rules = {
        rule: baud.RulePrior(rule, np.ones(physics.SelectorSettings().transfer_fft_size // 2 + 1), 500.0, (-0.3, -0.5), (0.1, 0.2), (1e-7, 4e-7))
        for rule in baud.PRIOR_RULES
    }
    settings = gate.GATE_SETTINGS
    return baud.BaudRatePrior((settings.reference_id, *settings.noise_reference_ids), settings.transfer_fft_size, rules, ("prior-01",))


def _fake_evaluate(scenario, scenario_id, config, profiles, designs, prior, with_oracle, boost=(), invalid=()):
    """Fake per-scenario work on the known surface.

    boost: (profile, design) pairs whose second-best candidate is predicted
    1.5 dB too high (it is chosen and loses 1 dB). invalid: (profile, design,
    scenario ID) triples that choose the invalid candidate.
    """
    surface = _surface(scenario)
    order = np.argsort(-surface, kind="stable")
    truth = baud.ReferenceTruth(TRUE_HALF_SPACED, {"B": np.zeros(TAPS), "C": np.zeros(TAPS)}, dict(TRUE_OFFSETS))
    results = {}
    for profile in profiles:
        per_design = {}
        for name, design in designs.items():
            # The prediction: the surface (finite everywhere), boosted or pointed at the invalid candidate if asked.
            predicted = np.where(np.isfinite(surface), surface, -50.0)
            if (profile, name) in boost:
                predicted[order[1]] += 1.5
            if (profile, name, scenario_id) in invalid:
                predicted[INDEX_OF[INVALID_ID]] = 100.0
            prediction = physics.SelectorPrediction(
                candidate_ids=CATALOG_IDS,
                predicted_db=predicted,
                chosen_index=int(np.argmax(predicted)),
                rlm=0.96,
                noise=physics.NoiseSplit(("input",), (0.0,), 1.0, 0.0),
                sampling_offset_ui=np.zeros(len(CATALOG)),
                timing_locked=np.ones(len(CATALOG), dtype=bool),
                transfer_misfit={"B": 0.0, "C": 0.0},
                acquisition_symbols=physics.acquisition_symbols(design.settings),
            )
            if design.method == gate.METHOD_HALF_UI:
                # The A/2 fit: exact half-UI samples, no fitted offsets.
                per_design[name] = gate.DesignResult(prediction, TRUE_HALF_SPACED[1::2].copy(), {})
            else:
                # Baud-rate physics: every half-UI sample HALF_ERROR too high; the joint fit's offsets one step late.
                offsets = {} if design.method == baud.METHOD_A_ONLY else {key: value + STEP for key, value in TRUE_OFFSETS.items()}
                per_design[name] = gate.DesignResult(prediction, TRUE_HALF_SPACED[1::2] + HALF_ERROR, offsets)
        results[profile] = per_design
    truths = {RECEIVER_PROFILES[profile].timing: truth for profile in profiles}
    return gate.ScenarioOutcome(scenario_id, results, truths, {}, 1.0)


def _run(output, label_runs, **changes):
    """run_ml_gate with the fake per-scenario function and the fake prior, except for the given changes."""
    arguments = {"profiles": ("P1", "P4"), "evaluate": _fake_evaluate, "progress": None, "prior": _fake_prior()}
    arguments.update(changes)
    return gate.run_ml_gate(output, label_runs, **arguments)


def _with(**knobs):
    """The fake per-scenario function with some boosts or invalid choices."""
    return lambda *arguments: _fake_evaluate(*arguments, **knobs)


def _read_csv(path):
    """Rows of a CSV file as dicts."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


# ---------------------------------------------------------------- designs
def test_designs_match_the_pre_registration():
    # Section 9.2, item 3: the acquisitions of the four designs.
    symbols = {name: physics.acquisition_symbols(design.settings) for name, design in gate.DESIGNS.items()}
    assert symbols == {"baud-rate": 17_592, "baud-rate-13200": 13_200, "a-only": 17_592, "four-setting": 17_600}
    assert gate.DESIGNS["a-only"].settings == gate.DESIGNS["baud-rate"].settings
    assert gate.GATE_DESIGN == "baud-rate" and gate.GATE_LIMIT_DB == 0.1


def test_design_rejects_a_method_that_does_not_fit_its_acquisition():
    # The A/2 selector needs the A/2 record; baud-rate physics must not have it; unknown methods fail.
    with pytest.raises(ValueError):
        gate.Design(physics.SelectorSettings(), baud.METHOD_JOINT, "x")
    with pytest.raises(ValueError):
        gate.Design(gate.GATE_SETTINGS, gate.METHOD_HALF_UI, "x")
    with pytest.raises(ValueError):
        gate.Design(gate.GATE_SETTINGS, "three-setting", "x")


# ------------------------------------------------------------------- gate
def test_exact_baud_rate_physics_closes_ml(tmp_path, label_runs):
    # Every design chooses the best label: regret 0 everywhere, so every profile is closed.
    summary = _run(tmp_path / "out", label_runs)
    assert all((tmp_path / "out" / name).is_file() for name in OUTPUT_FILES)
    assert not (tmp_path / "out.checkpoint").exists()
    gate_summary = summary["gate"]
    assert gate_summary["stop_ml"] is True and gate_summary["open_profiles"] == []
    assert gate_summary["per_profile"]["P1"] == {"mean_regret_db": 0.0, "invalid_choices": 0, "ml_open": False}
    # One row per profile, validation scenario and design; the base and stress families are not scored.
    rows = _read_csv(tmp_path / "out" / "choices.csv")
    assert len(rows) == 2 * len(_validation_ids()) * len(gate.DESIGNS)
    assert {row["family"] for row in rows} == set(gate.VALIDATION_FAMILIES)
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "**Every profile is closed: stop ML.**" in report


def test_a_profile_with_regret_keeps_ml_open(tmp_path, label_runs):
    # The baud-rate design loses 1 dB for P4 in every scenario: ML stays open for P4 only.
    summary = _run(tmp_path / "out", label_runs, evaluate=_with(boost={("P4", "baud-rate")}))
    gate_summary = summary["gate"]
    assert gate_summary["open_profiles"] == ["P4"] and gate_summary["stop_ml"] is False
    assert gate_summary["per_profile"]["P4"]["mean_regret_db"] == pytest.approx(1.0)
    p4 = summary["profiles"]["P4"]
    # Its paired gap to four-setting is the same 1 dB; the other designs are unaffected.
    assert p4["baud-rate"]["validation"]["gap_interval"]["mean"] == pytest.approx(1.0)
    assert p4["a-only"]["validation"]["regret_db"]["mean"] == 0.0
    assert p4["baud-rate"]["validation"]["regret_above_db"] == {"0.2": len(_validation_ids()), "0.5": len(_validation_ids())}
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "**ML stays open for P4.**" in report


def test_a_boost_of_another_design_does_not_decide(tmp_path, label_runs):
    # Only the baud-rate design decides: a poor A-only baseline leaves ML closed.
    summary = _run(tmp_path / "out", label_runs, evaluate=_with(boost={("P1", "a-only"), ("P4", "baud-rate-13200")}))
    assert summary["gate"]["stop_ml"] is True
    assert summary["profiles"]["P1"]["a-only"]["validation"]["regret_db"]["mean"] == pytest.approx(1.0)


def test_an_invalid_choice_keeps_ml_open(tmp_path, label_runs):
    # One invalid choice for P1: its mean over the finite regrets is 0, but ML stays open.
    first = _validation_ids()[0]
    summary = _run(tmp_path / "out", label_runs, evaluate=_with(invalid={("P1", "baud-rate", first)}))
    value = summary["gate"]["per_profile"]["P1"]
    assert value == {"mean_regret_db": 0.0, "invalid_choices": 1, "ml_open": True}
    assert summary["gate"]["open_profiles"] == ["P1"]


def test_estimate_columns_against_the_truth(tmp_path, label_runs):
    # Half-UI error: 205 samples each 0.001 off, over a cursor of 1; offsets one lock step (1/64 UI) off.
    summary = _run(tmp_path / "out", label_runs)
    validation = summary["profiles"]["P1"]["baud-rate"]["validation"]
    assert validation["half_sample_error"]["median"] == pytest.approx(TAPS * HALF_ERROR**2)
    assert validation["offset_error_b_ui"]["mean"] == pytest.approx(1 / 64)
    assert validation["offset_error_c_ui"]["mean"] == pytest.approx(1 / 64)
    # The A/2 fit is exact, and neither it nor A-only fits offsets.
    reference = summary["profiles"]["P1"]["four-setting"]["validation"]
    assert reference["half_sample_error"]["median"] == 0.0
    assert reference["offset_error_b_ui"]["count"] == 0
    assert summary["profiles"]["P1"]["a-only"]["validation"]["offset_error_c_ui"]["count"] == 0
    # The CSV holds the true offsets in UI (half the T/2 value).
    row = _read_csv(tmp_path / "out" / "choices.csv")[0]
    assert float(row["offset_b_true_ui"]) == pytest.approx(TRUE_OFFSETS["B"] / 2)


def test_families_and_the_prior_reach_the_summary_and_report(tmp_path, label_runs):
    # Every validation family is summarized; the prior's numbers are in the manifest and prior.json.
    summary = _run(tmp_path / "out", label_runs)
    assert summary["families"] == list(gate.VALIDATION_FAMILIES)
    assert set(summary["profiles"]["P4"]["baud-rate"]) == {*gate.VALIDATION_FAMILIES, "validation"}
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["prior"]["rules"]["mm"]["offset_mean_ui"] == [-0.15, -0.25]
    assert manifest["acquisition_symbols"]["baud-rate"] == 17_592
    prior = json.loads((tmp_path / "out" / "prior.json").read_text(encoding="utf-8"))
    assert len(prior["rules"]["bb"]["spectrum"]) == 513
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "## Estimates against the truth" in report and "## Prior" in report


# ------------------------------------------------------------ run control
def test_run_rejects_bad_input(tmp_path, label_runs):
    # An existing folder, unknown profiles, a bool worker count, and designs without the gate design.
    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        _run(existing, label_runs)
    with pytest.raises(ValueError):
        _run(tmp_path / "a", label_runs, profiles=("P9",))
    with pytest.raises(ValueError):
        _run(tmp_path / "b", label_runs, workers=True)
    with pytest.raises(ValueError):
        _run(tmp_path / "c", label_runs, designs={"four-setting": gate.DESIGNS["four-setting"]})
    with pytest.raises(ValueError):
        _run(tmp_path / "d", ())


def test_quick_mode_keeps_one_scenario_per_family(tmp_path, label_runs):
    # Quick mode: the first scenario of each validation family (three here).
    summary = _run(tmp_path / "out", label_runs, quick=True)
    assert summary["profiles"]["P1"]["baud-rate"]["validation"]["scenarios"] == 3


class _Stop(Exception):
    """Stands for a run that stops (a crash, a kill or a Ctrl+C) in the middle."""


def test_a_stopped_run_resumes_with_the_same_results(tmp_path, label_runs):
    # An uninterrupted run gives the reference files.
    whole = tmp_path / "whole"
    _run(whole, label_runs)
    total = len(_validation_ids())
    # A second run stops after two scenarios.
    output = tmp_path / "stopped"
    calls = []

    def stopping(*arguments):
        """The fake worker, stopping the run at the third scenario."""
        if len(calls) == 2:
            raise _Stop
        calls.append(arguments[1])
        return _fake_evaluate(*arguments)

    with pytest.raises(_Stop):
        _run(output, label_runs, evaluate=stopping)
    assert not output.exists()
    assert len(list((tmp_path / "stopped.checkpoint").glob("*.pkl"))) == 2
    # Without --resume the run refuses; with it, only the missing scenarios run.
    with pytest.raises(FileExistsError, match="--resume"):
        _run(output, label_runs)
    resumed = []
    lines = []

    def counting(*arguments):
        """The fake worker, counting its calls."""
        resumed.append(arguments[1])
        return _fake_evaluate(*arguments)

    _run(output, label_runs, evaluate=counting, progress=lines.append, resume=True)
    assert len(resumed) == total - 2 and not set(resumed) & set(calls)
    assert len(lines) == total and lines[-1].startswith(f"[{total}/{total}]")
    # The outputs equal the uninterrupted run's, byte for byte, and the checkpoint is gone.
    for name in OUTPUT_FILES:
        assert (output / name).read_bytes() == (whole / name).read_bytes()
    assert not (tmp_path / "stopped.checkpoint").exists()


def _write_selector_run(folder, mismatch=None):
    """A fake Stage 2 selector run whose four-setting choices are the fake's (the best label), except one."""
    folder.mkdir()
    manifest = {"diagnostic_version": selector.DIAGNOSTIC_VERSION, "selector_version": physics.SELECTOR_VERSION}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    items = {item.scenario_id: item for item in _stage1b_subset() + _labels_subset()}
    with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["profile", "scenario_id", "design", "chosen_id"])
        writer.writeheader()
        for profile in ("P1", "P4"):
            for scenario_id in _validation_ids():
                best = CATALOG_IDS[int(np.argmax(_surface(items[scenario_id].scenario)))]
                chosen = "ctle-S0-L0-M0-H0" if (profile, scenario_id) == mismatch else best
                writer.writerow({"profile": profile, "scenario_id": scenario_id, "design": "four-setting", "chosen_id": chosen})
    return folder


def test_selector_check_compares_four_setting(tmp_path, label_runs):
    # The fake Stage 2 run agrees with four-setting except for one P4 scenario.
    validation = _validation_ids()
    folder = _write_selector_run(tmp_path / "stage2-selector", mismatch=("P4", validation[1]))
    summary = _run(tmp_path / "out", label_runs, selector_run=folder)
    check = summary["selector_check"]
    assert check["compared"] == 2 * len(validation) and check["matches"] == 2 * len(validation) - 1
    assert check["mismatches"] == [f"P4 {validation[1]}"]
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert f"{check['matches']} of {check['compared']}" in report


def test_main_needs_an_output_folder_for_a_full_run(label_runs):
    # A full run must name its output folder, so it never writes into data/ by accident.
    with pytest.raises(SystemExit):
        gate.main(["--labels", str(label_runs[0])])


def test_main_passes_its_options_to_the_run(tmp_path, label_runs, monkeypatch, capsys):
    # --resume and --check-selector reach run_ml_gate; the fake worker and prior do the work.
    seen = []
    original = gate.run_ml_gate

    def fake_run(*args, **kwargs):
        """The real run with the fake worker and prior."""
        seen.append((kwargs["resume"], kwargs["selector_run"]))
        return original(*args, evaluate=_fake_evaluate, prior=_fake_prior(), **kwargs)

    monkeypatch.setattr(gate, "run_ml_gate", fake_run)
    common = ["--labels", *map(str, label_runs), "--profiles", "p1", "--workers", "1"]
    assert gate.main(common + ["--output", str(tmp_path / "a")]) == 0
    assert "Stage 5 ML gate: stop ML" in capsys.readouterr().out
    gate.main(common + ["--output", str(tmp_path / "b"), "--resume"])
    assert seen == [(False, None), (True, None)]


# ------------------------------------------------------------ real worker
def test_evaluate_scenario_runs_the_real_designs(monkeypatch):
    # The real per-scenario function on a probe link with drifting aggressors (never a validation
    # scenario), P1 only. The 1715-candidate noise model takes about a minute to build, so the catalog
    # is cut to the 54 candidates with shelf 0 or 2 and stage codes -2, 2 or 4 (A, B and C among them).
    small = tuple(
        candidate
        for candidate in CATALOG
        if candidate.indices[0] in (0, 2) and all(code in (-2, 2, 4) for code in candidate.indices[1:])
    )
    monkeypatch.setattr(diag, "stage1b_catalog", lambda shelf_zero: small)
    by_id = {candidate.candidate_id: candidate for candidate in CATALOG}
    prior = baud.build_prior(CONFIG, by_id, gate.GATE_SETTINGS, baud.prior_links(CONFIG, count=2))
    item = next(item for item in probe.probe_links(CONFIG, 4) if item.scenario.crosstalk is not None)
    outcome = gate.evaluate_scenario(item.scenario, item.scenario_id, CONFIG, ("P1",), gate.DESIGNS, prior)
    results = outcome.profiles["P1"]
    assert set(results) == set(gate.DESIGNS) and set(outcome.truths) == {"mm"} and outcome.oracle_db == {}
    # Each design's own acquisition length, and one prediction per small-catalog candidate.
    assert {name: result.prediction.acquisition_symbols for name, result in results.items()} == {
        "baud-rate": 17_592, "baud-rate-13200": 13_200, "a-only": 17_592, "four-setting": 17_600,
    }
    assert all(result.prediction.predicted_db.size == len(small) for result in results.values())
    # The joint fit found offsets near the truth (measured: 1 and 2 lock steps off); A-only and four-setting fit none.
    truth = outcome.truths["mm"]
    for name in ("B", "C"):
        assert abs(results["baud-rate"].offsets[name] - truth.offsets[name]) <= 3 * STEP + 1e-12
    assert results["a-only"].offsets == {} and results["four-setting"].offsets == {}
    # The joint fit completes the T/2 pulse better than A-only, and the A/2 record measures it directly
    # (measured on this link: joint 3.5e-3, A-only 2.1e-2, A/2 fit 6e-5).
    errors = {name: baud.half_sample_error(result.half_samples, truth, CONFIG) for name, result in results.items()}
    assert errors["baud-rate"] < 0.5 * errors["a-only"]
    assert errors["four-setting"] < 0.1 * errors["a-only"]
