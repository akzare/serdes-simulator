"""Tests for the Stage 3 diagnostic (ctle_v2_fast_diagnostic.py).

Two small label runs are written with a fake measure function on a known
score surface (as in the Stage 2 selector tests). A fake per-task function
stands in for the physics selector and the measurements, so every regret,
gate value and fast-check result can be worked out by hand:

* the "physics prediction" is the surface, except that one second-best
  candidate is predicted 1.5 dB too high; it becomes the top 1 and loses
  exactly 1 dB (the surface falls by 1 dB per code step next to its best);
* the fast and full measurements are the surface itself, unless a test adds
  an error.

One test runs the real per-task function on a small catalog.
"""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from serdes_sim import ctle_physics_v2 as physics
from serdes_sim import ctle_v2_fast_diagnostic as fd
from serdes_sim import ctle_v2_selector as selector
from serdes_sim import ctle_v2_validation_labels as labels
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import CandidateEvaluationV2, CtleBenchmarkV2Config, coarse_to_fine_search_v2

# The evaluator settings of the label runs.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# The 1715-candidate catalog, its IDs and the catalog index of every ID.
CATALOG = diag.stage1b_catalog(CONFIG.shelf_zero)
CATALOG_IDS = tuple(candidate.candidate_id for candidate in CATALOG)
INDEX_OF = {candidate_id: k for k, candidate_id in enumerate(CATALOG_IDS)}
# The best codes (shelf, low, mid, high) of the surface without and with aggressors.
REFERENCE_CODES = (0, 2, 2, 2)
FAR_TARGET = (2, -2, 2, 2)
# Symbols of the physics acquisition and of one fast try of P1.
ACQUISITION = physics.acquisition_symbols(fd.DESIGN)
CHARGED_P1 = 10_261
# Every output file of a run.
OUTPUT_FILES = ("choices.csv", "checks.csv", "calibration.csv", "measurements.csv", "manifest.json", "summary.json", "report.md")


def _score(scenario, codes):
    """Known label surface: 20 dB minus loss / 4 minus the squared code distance to the target."""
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
    """Fake label measurement: the whole catalog, in catalog order, on the known surface."""
    return tuple(_evaluation(c.candidate_id, _score(scenario, c.indices)) for c in CATALOG)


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


def _items():
    """Every scenario of both fake label runs, by ID."""
    return {item.scenario_id: item for item in _stage1b_subset() + _labels_subset()}


def _validation_ids():
    """IDs of the validation scenarios of both fake runs, in run order."""
    items = _stage1b_subset() + _labels_subset()
    return [item.scenario_id for item in items if item.family in fd.VALIDATION_FAMILIES]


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


def _fake_task(kind, profile, scenario, scenario_id, config, draws, fast_error=0.0, invalid_fast=False):
    """Fake per-task work on the known surface.

    Physics predicts one second-best candidate 1.5 dB too high, so it is the
    top 1 (the selector's choice). Full measurements are exact. Fast
    measurements are exact, except that fast_error dB is taken from the best
    candidate in draw 0 (then the fast choices miss it in that draw), and
    invalid_fast makes every fast measurement invalid.
    """
    surface = np.array([_score(scenario, candidate.indices) for candidate in CATALOG])
    # Candidates by surface value, best first (stable, so ties keep catalog order).
    order = np.argsort(-surface, kind="stable")
    best = int(order[0])
    # The prediction: the surface with the second-best candidate boosted above the best.
    predicted_all = surface.copy()
    predicted_all[order[1]] += 1.5
    top = fd.top_candidates(predicted_all, int(np.argmax(predicted_all)))
    predicted = tuple(float(predicted_all[k]) for k in top)

    def fast_value(k, draw):
        """The fake fast score of catalog index k in one draw."""
        if invalid_fast:
            return float("-inf")
        return float(surface[k] - (fast_error if (draw == 0 and k == best) else 0.0))

    def fast_measure(draw):
        """The fake fast measure function of one draw, for the search."""
        return lambda candidate: _evaluation(candidate.candidate_id, fast_value(INDEX_OF[candidate.candidate_id], draw))

    def full_measure(candidate):
        """The fake full measurement: exact."""
        return _evaluation(candidate.candidate_id, float(surface[INDEX_OF[candidate.candidate_id]]))

    records = []
    for draw in range(draws):
        fast_top = tuple(fast_value(k, draw) for k in top)
        if kind == fd.KIND_CALIBRATION:
            records.append(fd.DrawRecord(draw=draw, fast_top=fast_top))
            continue
        records.append(
            fd.DrawRecord(
                draw=draw,
                fast_top=fast_top,
                full_top=tuple(float(surface[k]) for k in top),
                nlms_top=fast_top if profile in fd.NLMS_PROFILES else None,
                fast_search=fd.run_search(fast_measure(draw), CATALOG, INDEX_OF),
                full_search=fd.run_search(full_measure, CATALOG, INDEX_OF),
            )
        )
    top_labels = tuple(float(surface[k]) for k in top) if kind == fd.KIND_CALIBRATION else None
    return fd.TaskOutcome(kind, profile, scenario_id, top, predicted, top_labels, tuple(records), 0.0)


def _run(output, label_runs, **changes):
    """run_fast_diagnostic with small test settings and the fake task, except for the given changes."""
    arguments = {"profiles": ("P1", "P4"), "evaluate": _fake_task, "progress": None, "draws": 4, "calibration_count": 2}
    arguments.update(changes)
    return fd.run_fast_diagnostic(output, label_runs, **arguments)


def _read_csv(path):
    """Rows of a CSV file as dicts."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_selector_run(folder, mismatch=None):
    """A fake Stage 2 selector run that agrees with the fake physics top 1, except for one (profile, scenario)."""
    folder.mkdir()
    manifest = {"diagnostic_version": selector.DIAGNOSTIC_VERSION, "selector_version": physics.SELECTOR_VERSION}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    items = _items()
    with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["profile", "scenario_id", "design", "chosen_id"])
        writer.writeheader()
        for profile in ("P1", "P4"):
            for scenario_id in _validation_ids():
                outcome = _fake_task(fd.KIND_VALIDATION, profile, items[scenario_id].scenario, scenario_id, CONFIG, 1)
                # The Stage 2 choice: the fake top 1, or a far candidate for the mismatch.
                chosen = "ctle-S4-L4-M4-H4" if (profile, scenario_id) == mismatch else CATALOG_IDS[outcome.top[0]]
                writer.writerow({"profile": profile, "scenario_id": scenario_id, "design": fd.DESIGN_NAME, "chosen_id": chosen})
                # Rows of another design are ignored.
                writer.writerow({"profile": profile, "scenario_id": scenario_id, "design": "other-design", "chosen_id": "x"})
    return folder


# ------------------------------------------------------------------ helpers
def test_top_candidates_puts_the_choice_first():
    # The selector's choice leads, then the best other predictions in stable order.
    predicted = np.array([1.0, 5.0, 3.0, 5.0, 2.0, 4.0])
    assert fd.top_candidates(predicted, chosen=2, count=4) == (2, 1, 3, 5)
    assert fd.top_candidates(predicted, chosen=1, count=3) == (1, 3, 5)


def test_best_position_breaks_ties_by_id_and_skips_invalid():
    # The highest finite score wins; a tie goes to the smaller ID; -inf never wins.
    assert fd.best_position([3.0, 5.0, 5.0], ["c", "b", "a"]) == 2
    assert fd.best_position([float("-inf"), 1.0], ["a", "b"]) == 1
    assert fd.best_position([float("-inf")], ["a"]) is None


def test_regret_and_mean_interval():
    # Regret: best minus chosen; +inf for an invalid label or no choice.
    scores = np.array([10.0, 12.0, float("-inf")])
    assert fd.regret_db(scores, 0) == 2.0 and fd.regret_db(scores, 1) == 0.0
    assert fd.regret_db(scores, 2) == float("inf") and fd.regret_db(scores, None) == float("inf")
    # Mean 1.5 of (0, 1, 2, 3); sd 1.291; t(0.975, 3) = 3.182, so the half-width is 2.054.
    stats = fd.mean_interval([0.0, 1.0, 2.0, 3.0, float("nan")])
    assert stats["n"] == 4 and stats["non_finite"] == 1
    assert stats["mean"] == pytest.approx(1.5)
    assert stats["low"] == pytest.approx(1.5 - 2.0543, abs=1e-3)
    assert stats["high"] == pytest.approx(1.5 + 2.0543, abs=1e-3)
    # One value has no interval; no value has no mean.
    assert fd.mean_interval([2.0])["low"] is None
    assert fd.mean_interval([])["mean"] is None


def test_scenario_means_average_draws_and_propagate_invalid_draws():
    # Scenario a: draws 1 and 3 give 2. Scenario b: one draw is not finite, so its value is NaN.
    rows = [
        {"scenario_id": "a", "x": 1.0},
        {"scenario_id": "a", "x": 3.0},
        {"scenario_id": "b", "x": 2.0},
        {"scenario_id": "b", "x": float("nan")},
    ]
    means = fd.scenario_means(rows, "x")
    assert means[0] == 2.0 and np.isnan(means[1])


def test_coarse_columns_are_the_searchs_coarse_grid():
    # 81 coarse points in the 1715 catalog, exactly those the search measures first.
    coarse = fd.coarse_columns(CATALOG)
    assert coarse.size == 81
    result = coarse_to_fine_search_v2(lambda c: _evaluation(c.candidate_id, -sum(abs(x) for x in c.indices)), CATALOG)
    assert result.coarse_evaluations == 81
    assert set(coarse.tolist()) <= {INDEX_OF[e.candidate_id] for e in result.evaluations}


def test_run_search_keeps_a_search_without_a_valid_measurement():
    # A normal search: every measurement by catalog index, and its choice.
    record = fd.run_search(lambda c: _evaluation(c.candidate_id, -sum(abs(x) for x in c.indices)), CATALOG, INDEX_OF)
    assert record.chosen == INDEX_OF["ctle-S0-L0-M0-H0"] and record.coarse_evaluations == 81
    assert record.scores[record.chosen] == 0.0
    # No valid coarse measurement: the search refuses to choose, which is kept as "no choice".
    record = fd.run_search(lambda c: _evaluation(c.candidate_id, float("-inf")), CATALOG, INDEX_OF)
    assert record.chosen is None and len(record.scores) == 81
    # Any other error of the search is a bug, so it is raised.
    with pytest.raises(ValueError, match="does not match"):
        fd.run_search(lambda c: _evaluation("wrong-id", 1.0), CATALOG, INDEX_OF)


def test_records_reject_inconsistent_values():
    # A search's choice must be a measured candidate; a draw number is a non-negative integer.
    with pytest.raises(ValueError, match="measured candidates"):
        fd.SearchRecord(scores={1: 2.0}, chosen=3, coarse_evaluations=1)
    for draw in (-1, True):
        with pytest.raises(ValueError, match="draw"):
            fd.DrawRecord(draw=draw, fast_top=(1.0,))
    # A validation outcome carries no labels; a calibration outcome must.
    with pytest.raises(ValueError, match="calibration"):
        fd.TaskOutcome(fd.KIND_VALIDATION, "P1", "a", (0,), (1.0,), (1.0,), (), 0.0)
    with pytest.raises(ValueError, match="calibration"):
        fd.TaskOutcome(fd.KIND_CALIBRATION, "P1", "a", (0,), (1.0,), None, (), 0.0)
    with pytest.raises(ValueError, match="same length"):
        fd.TaskOutcome(fd.KIND_VALIDATION, "P1", "a", (0, 1), (1.0,), None, (), 0.0)


def test_calibration_weights_pool_centered_errors():
    # Two scenarios. Prediction errors (0.2, -0.2, 0, 0, 0) around a common offset per scenario.
    def outcome(offset, measured_error):
        """A calibration outcome whose labels are 10..14 dB."""
        truth = (10.0, 11.0, 12.0, 13.0, 14.0)
        predicted = tuple(t + offset + e for t, e in zip(truth, (0.2, -0.2, 0.0, 0.0, 0.0)))
        draws = (fd.DrawRecord(draw=0, fast_top=tuple(t + e for t, e in zip(truth, measured_error))),)
        return fd.TaskOutcome(fd.KIND_CALIBRATION, "P1", "cal-01", (0, 1, 2, 3, 4), predicted, truth, draws, 0.0)

    weights = fd.calibration_weights([outcome(1.0, (0.1, -0.1, 0.0, 0.0, 0.0)), outcome(-3.0, (0.0,) * 5)])
    # Prediction: 2 x 0.08 squared error over 2 x 4 degrees of freedom = 0.02 (the offsets drop out).
    assert weights["sigma_prediction_db"] == pytest.approx(np.sqrt(0.02))
    # Measurement: 0.02 over 8 = 0.0025, so the prediction's weight is 0.0025 / 0.0225.
    assert weights["sigma_measurement_db"] == pytest.approx(0.05)
    assert weights["prediction_weight"] == pytest.approx(0.0025 / 0.0225)
    assert (weights["scenarios"], weights["prediction_dof"], weights["measurement_dof"]) == (2, 8, 8)


def test_check_rows_measured_and_combined_rules():
    # Five candidates (catalog indices 0..4), the selector's choice first. Labels: 0 is best.
    catalog_ids = ["a", "b", "c", "d", "e"]
    scores = np.array([13.0, 12.0, 11.0, 10.0, 9.0])
    draw = fd.DrawRecord(draw=0, fast_top=(12.0, 12.5, 0.0, 0.0, 0.0))
    outcome = fd.TaskOutcome(fd.KIND_VALIDATION, "P1", "s", (0, 1, 2, 3, 4), (14.0, 12.0, 11.0, 10.0, 9.0), None, (draw,), 0.0)
    rows = fd.check_rows(outcome, SimpleNamespace(family="continuous"), scores, catalog_ids, 0.5, 100, 10)
    two = {row["rule"]: row for row in rows if row["checks"] == 2}
    # Measured: b (12.5) beats a (12.0), a 1 dB regret, worse than physics top 1 (a, 0 dB).
    assert two["measured"]["chosen_id"] == "b" and two["measured"]["regret_db"] == 1.0
    assert two["measured"]["reduction_db"] == -1.0
    # Combined with w = 0.5: a 0.5 x 14 + 0.5 x 12 = 13, b 0.5 x 12 + 0.5 x 12.5 = 12.25, so a wins.
    assert two["combined"]["chosen_id"] == "a" and two["combined"]["regret_db"] == 0.0
    # Symbols: the acquisition plus two fast tries.
    assert two["measured"]["symbols"] == 100 + 2 * 10
    # Without a calibration weight (NaN), only the measured rule is reported.
    rows = fd.check_rows(outcome, SimpleNamespace(family="continuous"), scores, catalog_ids, float("nan"), 100, 10)
    assert {row["rule"] for row in rows} == {"measured"}


def test_calibration_scenarios_are_new_continuous_scenarios():
    # New IDs, new values and new seeds: none shared with the validation family.
    calibration = fd.calibration_scenarios(CONFIG, 3)
    assert [item.scenario_id for item in calibration] == ["cal-01", "cal-02", "cal-03"]
    validation = labels.label_scenarios(CONFIG, ("continuous",))
    assert not {item.scenario.seed for item in calibration} & {item.scenario.seed for item in validation}
    assert all(item.family == "continuous" for item in calibration)


# ---------------------------------------------------------------------- run
def test_run_scores_every_task_against_the_labels(tmp_path, label_runs):
    output = tmp_path / "fast"
    lines = []
    summary = _run(output, label_runs, progress=lines.append)
    assert {path.name for path in output.iterdir()} == set(OUTPUT_FILES)
    validation = _validation_ids()
    # One progress line per task: validation and calibration, both profiles.
    assert len(lines) == 2 * (len(validation) + 2)
    choices = _read_csv(output / "choices.csv")
    # Rows per scenario and draw: P1 has two tasks, P4 three (with the NLMS sensitivity).
    assert len(choices) == len(validation) * 4 * (2 + 3)
    # Exact measurements: fast and full choices are the labels' own, with no flip and no added regret.
    assert all(float(row["added_regret_db"]) == 0.0 for row in choices)
    assert all(row["fast_flip"] == "0" and row["full_flip"] == "0" for row in choices)
    gate = summary["gate"]
    assert gate["stage_3_pass"] is True
    assert gate["per_profile"]["P1"]["top5"] == {
        "mean_added_regret_db": 0.0,
        "low": 0.0,
        "high": 0.0,
        "invalid_scenarios": 0,
        "pass": True,
    }
    # Costs: five fast tries of P1 for the top 5, and the search's tries times the charged count.
    top5 = [row for row in choices if row["task"] == "top5" and row["profile"] == "P1"]
    assert all(int(row["fast_symbols"]) == 5 * CHARGED_P1 and int(row["full_symbols"]) == 5 * 100_000 for row in top5)
    search = [row for row in choices if row["task"] == "search" and row["profile"] == "P1"]
    assert all(int(row["fast_symbols"]) == int(row["fast_evaluations"]) * CHARGED_P1 for row in search)
    # Exact coarse measurements rank like the labels (Spearman 1) and share the top 5.
    assert all(float(row["fast_coarse_spearman"]) == pytest.approx(1.0) for row in search)
    assert all(int(row["fast_coarse_top5_overlap"]) == 5 for row in search)
    # The manifest records the frozen cost of a fast try and of the acquisition.
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["charged_symbols"] == {"P1": CHARGED_P1, "P4": CHARGED_P1}
    assert manifest["acquisition_symbols"] == 17_600


def test_fast_checks_and_the_combined_choice(tmp_path, label_runs):
    summary = _run(tmp_path / "fast", label_runs)
    checks = summary["profiles"]["P1"]["checks"]
    # Physics top 1 loses exactly 1 dB everywhere (the boosted second-best candidate).
    assert checks["physics"]["regret_db"]["mean"] == pytest.approx(1.0)
    assert checks["physics"]["symbols"] == ACQUISITION
    # One check measures only that candidate: still 1 dB, and no help.
    one = checks["checks"]["1"]["measured"]
    assert one["regret_db"]["mean"] == pytest.approx(1.0) and one["helps"] is False
    assert one["symbols"] == ACQUISITION + CHARGED_P1
    # Two or more checks reach the best candidate (second in the top 5): a 1 dB reduction, which helps.
    for count in ("2", "3", "5"):
        entry = checks["checks"][count]["measured"]
        assert entry["regret_db"]["mean"] == pytest.approx(0.0)
        assert entry["reduction_db"]["mean"] == pytest.approx(1.0) and entry["helps"] is True
    assert checks["one_check_is_as_good"] is False
    # With weight 0 (below) the combined rule is the measured one, so the same counts help.
    assert checks["combined_helps"] == ["2", "3", "5"]
    # Calibration: exact measurements (sigma 0), so all the weight goes to the measurement.
    weights = summary["profiles"]["P1"]["calibration"]
    assert weights["sigma_measurement_db"] == 0.0 and weights["prediction_weight"] == 0.0
    # Prediction errors (1.5, 0, 0, 0, 0): centered squares 1.44 + 4 x 0.09 = 1.8 over 4 dof.
    assert weights["sigma_prediction_db"] == pytest.approx(np.sqrt(0.45))
    assert checks["checks"]["5"]["combined"]["regret_db"]["mean"] == pytest.approx(0.0)
    # The cost ratios of the symbol table.
    symbols = summary["profiles"]["P1"]["symbols"]
    assert symbols["physics_one_check"] == ACQUISITION + CHARGED_P1
    assert symbols["fast_search_over_physics"] == pytest.approx(symbols["fast_search"] / ACQUISITION)


def test_gate_fails_when_the_fast_check_misses_the_best(tmp_path, label_runs):
    # In draw 0 the best candidate measures 2 dB low, so the fast choices lose 1 dB there.
    def missing(*arguments):
        """The fake task with a 2 dB fast error on the best candidate in draw 0."""
        return _fake_task(*arguments, fast_error=2.0)

    summary = _run(tmp_path / "fast", label_runs, evaluate=missing)
    for task in fd.GATED_TASKS:
        entry = summary["gate"]["per_profile"]["P1"][task]
        # One draw in four loses 1 dB: 0.25 dB per scenario, above the 0.05 dB limit.
        assert entry["mean_added_regret_db"] == pytest.approx(0.25)
        assert entry["pass"] is False
    assert summary["gate"]["stage_3_pass"] is False
    task = summary["profiles"]["P1"]["tasks"]["top5"]
    assert task["fast_flip_rate"] == pytest.approx(0.25) and task["full_flip_rate"] == 0.0


def test_gate_fails_on_invalid_fast_choices(tmp_path, label_runs):
    # Every fast measurement invalid: no fast choice, so the added regret is undefined and the gate fails.
    def invalid(*arguments):
        """The fake task with every fast measurement invalid."""
        return _fake_task(*arguments, invalid_fast=True)

    summary = _run(tmp_path / "fast", label_runs, evaluate=invalid, profiles=("P1",))
    for task in fd.GATED_TASKS:
        entry = summary["gate"]["per_profile"]["P1"][task]
        assert entry["invalid_scenarios"] == len(_validation_ids())
        assert entry["pass"] is False
    # Without valid calibration measurements there is no weight, so no combined rule.
    assert "combined" not in summary["profiles"]["P1"]["checks"]["checks"]["1"]


def test_run_rejects_bad_input(tmp_path, label_runs):
    # Bad arguments fail before any work.
    with pytest.raises(FileExistsError):
        _run(tmp_path, label_runs)
    for changes in ({"profiles": ("P5",)}, {"workers": 0}, {"draws": 0}, {"calibration_count": True}):
        with pytest.raises(ValueError):
            _run(tmp_path / "new", label_runs, **changes)
    with pytest.raises(ValueError, match="at least one"):
        _run(tmp_path / "new", [])
    with pytest.raises(ValueError, match="no labels for P2"):
        _run(tmp_path / "new", label_runs, profiles=("P1", "P2"))
    with pytest.raises(ValueError, match="appears in"):
        _run(tmp_path / "new", [label_runs[1], label_runs[1]])
    assert not (tmp_path / "new").exists() and not (tmp_path / "new.checkpoint").exists()


def test_run_refuses_labels_without_least_squares(tmp_path):
    # Plan section 9.1: the labels are the full evaluator with LS; NLMS labels are refused.
    run_path = tmp_path / "nlms-labels"
    labels.run_labels(
        run_path,
        profiles=("P1",),
        config=CtleBenchmarkV2Config(trainer="nlms"),
        scenarios=_labels_subset(),
        measure=_measure,
        progress=None,
    )
    with pytest.raises(ValueError, match="'ls' trainer"):
        _run(tmp_path / "out", [run_path], profiles=("P1",))


def test_quick_mode_keeps_one_scenario_per_family(tmp_path, label_runs):
    # Quick: the first validation scenario of every family, one draw, two calibration scenarios.
    summary = fd.run_fast_diagnostic(tmp_path / "out", label_runs, profiles=("P1",), quick=True, evaluate=_fake_task, progress=None)
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["quick"] is True and manifest["draws"] == fd.QUICK_DRAWS
    assert manifest["calibration"]["count"] == fd.QUICK_CALIBRATION_COUNT
    # extended, continuous and stress-drift: one scenario each.
    assert summary["profiles"]["P1"]["tasks"]["top5"]["scenarios"] == 3


class _Stop(Exception):
    """Stands for a run that stops (a crash, a kill or a Ctrl+C) in the middle."""


def test_a_stopped_run_resumes_with_the_same_results(tmp_path, label_runs):
    # An uninterrupted run gives the reference files.
    whole = tmp_path / "whole"
    _run(whole, label_runs)
    assert not (tmp_path / "whole.checkpoint").exists()
    total = 2 * (len(_validation_ids()) + 2)

    # A second run stops after five tasks.
    output = tmp_path / "stopped"
    calls = []

    def stopping(*arguments):
        """The fake task, stopping the run at the sixth task."""
        if len(calls) == 5:
            raise _Stop
        calls.append((arguments[1], arguments[3]))
        return _fake_task(*arguments)

    with pytest.raises(_Stop):
        _run(output, label_runs, evaluate=stopping)
    assert not output.exists()
    assert len(list((tmp_path / "stopped.checkpoint").glob("*.pkl"))) == 5

    # Without --resume the run refuses; with it, only the missing tasks run.
    with pytest.raises(FileExistsError, match="--resume"):
        _run(output, label_runs)
    resumed = []
    lines = []

    def counting(*arguments):
        """The fake task, counting its calls."""
        resumed.append((arguments[1], arguments[3]))
        return _fake_task(*arguments)

    _run(output, label_runs, evaluate=counting, progress=lines.append, resume=True)
    assert len(resumed) == total - 5 and not set(resumed) & set(calls)
    assert len(lines) == total and lines[-1].startswith(f"[{total}/{total}]")
    # The outputs equal the uninterrupted run's, byte for byte, and the checkpoint is gone.
    for name in OUTPUT_FILES:
        assert (output / name).read_bytes() == (whole / name).read_bytes()
    assert not (tmp_path / "stopped.checkpoint").exists()


def test_resume_refuses_a_checkpoint_of_other_settings(tmp_path, label_runs):
    # A run stopped with four draws cannot be resumed with two: the fingerprints differ.
    def stopping(*arguments):
        """Stop at the first task."""
        raise _Stop

    with pytest.raises(_Stop):
        _run(tmp_path / "out", label_runs, evaluate=stopping)
    with pytest.raises(ValueError, match="other settings"):
        _run(tmp_path / "out", label_runs, draws=2, resume=True)


def test_selector_check_compares_the_top_1(tmp_path, label_runs):
    # The fake Stage 2 run agrees with the physics top 1 except for one P1 scenario.
    validation = _validation_ids()
    folder = _write_selector_run(tmp_path / "stage2-selector", mismatch=("P1", validation[0]))
    summary = _run(tmp_path / "out", label_runs, selector_run=folder)
    check = summary["selector_check"]
    assert check["compared"] == 2 * len(validation)
    assert check["matches"] == 2 * len(validation) - 1
    assert check["mismatches"] == [f"P1 {validation[0]}"]
    # The report states the comparison.
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert f"in {check['matches']} of {check['compared']} compared" in report


def test_selector_check_refuses_another_run_before_any_work(tmp_path, label_runs):
    # A folder of another diagnostic is refused at the start, before any task runs.
    folder = _write_selector_run(tmp_path / "stage2-selector")
    manifest = {"diagnostic_version": "x", "selector_version": physics.SELECTOR_VERSION}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    calls = []

    def counting(*arguments):
        """The fake task, counting its calls."""
        calls.append(arguments)
        return _fake_task(*arguments)

    with pytest.raises(ValueError, match="not a Stage 2 selector run"):
        _run(tmp_path / "out", label_runs, evaluate=counting, selector_run=folder)
    assert calls == [] and not (tmp_path / "out.checkpoint").exists()


def test_report_states_the_gate_and_the_notes(tmp_path, label_runs):
    # The report names the gate result, the idealization and the verdict of the fast-check study.
    summary = _run(tmp_path / "out", label_runs)
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "**Stage 3 gate: PASS.**" in report
    assert "Idealization: every clock lock uses the candidate's true pulse" in report
    # The verdict names its rule, and the combined rule's result stands next to it.
    assert "- P1, measured rule (the pre-registered verdict): more fast checks help (see the table)." in report
    assert "Combined rule: K = 2, 3, 5 help (mean reduction at most 1.000 dB)." in report
    # Symbol counts are printed with thousands separators.
    assert f"| {summary['profiles']['P1']['symbols']['fast_search']:,.0f} |" in report


def test_main_needs_an_output_folder_for_a_full_run(label_runs):
    # A full run must name its output folder, so it never writes into data/ by accident.
    with pytest.raises(SystemExit):
        fd.main(["--labels", str(label_runs[0])])


def test_main_passes_its_options_to_the_run(tmp_path, label_runs, monkeypatch, capsys):
    # --resume and --check-selector reach run_fast_diagnostic; the fake task does the work.
    seen = []
    original = fd.run_fast_diagnostic

    def fake_run(*args, **kwargs):
        """The real run with the fake task and small test settings."""
        seen.append((kwargs["resume"], kwargs["selector_run"]))
        return original(*args, evaluate=_fake_task, draws=1, calibration_count=1, **kwargs)

    monkeypatch.setattr(fd, "run_fast_diagnostic", fake_run)
    common = ["--labels", *map(str, label_runs), "--profiles", "p1", "--workers", "1"]
    assert fd.main(common + ["--output", str(tmp_path / "a")]) == 0
    assert "Stage 3 gate: PASS" in capsys.readouterr().out
    folder = _write_selector_run(tmp_path / "stage2-selector")
    fd.main(common + ["--output", str(tmp_path / "b"), "--resume", "--check-selector", str(folder)])
    assert seen == [(False, None), (True, folder)]


# ------------------------------------------------------------ real worker
def test_evaluate_task_runs_the_real_worker(monkeypatch):
    # The real per-task function on a continuous scenario with drifting aggressors. The
    # 1715-candidate noise model takes about a minute to build, so the catalog is cut to
    # the 54 candidates with shelf 0 or 2 and stage codes -2, 2 or 4 (A, B and C among them).
    small = tuple(
        candidate
        for candidate in CATALOG
        if candidate.indices[0] in (0, 2) and all(code in (-2, 2, 4) for code in candidate.indices[1:])
    )
    monkeypatch.setattr(diag, "stage1b_catalog", lambda shelf_zero: small)
    item = next(item for item in labels.label_scenarios(CONFIG, ("continuous",)) if item.scenario.crosstalk is not None)
    for profile in ("P1", "P4"):
        outcome = fd.evaluate_task(fd.KIND_VALIDATION, profile, item.scenario, item.scenario_id, CONFIG, 1)
        assert (outcome.kind, outcome.profile, outcome.scenario_id) == (fd.KIND_VALIDATION, profile, item.scenario_id)
        # The physics top 5, the selector's choice (the best prediction) first.
        assert len(outcome.top) == fd.TOP_K and len(set(outcome.top)) == fd.TOP_K
        assert outcome.predicted[0] == max(outcome.predicted)
        record = outcome.draws[0]
        # Every measurement is valid, and each search chose a candidate it measured.
        assert np.isfinite(record.fast_top).all() and np.isfinite(record.full_top).all()
        for search in (record.fast_search, record.full_search):
            assert search.chosen in search.scores and np.isfinite(search.scores[search.chosen])
        # Only P4 gets the NLMS sensitivity.
        assert (record.nlms_top is not None) == (profile in fd.NLMS_PROFILES)
    # A calibration task: the labels of its top 5 and one fast measurement of each per draw.
    calibration = fd.calibration_scenarios(CONFIG, 1)[0]
    outcome = fd.evaluate_task(fd.KIND_CALIBRATION, "P1", calibration.scenario, calibration.scenario_id, CONFIG, 2)
    assert np.isfinite(outcome.top_labels).all() and len(outcome.draws) == 2
    assert outcome.draws[0].full_top is None and outcome.draws[0].fast_search is None
    # New streams per draw: the two draws differ; both scatter around the labels by a few tenths of a dB.
    assert outcome.draws[0].fast_top != outcome.draws[1].fast_top
    errors = np.array([record.fast_top for record in outcome.draws]) - np.array(outcome.top_labels)
    assert np.abs(errors).max() < 1.0
