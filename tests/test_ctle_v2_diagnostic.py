"""Tests for the Stage 1a diagnostic (ctle_v2_diagnostic.py).

The metrics are checked on synthetic measurements with a known score surface,
so every expected number can be worked out by hand. Real evaluations are
covered by test_ctle_benchmark_v2.py.
"""

import csv
import json

import numpy as np
import pytest

from serdes_sim import ctle_v2_diagnostic as diagnostic
from serdes_sim.ctle_benchmark_v2 import CandidateEvaluationV2, CtleBenchmarkV2Config, CtleScenarioV2, input_noise_sigma
from serdes_sim.ctle_cascade_v2 import ctle_v2_catalog

# One PAM4 level unit in millivolts (800 mV between the outer levels -3 and +3).
LEVEL_UNIT_MV = 800.0 / 6.0


def _evaluation(candidate_id, snr, valid=True, locked=True):
    # A minimal synthetic measurement of one candidate.
    return CandidateEvaluationV2(
        candidate_id=candidate_id,
        per_eye_snr_db=(snr, snr, snr) if valid else (np.nan, np.nan, np.nan),
        minimum_eye_snr_db=snr if valid else -np.inf,
        training_mse=0.0,
        sampling_offset_ui=0.1,
        timing_locked=locked,
        decision_errors=0,
        measured_symbols=1000,
        valid=valid,
        invalid_reason=None if valid else "synthetic failure",
    )


def _synthetic_results(target, invalid=()):
    # Score = 20 dB minus the squared code distance to `target`, for all 625 candidates.
    results = {}
    for candidate in ctle_v2_catalog():
        distance = sum((code - goal) ** 2 for code, goal in zip(candidate.indices, target))
        results[candidate.candidate_id] = _evaluation(
            candidate.candidate_id, 20.0 - distance, valid=candidate.candidate_id not in invalid
        )
    return results


def _two_scenarios():
    # Two declared scenarios with different losses (12 and 28 dB).
    wanted = ("loss-12-skin-035-noise-low-xt-none", "loss-28-skin-065-noise-high-xt-icn3")
    return tuple(item for item in diagnostic.diagnostic_scenarios(CtleBenchmarkV2Config()) if item.scenario_id in wanted)


def _measure_by_loss(profile, scenario, config):
    # Fake measure function: at 12 dB the v1 reference is best, at 28 dB S4-L1-M1-H1 is.
    target = (0, 2, 2, 2) if scenario.loss_db == 12.0 else (4, 1, 1, 1)
    results = _synthetic_results(target)
    return tuple(results[candidate.candidate_id] for candidate in ctle_v2_catalog())


# ----------------------------------------------------------------- scenarios


def test_declared_grid_has_24_unique_scenarios_with_noise_in_millivolts():
    scenarios = diagnostic.diagnostic_scenarios(CtleBenchmarkV2Config())
    ids = {item.scenario_id for item in scenarios}
    # 3 losses x 2 skin shares x 2 noise levels x 2 crosstalk levels.
    assert len(scenarios) == 24
    assert len(ids) == 24
    assert set(diagnostic.QUICK_SCENARIO_IDS) <= ids
    # One scenario checked field by field.
    item = next(s for s in scenarios if s.scenario_id == "loss-20-skin-065-noise-high-xt-icn3")
    assert (item.scenario.loss_db, item.scenario.skin_fraction, item.scenario.seed) == (20.0, 0.65, 1)
    # 2 mV of post-CTLE noise, in level units.
    assert item.scenario.sigma_post == pytest.approx(2.0 / LEVEL_UNIT_MV)
    # sigma_in is chosen so the input noise is 5 mV rms after the AFE.
    assert item.scenario.sigma_in == pytest.approx(input_noise_sigma(5.0 / LEVEL_UNIT_MV, 16, 0.75))
    # 3 mV of ICN: FEXT = 3 x NEXT, and their powers add up to the total.
    crosstalk = item.scenario.crosstalk
    assert crosstalk.fext_rms == pytest.approx(3.0 * crosstalk.next_rms)
    assert np.hypot(crosstalk.next_rms, crosstalk.fext_rms) == pytest.approx(3.0 / LEVEL_UNIT_MV)
    # The "none" setting has no aggressors at all.
    assert all(s.scenario.crosstalk is None for s in scenarios if s.crosstalk.name == "none")


def test_crosstalk_for_icn_handles_zero_and_rejects_negative_levels():
    assert diagnostic.crosstalk_for_icn(0.0) is None
    with pytest.raises(ValueError):
        diagnostic.crosstalk_for_icn(-1.0)


# ------------------------------------------------------------ metric helpers


def test_best_index_prefers_the_highest_finite_score_and_the_smallest_id_on_ties():
    ids = ["c", "a", "b", "d"]
    # "a" and "b" tie at 2.0; "a" is the smaller ID.
    assert diagnostic.best_index([1.0, 2.0, 2.0, -np.inf], ids) == 1
    # NaN and -inf (invalid candidates) are ignored.
    assert diagnostic.best_index([np.nan, -np.inf, 0.5, 0.1], ids) == 2
    # Nothing finite: no best candidate.
    assert diagnostic.best_index([-np.inf, np.nan, -np.inf, -np.inf], ids) is None


def test_best_constant_skips_candidates_that_fail_in_any_scenario():
    ids = ["a", "b", "c"]
    # "c" has the best score where it is valid, but it fails in scenario 2.
    table = np.array([[10.0, 12.0, 30.0], [10.0, 12.0, -np.inf]])
    assert diagnostic.best_constant_index(table, ids) == 1
    # The table needs one column per candidate ID.
    with pytest.raises(ValueError):
        diagnostic.best_constant_index(table, ["a", "b"])


def test_catalog_metrics_on_a_known_score_surface():
    catalog = ctle_v2_catalog()
    # Optimum at S3-L1-M3-H1; one far-away candidate is invalid.
    results = _synthetic_results((3, 1, 3, 1), invalid={"ctle-S4-L4-M4-H4"})
    row = diagnostic.catalog_metrics(results, catalog, "ctle-S0-L2-M2-H2", "ctle-S2-L2-M2-H2", "ctle-S2-L2-M2-H2")
    assert row["candidates"] == 625
    assert row["invalid_candidates"] == 1
    assert row["unlocked_candidates"] == 0
    assert row["oracle_id"] == "ctle-S3-L1-M3-H1"
    assert row["oracle_shelf_code"] == 3
    assert row["oracle_snr_db"] == 20.0
    # Reference (0, 2, 2, 2): squared distance 9 + 1 + 1 + 1 = 12, so 12 dB of headroom.
    assert row["headroom_vs_reference_db"] == pytest.approx(12.0)
    # Center (2, 2, 2, 2): squared distance 1 + 1 + 1 + 1 = 4.
    assert row["headroom_vs_center_db"] == pytest.approx(4.0)
    assert row["best_constant_regret_db"] == pytest.approx(4.0)
    # Every other candidate is at least 1 dB worse, so the oracle has no near tie.
    assert row["near_ties"] == 1
    # Coarse-to-fine reaches the optimum: zero regret, 81 coarse points plus neighbors.
    assert row["coarse_to_fine_id"] == "ctle-S3-L1-M3-H1"
    assert row["coarse_to_fine_regret_db"] == 0.0
    assert 81 < row["coarse_to_fine_evaluations"] <= 81 + 80


def test_catalog_metrics_leave_values_missing_without_a_valid_candidate():
    catalog = ctle_v2_catalog(include_shelf=False)
    results = {c.candidate_id: _evaluation(c.candidate_id, 0.0, valid=False, locked=False) for c in catalog}
    row = diagnostic.catalog_metrics(results, catalog, "ctle-S0-L2-M2-H2", "ctle-S0-L2-M2-H2", None)
    # Failures are counted ...
    assert row["invalid_candidates"] == 125
    assert row["unlocked_candidates"] == 125
    # ... and everything that needs a valid candidate is missing.
    assert row["oracle_id"] == ""
    assert np.isnan(row["headroom_vs_reference_db"])
    assert np.isnan(row["coarse_to_fine_regret_db"])


# ------------------------------------------------------- rows and the summary


def test_rows_and_summary_on_synthetic_measurements():
    catalog = ctle_v2_catalog()
    scenarios = _two_scenarios()
    results = {("P1", item.scenario_id): _measure_by_loss("P1", item.scenario, None) for item in scenarios}
    rows = diagnostic.build_scenario_rows(results, ("P1",), scenarios, catalog)
    # One row per scenario and catalog.
    assert len(rows) == 4
    row = {(r["scenario_id"], r["catalog"]): r for r in rows}
    low_loss, high_loss = (item.scenario_id for item in scenarios)

    # 12 dB: the v1 reference is the optimum in both catalogs.
    assert row[(low_loss, "625")]["headroom_vs_reference_db"] == 0.0
    assert row[(low_loss, "625")]["shelf_benefit_db"] == 0.0
    # 28 dB, target (4, 1, 1, 1): 625 oracle 20 dB; 125 oracle (0, 1, 1, 1) at 20 - 16 = 4 dB;
    # reference (0, 2, 2, 2) at 20 - 19 = 1 dB.
    assert row[(high_loss, "625")]["headroom_vs_reference_db"] == pytest.approx(19.0)
    assert row[(high_loss, "125")]["headroom_vs_reference_db"] == pytest.approx(3.0)
    assert row[(high_loss, "625")]["shelf_benefit_db"] == pytest.approx(16.0)
    # The shelf benefit is only defined on the 625 rows.
    assert np.isnan(row[(high_loss, "125")]["shelf_benefit_db"])
    # Best constant over both scenarios minimizes the summed distance: shelf 2, other codes 1 or 2;
    # the smallest ID among the ties wins.
    assert row[(low_loss, "625")]["best_constant_id"] == "ctle-S2-L1-M1-H1"
    assert row[(low_loss, "125")]["best_constant_id"] == "ctle-S0-L1-M1-H1"

    summary = diagnostic.summarize(rows, ("P1",))
    profile = summary["profiles"]["P1"]
    # Means over the two scenarios.
    assert profile["catalog_625"]["headroom_vs_reference_db"]["mean"] == pytest.approx(9.5)
    assert profile["catalog_125"]["headroom_vs_reference_db"]["mean"] == pytest.approx(1.5)
    # Regret of S2-L1-M1-H1: 7 dB at 12 dB loss, 4 dB at 28 dB loss.
    assert profile["catalog_625"]["best_constant_regret_db"]["mean"] == pytest.approx(5.5)
    assert profile["shelf"]["benefit_db"]["mean"] == pytest.approx(8.0)
    assert profile["shelf"]["oracle_shelf_codes"] == {"S0": 1, "S1": 0, "S2": 0, "S3": 0, "S4": 1}
    assert profile["catalog_625"]["mean_by_loss_db"]["28"]["headroom_vs_reference_db"] == pytest.approx(19.0)
    # 9.5 dB of mean headroom passes the 0.5 dB gate.
    assert summary["gate"]["per_profile"]["P1"]["pass"]
    assert summary["gate"]["stage_1_pass"]


def test_gate_fails_when_the_reference_is_always_best():
    catalog = ctle_v2_catalog()
    scenarios = _two_scenarios()
    # The v1 reference is the optimum everywhere: zero headroom.
    reference_best = _synthetic_results((0, 2, 2, 2))
    results = {
        ("P3", item.scenario_id): tuple(reference_best[c.candidate_id] for c in catalog) for item in scenarios
    }
    summary = diagnostic.summarize(diagnostic.build_scenario_rows(results, ("P3",), scenarios, catalog), ("P3",))
    assert summary["gate"]["per_profile"]["P3"]["mean_headroom_625_db"] == 0.0
    assert not summary["gate"]["stage_1_pass"]


def test_describe_ignores_missing_values():
    stats = diagnostic.describe([1.0, np.nan, 3.0, np.inf])
    assert stats["count"] == 2 and stats["non_finite"] == 2
    assert stats["mean"] == 2.0 and stats["max"] == 3.0
    # With no finite value the statistics are None (null in JSON).
    assert diagnostic.describe([np.nan])["mean"] is None


# ----------------------------------------------------------------- end to end


def test_run_diagnostic_writes_all_outputs_and_refuses_to_overwrite(tmp_path):
    scenarios = _two_scenarios()
    output = tmp_path / "diagnostic"
    lines = []
    summary = diagnostic.run_diagnostic(
        output,
        profiles=("P1", "P4"),
        config=CtleBenchmarkV2Config(trainer="ls"),
        scenarios=scenarios,
        workers=1,
        measure=_measure_by_loss,
        progress=lines.append,
    )
    # The five output files.
    assert sorted(path.name for path in output.iterdir()) == [
        "candidate_scores.csv",
        "manifest.json",
        "report.md",
        "scenario_summary.csv",
        "summary.json",
    ]
    # One progress line per profile and scenario.
    assert len(lines) == 4
    # One candidate row per profile, scenario and candidate; one summary row per catalog too.
    with (output / "candidate_scores.csv").open(encoding="utf-8", newline="") as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == 2 * 2 * 625
    with (output / "scenario_summary.csv").open(encoding="utf-8", newline="") as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == 2 * 2 * 2
    # summary.json holds exactly the returned summary.
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == summary
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["diagnostic_version"] == diagnostic.DIAGNOSTIC_VERSION
    assert manifest["catalog"]["candidates"] == 625
    assert [item["scenario_id"] for item in manifest["scenarios"]] == [item.scenario_id for item in scenarios]
    assert "Stage 1 gate: pass" in (output / "report.md").read_text(encoding="utf-8")
    # A second run into the same directory is refused before any measurement.
    with pytest.raises(FileExistsError):
        diagnostic.run_diagnostic(output, scenarios=scenarios, measure=_measure_by_loss, progress=None)


@pytest.mark.parametrize(
    "arguments",
    [
        dict(profiles=("P9",)),  # unknown profile
        dict(profiles=("P1", "P1")),  # repeated profile
        dict(workers=0),  # no workers
    ],
)
def test_run_diagnostic_rejects_invalid_arguments(tmp_path, arguments):
    with pytest.raises(ValueError):
        diagnostic.run_diagnostic(tmp_path / "out", scenarios=_two_scenarios(), progress=None, **arguments)


def test_measure_scenario_returns_one_result_per_catalog_candidate(monkeypatch):
    # Shrink the catalog to three candidates so the real evaluator runs quickly.
    small_catalog = ctle_v2_catalog()[:3]
    monkeypatch.setattr(diagnostic, "ctle_v2_catalog", lambda shelf_zero: small_catalog)
    config = CtleBenchmarkV2Config(
        channel_fft_size=2048,
        filter_fft_size=4096,
        adaptation_symbols=2000,
        measurement_symbols=2000,
        pulse_post=40,
        noise_taps=32,
        noise_fft_size=512,
        trainer="ls",
    )
    results = diagnostic.measure_scenario("P1", CtleScenarioV2(12.0, 0.5, 0.05, 0.005, seed=1), config)
    assert [r.candidate_id for r in results] == [c.candidate_id for c in small_catalog]
    assert all(r.valid for r in results)


def test_parse_profiles_and_help():
    assert diagnostic.parse_profiles("p1, P4") == ("P1", "P4")
    for bad in ("P5", "P1,P1", ""):
        with pytest.raises(Exception):
            diagnostic.parse_profiles(bad)
    # --help prints the options and exits with code 0.
    with pytest.raises(SystemExit) as exit_info:
        diagnostic.main(["--help"])
    assert exit_info.value.code == 0
