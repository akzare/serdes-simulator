"""Tests for the Stage 1a analysis tool (ctle_v2_analysis.py).

Small hand-made score matrices check each metric against numbers worked out
by hand. The end-to-end tests write a real diagnostic output directory from a
synthetic measure function (no simulation), analyze it, and check the numbers
the diagnostic itself also reports.
"""

import csv
import dataclasses
import json

import numpy as np
import pytest

from serdes_sim import ctle_v2_analysis as analysis
from serdes_sim import ctle_v2_diagnostic as diagnostic
from serdes_sim.ctle_benchmark_v2 import CandidateEvaluationV2, CtleBenchmarkV2Config
from serdes_sim.ctle_cascade_v2 import ctle_v2_catalog

# ---------------------------------------------------------------- unit tests


def test_factor_groups_collect_scenarios_with_equal_levels():
    levels = [{"loss": "12", "noise": "low"}, {"loss": "12", "noise": "high"}, {"loss": "28", "noise": "low"}]
    # No key: every scenario shares one table entry.
    assert analysis.factor_groups(levels, ()) == [[0, 1, 2]] * 3
    # Keyed by loss: the two 12 dB scenarios share an entry.
    assert analysis.factor_groups(levels, ("loss",)) == [[0, 1], [0, 1], [2]]
    # Keyed by both factors: every scenario has its own entry.
    assert analysis.factor_groups(levels, ("loss", "noise")) == [[0], [1], [2]]


def test_lookup_policy_regret_in_sample_and_leave_one_out():
    # Three scenarios (rows) and three candidates (columns).
    scores = np.array([[10.0, 6.0, 9.0], [9.0, 10.0, 8.0], [5.0, 10.0, 9.0]])
    everyone = [[0, 1, 2]] * 3
    # In-sample, the means are 8.0, 8.67 and 8.67: candidate 1 (the first of the tie) everywhere.
    np.testing.assert_allclose(analysis.lookup_policy_regret(scores, everyone, False), [4.0, 0.0, 0.0])
    # Leave-one-out: scenario 0 picks candidate 1 (means 7, 10, 8.5), scenario 1
    # picks candidate 2 (7.5, 8, 9) and scenario 2 picks candidate 0 (9.5, 8, 8.5).
    np.testing.assert_allclose(analysis.lookup_policy_regret(scores, everyone, True), [4.0, 2.0, 5.0])
    # One scenario per entry: in-sample is the oracle; leave-one-out has nothing to learn from.
    alone = [[0], [1], [2]]
    np.testing.assert_allclose(analysis.lookup_policy_regret(scores, alone, False), [0.0, 0.0, 0.0])
    assert np.isnan(analysis.lookup_policy_regret(scores, alone, True)).all()


def test_lookup_policy_never_picks_a_candidate_that_fails_somewhere():
    scores = np.array([[10.0, 6.0, 9.0], [9.0, 10.0, 8.0], [5.0, -np.inf, 9.0]])
    # Candidate 1 fails in scenario 2, so the means are 8.0, -inf and 8.67: candidate 2 is chosen.
    np.testing.assert_allclose(analysis.lookup_policy_regret(scores, [[0, 1, 2]] * 3, False), [1.0, 2.0, 0.0])
    # When no candidate is valid in every scenario, no entry can be chosen at all.
    empty = np.array([[1.0, 2.0], [-np.inf, -np.inf]])
    assert np.isnan(analysis.lookup_policy_regret(empty, [[0, 1]] * 2, False)).all()


def test_oracle_columns_take_the_first_of_equal_scores_and_flag_empty_rows():
    scores = np.array([[1.0, 3.0, 3.0], [-np.inf, -np.inf, -np.inf]])
    assert analysis.oracle_columns(scores).tolist() == [1, -1]


def _small_codes():
    # Shelf codes 0..1 and low codes 0..2; mid and high have a single code.
    # Columns: (S, L) = (0,0) (0,1) (0,2) (1,0) (1,1) (1,2).
    return np.array([[shelf, low, 0, 0] for shelf in range(2) for low in range(3)])


def test_best_with_code_fixed_takes_the_best_candidate_of_each_code():
    scores = np.array([[5.0, 6.0, 7.0, 6.0, 7.0, 9.0]])
    present, best = analysis.best_with_code_fixed(scores, _small_codes(), 0)
    # Shelf 0 holds columns 0-2 (best 7 dB), shelf 1 columns 3-5 (best 9 dB).
    assert present.tolist() == [0, 1]
    assert best.tolist() == [[7.0, 9.0]]


def test_edge_steps_count_edges_and_measure_the_inward_step():
    scores = np.array(
        [
            [5.0, 6.0, 7.0, 6.0, 7.0, 9.0],  # best (1,2): last shelf code and last low code
            [9.0, 8.0, 7.0, 8.0, 7.0, 6.0],  # best (0,0): first shelf code and first low code
            [5.0, 9.0, 5.0, 5.0, 8.0, 5.0],  # best (0,1): first shelf code, low code inside
        ]
    )
    edges = analysis.edge_steps(scores, _small_codes(), analysis.oracle_columns(scores))
    # Shelf: two best candidates at code 0, each 1 dB above shelf 1; one at code 1, 2 dB above shelf 0.
    assert edges["shelf"] == {
        "first": {"code": 0, "count": 2, "mean_step_db": 1.0},
        "last": {"code": 1, "count": 1, "mean_step_db": 2.0},
    }
    # Low: one best candidate at each edge.
    assert edges["low"] == {
        "first": {"code": 0, "count": 1, "mean_step_db": 1.0},
        "last": {"code": 2, "count": 1, "mean_step_db": 2.0},
    }
    # Controls with a single code have no edges.
    assert edges["mid"] is None and edges["high"] is None


def test_near_optimal_share_ignores_invalid_candidates_and_empty_scenarios():
    scores = np.array([[10.0, 9.8, 9.0, -np.inf], [-np.inf] * 4])
    # Distances 0, 0.2, 1.0 and infinity: 2, 2 and 3 of the 4 candidates. The
    # second scenario has no valid candidate and is left out.
    assert analysis.near_optimal_share(scores, (0.25, 0.5, 1.0)) == {"0.25": 0.5, "0.5": 0.5, "1": 0.75}


def test_spearman_handles_reversed_order_and_constant_input():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert analysis._spearman(x, 2 * x) == pytest.approx(1.0)
    assert analysis._spearman(x, -x) == pytest.approx(-1.0)
    # A constant side has no ranking.
    assert np.isnan(analysis._spearman(x, np.ones(4)))


def test_json_ready_replaces_non_finite_values_and_numpy_types():
    value = {"a": np.float64(np.nan), "b": [np.int64(3), np.inf, np.bool_(True)], 4: (1.5,)}
    assert analysis.json_ready(value) == {"a": None, "b": [3, None, True], "4": [1.5]}


# --------------------------------------------------------------- end to end

# Four declared scenarios: two losses times two noise levels, no crosstalk.
SCENARIO_IDS = (
    "loss-12-skin-035-noise-low-xt-none",
    "loss-12-skin-035-noise-high-xt-none",
    "loss-28-skin-035-noise-low-xt-none",
    "loss-28-skin-035-noise-high-xt-none",
)


def _scenarios():
    # The four scenarios above, taken from the diagnostic's declared grid.
    return tuple(
        item for item in diagnostic.diagnostic_scenarios(CtleBenchmarkV2Config()) if item.scenario_id in SCENARIO_IDS
    )


def _measure(profile, scenario, config, shift=0.0):
    # Synthetic measure function: 20 dB minus the squared code distance to a
    # target that depends on the loss, minus 4 dB at high noise, plus `shift`.
    target = (1, 4, 4, 4) if scenario.loss_db == 12.0 else (3, 0, 0, 0)
    penalty = 4.0 if scenario.sigma_post > 0.01 else 0.0
    results = []
    for candidate in ctle_v2_catalog():
        distance = sum((code - goal) ** 2 for code, goal in zip(candidate.indices, target))
        snr = 20.0 - distance - penalty + shift
        results.append(
            CandidateEvaluationV2(
                candidate_id=candidate.candidate_id,
                per_eye_snr_db=(snr, snr, snr),
                minimum_eye_snr_db=snr,
                training_mse=0.0,
                sampling_offset_ui=0.0,
                timing_locked=True,
                decision_errors=0,
                measured_symbols=1000,
                valid=True,
                invalid_reason=None,
            )
        )
    return tuple(results)


def _write_run(path, profiles=("P1", "P4"), shift=0.0):
    # A real diagnostic output directory, written from the synthetic measurements.
    return diagnostic.run_diagnostic(
        path,
        profiles=profiles,
        config=CtleBenchmarkV2Config(trainer="ls"),
        scenarios=_scenarios(),
        measure=lambda profile, scenario, config: _measure(profile, scenario, config, shift),
        progress=None,
    )


def test_analysis_agrees_with_the_diagnostic_and_with_hand_calculation(tmp_path):
    summary = _write_run(tmp_path / "run")
    run = analysis.load_run(tmp_path / "run")
    result = analysis.analyze(run, floor_db=17.0)
    assert list(result["profiles"]) == ["P1", "P4"]
    p1 = result["profiles"]["P1"]

    # Per-scenario headroom and shelf benefit equal the diagnostic's 625-candidate rows.
    with (tmp_path / "run" / "scenario_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = {r["scenario_id"]: r for r in csv.DictReader(stream) if r["profile"] == "P1" and r["catalog"] == "625"}
    for record in p1["scenarios"]:
        row = rows[record["scenario_id"]]
        assert record["oracle_id"] == row["oracle_id"]
        assert record["headroom_db"] == pytest.approx(float(row["headroom_vs_reference_db"]))
        assert record["shelf_benefit_db"] == pytest.approx(float(row["shelf_benefit_db"]))

    # The in-sample global policy is the diagnostic's best constant: S2-L2-M2-H2, 13 dB away from
    # both targets (distance 1 + 3 x 4), so its regret is 13 dB in every scenario.
    global_policy = p1["policies"][0]
    assert global_policy["policy"] == "global"
    assert p1["best_constant_id"] == "ctle-S2-L2-M2-H2"
    assert global_policy["in_sample_db"]["mean"] == pytest.approx(
        summary["profiles"]["P1"]["catalog_625"]["best_constant_regret_db"]["mean"]
    )
    assert global_policy["in_sample_db"]["mean"] == pytest.approx(13.0)
    # Leave-one-out: without one 12 dB scenario the table picks S2-L1-M1-H1, 28 dB away from
    # (1, 4, 4, 4); without one 28 dB scenario it picks S2-L3-M3-H3, 28 dB away from (3, 0, 0, 0).
    assert global_policy["leave_one_out_db"]["mean"] == pytest.approx(28.0)
    # A table per loss level always holds the target: no regret, in-sample or leave-one-out.
    by_loss = p1["policies"][1]
    assert by_loss["in_sample_db"]["max"] == pytest.approx(0.0)
    assert by_loss["leave_one_out_db"]["max"] == pytest.approx(0.0)
    # A table per loss and noise has one scenario per entry: nothing to learn from when it is left out.
    by_loss_noise = next(item for item in p1["policies"] if item["policy"] == "loss+noise")
    assert by_loss_noise["leave_one_out_db"]["count"] == 0

    # Operational floor 17 dB: only the two low-noise scenarios (best 20 dB) are kept.
    operational = p1["operational"]
    assert operational["scenarios_kept"] == 2
    # Headroom over S0-L2-M2-H2: 13 dB at 12 dB loss (distance 1 + 3 x 4) and 21 dB at 28 dB (9 + 3 x 4).
    assert operational["headroom_db"]["mean"] == pytest.approx(17.0)
    assert operational["headroom_db"]["min"] == pytest.approx(13.0)

    # Factor means: shelf benefit 1 dB at 12 dB loss (best shelf-off is S0-L4-M4-H4) and 9 dB at 28 dB.
    assert p1["factors"]["loss"]["12"]["shelf_benefit_db"] == pytest.approx(1.0)
    assert p1["factors"]["loss"]["28"]["shelf_benefit_db"] == pytest.approx(9.0)
    assert list(p1["factors"]["noise"]) == ["low", "high"]

    # Shelf fixed at code 0: regret 1 dB at 12 dB loss and 9 dB at 28 dB loss.
    fixed_off = p1["shelf"]["fixed_code_regret_db"]["0"]
    assert fixed_off["mean"] == pytest.approx(5.0)
    assert fixed_off["max"] == pytest.approx(9.0)
    # The best shelf code per channel: S1 for the 12 dB channel, S3 for the 28 dB one.
    assert p1["shelf"]["oracle_code_by_channel"] == {
        "loss 12 dB, skin 0.35": {"0": 0, "1": 2, "2": 0, "3": 0, "4": 0},
        "loss 28 dB, skin 0.35": {"0": 0, "1": 0, "2": 0, "3": 2, "4": 0},
    }

    # Best candidates S1-L4-M4-H4 and S3-L0-M0-H0: the low stage sits at both edges, 1 dB above
    # the inward neighbor; the shelf codes 1 and 3 are inside the catalog.
    assert p1["edges"]["low"]["first"] == {"code": 0, "count": 2, "mean_step_db": 1.0}
    assert p1["edges"]["low"]["last"] == {"code": 4, "count": 2, "mean_step_db": 1.0}
    assert p1["edges"]["shelf"]["first"]["count"] == 0 and p1["edges"]["shelf"]["last"]["count"] == 0
    assert p1["distinct_oracles"] == 2

    # Within 1 dB of the best: the best and its five neighbors at distance 1 (6 of 625).
    assert p1["near_optimal_share"]["1"] == pytest.approx(6 / 625)
    # Noise does not move the best candidate of a channel here.
    assert p1["distinct_oracles_per_channel"] == {"loss 12 dB, skin 0.35": 1, "loss 28 dB, skin 0.35": 1}
    # Synthetic measurements carry no LTP and no decision errors.
    assert p1["health"]["ltp_not_valid"] == 4 * 625
    assert p1["health"]["best_candidate_worst_symbol_error_ratio"] == 0.0


def test_comparison_of_two_runs(tmp_path):
    _write_run(tmp_path / "run")
    # The second run has P1 only, and every score 0.03 dB lower.
    _write_run(tmp_path / "other", profiles=("P1",), shift=-0.03)
    run, other = analysis.load_run(tmp_path / "run"), analysis.load_run(tmp_path / "other")
    comparison = analysis.compare_runs(run, other)
    # Only the common profile is compared.
    assert list(comparison["profiles"]) == ["P1"]
    p1 = comparison["profiles"]["P1"]
    assert p1["delta_db"]["mean"] == pytest.approx(-0.03)
    assert p1["delta_db"]["count"] == 4 * 625
    # A uniform shift keeps every ranking and every best candidate.
    assert p1["rank_correlation_all"]["min"] == pytest.approx(1.0)
    assert p1["rank_correlation_top"]["min"] == pytest.approx(1.0)
    assert p1["same_best_candidate"] == 4
    assert p1["regret_of_other_pick_db"]["max"] == pytest.approx(0.0)
    assert all(value == pytest.approx(-0.03) for value in p1["mean_delta_by_shelf_code_db"].values())
    assert len(p1["largest_drops"]) == analysis.LARGEST_DROPS

    # Runs on different scenarios, or without a common profile, cannot be compared.
    with pytest.raises(ValueError):
        analysis.compare_runs(run, dataclasses.replace(other, scenario_ids=other.scenario_ids[:-1]))
    with pytest.raises(ValueError):
        analysis.compare_runs(run, dataclasses.replace(other, profiles={}))


def test_load_run_rejects_a_missing_candidate_row(tmp_path):
    _write_run(tmp_path / "run", profiles=("P1",))
    path = tmp_path / "run" / "candidate_scores.csv"
    # Drop the last candidate row.
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 1 of"):
        analysis.load_run(tmp_path / "run")


def test_main_writes_markdown_and_json_and_leaves_the_run_unchanged(tmp_path):
    _write_run(tmp_path / "run")
    _write_run(tmp_path / "other", profiles=("P1",), shift=-0.03)
    report_before = (tmp_path / "run" / "report.md").read_text(encoding="utf-8")

    # Explicit output directory, with a comparison.
    out = tmp_path / "out"
    assert analysis.main([str(tmp_path / "run"), "--compare", str(tmp_path / "other"), "--output", str(out)]) == 0
    data = json.loads((out / analysis.JSON_NAME).read_text(encoding="utf-8"))
    assert data["analysis_version"] == analysis.ANALYSIS_VERSION
    assert data["comparison"]["trainer"] == "ls"
    markdown = (out / analysis.MARKDOWN_NAME).read_text(encoding="utf-8")
    for heading in ("## 1. Eye SNR levels", "## 4. Constant policies", "## 9. Comparison"):
        assert heading in markdown

    # Default output: the run directory. A second call replaces the analysis files only.
    for _ in range(2):
        assert analysis.main([str(tmp_path / "run")]) == 0
    assert (tmp_path / "run" / analysis.MARKDOWN_NAME).exists()
    assert "## 9. Comparison" not in (tmp_path / "run" / analysis.MARKDOWN_NAME).read_text(encoding="utf-8")
    assert (tmp_path / "run" / "report.md").read_text(encoding="utf-8") == report_before


def test_main_help_exits_cleanly():
    with pytest.raises(SystemExit) as exit_info:
        analysis.main(["--help"])
    assert exit_info.value.code == 0
