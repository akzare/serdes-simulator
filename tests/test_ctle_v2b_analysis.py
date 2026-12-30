"""Tests for the Stage 1b analysis (ctle_v2b_analysis.py).

The metrics are checked on small hand-made score matrices, so every expected
number can be worked out by hand. The loader, the combination of a run split
by profile, the report and the command line are checked on synthetic Stage 1b
runs: the real diagnostic writes them, with a fake measure function whose
score surface is known.
"""

import json

import numpy as np
import pytest

from serdes_sim import ctle_v2b_analysis as analysis
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import CandidateEvaluationV2, CtleBenchmarkV2Config

# The diagnostic's default evaluator settings.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# Every declared Stage 1b scenario, and the family of each (keyed by the frozen scenario).
ALL_SCENARIOS = diag.diagnostic_scenarios(CONFIG)
FAMILY_OF = {item.scenario: item.family for item in ALL_SCENARIOS}
# Best codes (shelf, low, mid, high) of the known surface: the reference
# candidate for base and stress, the new edge of the low stage for extended.
BASE_TARGET = (0, 2, 2, 2)
EXTENDED_TARGET = (2, -2, 2, 2)
# Sampling offset (UI) of the extended family's best candidate: a timing shift.
SHIFTED_OFFSET_UI = -0.25
# IDs of the two targets.
REFERENCE_ID = "ctle-S0-L2-M2-H2"
EXTENDED_BEST_ID = "ctle-S2-L-2-M2-H2"


def _score(scenario, codes):
    """Known surface: 20 dB minus loss / 4 minus the squared code distance to the family's target.

    The stress family is 0.5 dB below the base surface everywhere.
    """
    family = FAMILY_OF[scenario]
    target = EXTENDED_TARGET if family == "extended" else BASE_TARGET
    penalty = 0.5 if family == "stress" else 0.0
    distance = sum((code - goal) ** 2 for code, goal in zip(codes, target))
    return 20.0 - scenario.loss_db / 4 - distance - penalty


def _offset(scenario, codes):
    """Sampling offset (UI): the extended family's best candidate samples early, every other one at the peak."""
    shifted = FAMILY_OF[scenario] == "extended" and tuple(codes) == EXTENDED_TARGET
    return SHIFTED_OFFSET_UI if shifted else 0.0


def _measure(profile, scenario, config):
    """Fake measure function: the whole 1715 catalog, in catalog order, from the known surface."""
    results = []
    for candidate in diag.stage1b_catalog(config.shelf_zero):
        snr = _score(scenario, candidate.indices)
        results.append(
            CandidateEvaluationV2(
                candidate_id=candidate.candidate_id,
                per_eye_snr_db=(snr, snr, snr),
                minimum_eye_snr_db=snr,
                training_mse=0.0,
                sampling_offset_ui=_offset(scenario, candidate.indices),
                timing_locked=True,
                decision_errors=0,
                measured_symbols=1000,
                ltp=None,
            )
        )
    return tuple(results)


def _subset(centers=diag.STRESS_CENTER_IDS):
    """The centers, their extended versions and two stress variants of each (8 scenarios for both centers)."""
    wanted = set(centers)
    wanted |= {f"ext-{center}" for center in centers}
    wanted |= {f"stress-{name}-{center}" for name in ("rlm", "pvt-slow") for center in centers}
    return tuple(item for item in ALL_SCENARIOS if item.scenario_id in wanted)


def _write_run(path, profiles, scenarios=None):
    """Write a synthetic Stage 1b run with the real diagnostic and the fake measure; returns its path."""
    diag.run_diagnostic(
        path,
        profiles=profiles,
        config=CONFIG,
        scenarios=_subset() if scenarios is None else scenarios,
        measure=_measure,
        progress=None,
    )
    return path


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Three synthetic runs on the same 8 scenarios: P1 and P4 together, P1 alone and P4 alone."""
    root = tmp_path_factory.mktemp("stage1b")
    return {
        "both": _write_run(root / "both", ("P1", "P4")),
        "p1": _write_run(root / "p1", ("P1",)),
        "p4": _write_run(root / "p4", ("P4",)),
    }


@pytest.fixture(scope="module")
def result(runs):
    """The analysis of the combined P1 + P4 run."""
    return analysis.analyze(analysis.load_stage1b_runs([runs["both"]]))


# ------------------------------------------------------------------ settings


def test_settings_defaults_and_validation():
    """Defaults are the documented values; a list becomes a tuple; bad values are rejected with ValueError."""
    settings = analysis.AnalysisSettings()
    assert settings.operational_floor_db == 11.0 and settings.timing_shift_ui == 0.15
    assert analysis.AnalysisSettings(tie_widths_db=[0.1, 0.5]).tie_widths_db == (0.1, 0.5)
    for bad in (
        {"operational_floor_db": True},  # bool is not a number here
        {"spread_width_db": float("nan")},  # NaN
        {"tie_widths_db": (0.5, 0.1)},  # not increasing
        {"tie_widths_db": ()},  # empty
        {"tie_widths_db": (0.0, 0.1)},  # not positive
        {"mean_regret_limit_db": -0.05},  # negative limit
        {"timing_shift_ui": 0.5},  # half a UI or more
    ):
        with pytest.raises(ValueError):
            analysis.AnalysisSettings(**bad)


# ------------------------------------------------------------ basic metrics


def test_masked_oracle_and_best_offsets():
    """The oracle within a mask ignores the other columns; a row without a valid candidate has no offset."""
    scores = np.array([[1.0, 5.0, 3.0], [-np.inf, -np.inf, -np.inf]])
    mask = np.array([True, False, True])
    # Row 0: column 1 is outside the mask, so the best is 3.0; row 1 has nothing valid.
    assert analysis.masked_oracle(scores, mask).tolist() == [3.0, -np.inf]
    offsets = np.array([[0.0, 0.2, -0.3], [0.1, 0.1, 0.1]])
    values = analysis.best_offsets(offsets, np.array([2, -1]))
    assert values[0] == -0.3 and np.isnan(values[1])


def test_floor_counts_split_pass_rescue_and_failure():
    """Reference passes, rescues per catalog and failures follow their definitions."""
    reference = np.array([12.0, 9.0, 9.0, 8.0])
    oracles = {
        "125": np.array([12.0, 10.0, 9.5, 8.0]),
        "625": np.array([12.5, 11.0, 10.0, 8.5]),
        "1715": np.array([13.0, 11.5, 11.0, 9.0]),
    }
    counts = analysis.floor_counts(reference, oracles, [0, 1, 2, 3], 11.0)
    # Row 0 passes with the reference; rows 1 and 2 need a better CTLE; row 3 fails with every one.
    assert counts["reference_passes"] == 1
    assert counts["rescued"] == {"125": 0, "625": 1, "1715": 2}
    assert counts["fails_anyway"] == 1 and counts["scenarios"] == 4


def test_timing_shift_counts_use_the_absolute_offset():
    """Early and late samples both count as shifted when they are beyond the threshold."""
    offsets = np.array([-0.25, 0.2, 0.05, np.nan])
    counts = analysis.timing_shift_counts(offsets, [0, 1, 2, 3], 0.15)
    assert counts["scenarios"] == 4 and counts["shifted"] == 2
    # The mean is over the finite offsets: (-0.25 + 0.2 + 0.05) / 3 = 0.
    assert counts["mean_offset_ui"] == pytest.approx(0.0)


def test_stale_regrets_keep_the_old_best_candidate():
    """The regret is the new best minus the new score of the old best; an old row without a valid candidate gives NaN."""
    scores = np.array(
        [
            [10.0, 8.0, 7.0],  # old scenario: column 0 is best
            [9.0, 11.0, 7.0],  # new scenario: column 1 is best, column 0 scores 9
            [-np.inf, -np.inf, -np.inf],  # a scenario without a valid candidate
        ]
    )
    regrets = analysis.stale_regrets(scores, [(1, 0), (0, 0), (1, 2)])
    assert regrets[0] == pytest.approx(2.0)
    assert regrets[1] == 0.0
    assert np.isnan(regrets[2])


def test_edge_gains_compare_with_the_best_candidate_without_the_edge_code():
    """A best candidate at the first shelf code gains the difference to the best one without that code."""
    # Three candidates that differ only in the shelf code; the stages have one code each.
    codes = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]])
    scores = np.array([[5.0, 4.0, 1.0], [1.0, 2.0, 3.0]])
    gains = analysis.edge_gains(scores, codes, [0, 1])
    # Row 0 is best at code 0 (gain 5 - 4 = 1); row 1 is best at code 2 (gain 3 - 2 = 1).
    assert gains["shelf"]["first"] == {"code": 0, "count": 1, "mean_gain_db": 1.0, "max_gain_db": 1.0}
    assert gains["shelf"]["last"]["count"] == 1 and gains["shelf"]["last"]["mean_gain_db"] == pytest.approx(1.0)
    # A control with a single code has no edge.
    assert gains["low"] is None and gains["mid"] is None and gains["high"] is None


def test_surface_shape_counts_close_candidates_and_their_code_spread():
    """Counts within each width include the best candidate; the spread is over the candidates within the spread width."""
    codes = np.array([[0, 0, 0, 0], [0, 3, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]])
    scores = np.array([[10.0, 9.96, 9.8, 9.0]])
    shape = analysis.surface_shape(scores, codes, [0], (0.05, 0.25, 1.0), 0.05)
    assert shape["median_within"] == {"0.05": 2.0, "0.25": 3.0, "1": 4.0}
    # The two candidates within 0.05 dB differ only in the low code (0 and 3).
    assert shape["median_code_spread"] == {"shelf": 0.0, "low": 3.0, "mid": 0.0, "high": 0.0}
    assert shape["distinct_best"] == 1 and shape["scenarios"] == 1


def test_fixed_setting_regrets_in_sample_leave_one_out_and_base_chosen():
    """Each fixed setting's regret, on a small table where every choice can be worked out by hand."""
    # Columns: candidate A, B, C. Rows 0-1 are base scenarios, rows 2-4 the family under test.
    scores = np.array(
        [
            [10.0, 9.0, 8.0],  # base, loss 12: A best
            [7.0, 9.0, 6.0],  # base, loss 28: B best
            [10.0, 8.0, 9.0],  # family, loss 12: A best
            [9.0, 10.0, 6.0],  # family, loss 12: B best
            [5.0, 6.0, 8.0],  # family, loss 28: C best
        ]
    )
    levels = [{"loss": loss} for loss in ("12", "28", "12", "12", "28")]
    fixed = analysis.fixed_setting_regrets(scores, levels, [2, 3, 4], [0, 1], 0, ("A", "B", "C"))
    # In sample: mean scores A 8.0, B 8.0, C 7.67; the tie goes to A (first column):
    # regrets 0, 1 and 3, mean 4 / 3.
    assert fixed["in_sample_constant_id"] == "A"
    assert fixed["in_sample_constant"]["mean"] == pytest.approx(4 / 3)
    # Leave-one-out: row 2 uses B (means of rows 3-4: A 7, B 8, C 7), regret 10 - 8 = 2;
    # row 3 uses C (rows 2 and 4: A 7.5, B 7, C 8.5), regret 10 - 6 = 4;
    # row 4 uses A (rows 2-3: A 9.5, B 9, C 7.5), regret 8 - 5 = 3.
    assert fixed["loo_constant"]["mean"] == pytest.approx((2 + 4 + 3) / 3)
    # Loss table, leave-one-out: row 2 uses row 3's best B (2), row 3 uses row 2's best A (1);
    # row 4 is alone at loss 28, so it has no entry.
    assert fixed["loo_loss_table"]["mean"] == pytest.approx(1.5) and fixed["loo_loss_table"]["non_finite"] == 1
    # Base-chosen constant: base means A 8.5, B 9.0, C 7.0 -> B: regrets 2, 0, 2.
    assert fixed["base_constant_id"] == "B" and fixed["base_constant"]["mean"] == pytest.approx(4 / 3)
    # Base-chosen loss table: loss 12 -> A, loss 28 -> B: regrets 0, 1, 2.
    assert fixed["base_loss_table_ids"] == {"12": "A", "28": "B"}
    assert fixed["base_loss_table"]["mean"] == pytest.approx(1.0)
    # The reference (column 0, A) has the regrets 0, 1 and 3.
    assert fixed["reference"]["mean"] == pytest.approx(4 / 3)


def test_coarse_to_fine_quality_against_the_bar():
    """The bar needs both the mean and the 95th percentile within their limits."""
    good = analysis.coarse_to_fine_quality(np.array([0.0, 0.0, 0.04]), np.array([100.0, 110.0, 120.0]), 0.05, 0.2)
    assert good["meets_bar"] and good["mean_evaluations"] == pytest.approx(110.0)
    bad = analysis.coarse_to_fine_quality(np.array([0.0, 0.1, 0.3]), np.array([100.0, 100.0, 100.0]), 0.05, 0.2)
    assert not bad["meets_bar"]
    # Two of three regrets exceed 0.05 dB, one exceeds 0.2 dB.
    assert bad["share_over_mean_limit"] == pytest.approx(2 / 3) and bad["share_over_p95_limit"] == pytest.approx(1 / 3)


def test_paired_changes_are_new_minus_old():
    """Best, reference and headroom changes of a pair, with the reference in column 0."""
    scores = np.array([[10.0, 12.0], [9.0, 10.0]])
    changes = analysis.paired_changes(scores, 0, [(1, 0)])
    # Best 10 - 12 = -2, reference 9 - 10 = -1, headroom (10 - 9) - (12 - 10) = -1.
    assert changes.tolist() == [[-2.0, -1.0, -1.0]]


# ---------------------------------------------------------- synthetic run


def test_gate_recap_and_floor_on_the_known_surface(result):
    """Gate headroom 12 / 16 / 20 dB and the pass-or-fail counts that the known surface implies."""
    for name in ("P1", "P4"):
        profile = result["profiles"][name]
        assert profile["gate"]["mean_headroom_db"] == {"125": 12.0, "625": 16.0, "1715": 20.0}
        assert profile["gate"]["pass"] is True
        # Extended: the reference scores -3 and -7 dB; the best is 17 and 13 dB (1715), 13 and 9 dB (625).
        floor = profile["families"]["extended"]["floor"]
        assert floor["reference_passes"] == 0 and floor["fails_anyway"] == 0
        assert floor["rescued"] == {"125": 0, "625": 1, "1715": 2}
        # Base: the reference is the best candidate and passes everywhere.
        assert profile["families"]["base"]["floor"]["reference_passes"] == 2
        assert profile["families"]["stress"]["best_snr_by_loss_db"] == {"12": 16.5, "28": 12.5}


def test_timing_stale_choice_and_paired_changes_on_the_known_surface(result):
    """The shifted extended best, the 20 dB stale regret, zero stress regret and the paired changes."""
    profile = result["profiles"]["P1"]
    # The extended family's best candidate samples 0.25 UI early in both scenarios.
    timing = profile["families"]["extended"]["timing"]["icn3"]
    assert timing["12"] == {"scenarios": 1, "shifted": 1, "mean_offset_ui": SHIFTED_OFFSET_UI}
    assert profile["families"]["base"]["timing"]["icn3"]["28"]["shifted"] == 0
    # Keeping the base best (the reference) in the extended scenarios loses the full 20 dB.
    assert profile["stale_extended"]["all"]["mean"] == pytest.approx(20.0)
    assert set(profile["stale_extended"]["by_crosstalk_and_loss"]["icn3"]) == {"12", "28"}
    # The stress surface keeps its best candidate, so keeping it costs nothing.
    for variant in ("rlm", "pvt-slow"):
        for loss in ("12", "28"):
            assert profile["stale_stress"][variant][loss] == {"regret_db": 0.0, "center_shifted": False}
    # Extended minus base: the best SNR is unchanged, the reference drops 20 dB.
    assert profile["extended_minus_base"]["by_loss"]["12"]["best_change_db"] == 0.0
    assert profile["extended_minus_base"]["by_crosstalk"]["icn3"]["headroom_change_db"] == pytest.approx(20.0)


def test_edges_surface_and_fixed_settings_on_the_known_surface(result):
    """Edge gains of 1 dB, eight candidates within 1 dB, and the fixed-setting regrets."""
    families = result["profiles"]["P4"]["families"]
    # Base best uses shelf code 0 (an edge); extended best uses low code -2 (the other edge).
    assert families["base"]["edges"]["shelf"]["first"] == {"code": 0, "count": 2, "mean_gain_db": 1.0, "max_gain_db": 1.0}
    assert families["extended"]["edges"]["low"]["first"]["count"] == 2
    assert families["extended"]["edges"]["low"]["first"]["mean_gain_db"] == 1.0
    assert families["extended"]["edges"]["shelf"]["first"]["count"] == 0
    # One candidate at distance 0 and seven at distance 1 (1 dB) in either family.
    for family in ("base", "extended"):
        surface = families[family]["surface"]
        assert surface["median_within"] == {"0.05": 1.0, "0.1": 1.0, "0.25": 1.0, "0.5": 1.0, "1": 8.0}
        assert surface["distinct_best"] == 1
    # Fixed settings in the extended family: its own constant is perfect, the base choice loses 20 dB.
    fixed = families["extended"]["fixed_settings"]
    assert fixed["in_sample_constant_id"] == EXTENDED_BEST_ID and fixed["in_sample_constant"]["mean"] == 0.0
    assert fixed["base_constant_id"] == REFERENCE_ID and fixed["base_constant"]["mean"] == pytest.approx(20.0)
    assert fixed["base_loss_table"]["mean"] == pytest.approx(20.0)
    # Each loss has a single extended scenario, so the leave-one-out loss table has no entry.
    assert fixed["loo_loss_table"]["mean"] is None
    # The smooth surface lets coarse-to-fine find the best candidate.
    assert families["extended"]["coarse_to_fine"]["regret_db"]["mean"] == 0.0
    assert families["extended"]["coarse_to_fine"]["meets_bar"] is True


def test_scenario_records_name_the_best_candidate(result):
    """One record per scenario, with the best candidate, its offset and its stale regret."""
    records = {item["scenario_id"]: item for item in result["profiles"]["P1"]["scenarios"]}
    assert len(records) == 8
    extended = records[f"ext-{diag.STRESS_CENTER_IDS[0]}"]
    assert extended["oracle_id"] == EXTENDED_BEST_ID and extended["timing_shifted"] is True
    assert extended["headroom_db"] == pytest.approx(20.0) and extended["stale_regret_db"] == pytest.approx(20.0)
    # A base scenario has no scenario it was built from, so no stale regret.
    assert records[diag.STRESS_CENTER_IDS[0]]["stale_regret_db"] is None


# ------------------------------------------------------------------ loading


def test_a_run_split_by_profile_gives_the_same_analysis(runs, result):
    """P1 and P4 measured into two directories are analyzed exactly like one run, in profile order."""
    split = analysis.analyze(analysis.load_stage1b_runs([runs["p4"], runs["p1"]]))
    assert list(split["profiles"]) == ["P1", "P4"]
    assert analysis.stage1a_analysis.json_ready(split["profiles"]) == analysis.stage1a_analysis.json_ready(result["profiles"])
    assert len(split["run"]["paths"]) == 2


def test_loader_rejects_runs_that_cannot_be_combined(runs, tmp_path):
    """No directory, a profile in two runs, different scenarios, a Stage 1a run and a missing manifest are refused."""
    with pytest.raises(ValueError):
        analysis.load_stage1b_runs([])
    # The same profile twice.
    with pytest.raises(ValueError, match="more than one run"):
        analysis.load_stage1b_runs([runs["p1"], runs["both"]])
    # Other scenarios: only the 12 dB center and its variants.
    other = _write_run(tmp_path / "other", ("P4",), _subset(diag.STRESS_CENTER_IDS[:1]))
    with pytest.raises(ValueError, match="differ in scenarios"):
        analysis.load_stage1b_runs([runs["p1"], other])
    # A directory of another diagnostic is refused before its candidate file is read.
    stage1a_dir = tmp_path / "stage1a"
    stage1a_dir.mkdir()
    (stage1a_dir / "manifest.json").write_text(json.dumps({"diagnostic_version": "v2-stage1a-diagnostic-v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a Stage 1b run"):
        analysis.load_stage1b_run(stage1a_dir)
    with pytest.raises(FileNotFoundError):
        analysis.load_stage1b_run(tmp_path / "missing")


# ------------------------------------------------------------------ outputs


def test_report_has_every_section(result):
    """The Markdown report has the nine sections and shows the gate verdict."""
    text = analysis.render_markdown(result)
    for number in range(1, 10):
        assert f"## {number}. " in text
    assert "| P1 | 12.00 / 16.00 / 20.00 | pass |" in text


def test_cli_writes_the_two_files(runs, tmp_path, capsys):
    """The command writes analysis.md and analysis.json (no NaN) into --output; --help exits cleanly."""
    output = tmp_path / "analysis"
    assert analysis.main([str(runs["both"]), "--output", str(output)]) == 0
    assert sorted(path.name for path in output.iterdir()) == ["analysis.json", "analysis.md"]
    text = (output / "analysis.json").read_text(encoding="utf-8")
    # json_ready turns NaN into null, so the file is strict JSON.
    assert "NaN" not in text
    content = json.loads(text)
    assert content["analysis_version"] == analysis.ANALYSIS_VERSION
    assert content["settings"]["operational_floor_db"] == 11.0
    assert "Wrote" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        analysis.main(["--help"])
    assert stop.value.code == 0
