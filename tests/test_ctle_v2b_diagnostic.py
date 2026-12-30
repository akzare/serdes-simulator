"""Tests for the Stage 1b diagnostic (ctle_v2b_diagnostic.py).

The scenario families are checked against their definitions, and the metrics
on synthetic measurements with a known score surface, so every expected
number can be worked out by hand. The model terms themselves are tested in
test_ctle_stage1b_model.py.
"""

import csv
import json
from dataclasses import fields, replace

import numpy as np
import pytest

from serdes_sim import ctle_v2_diagnostic as stage1a
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import (
    CandidateEvaluationV2,
    CtleBenchmarkV2Config,
    TransmitterImpairment,
    input_noise_sigma,
)
from serdes_sim.ctle_cascade_v2 import ctle_v2_catalog
from serdes_sim.eye import HistogramLtp

# The diagnostic's default evaluator settings.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# One PAM4 level unit in millivolts (800 mV between the outer levels -3 and +3).
LEVEL_UNIT_MV = 800.0 / 6.0


def _evaluation(candidate_id, snr, ltp=None):
    # A minimal synthetic measurement of one candidate.
    return CandidateEvaluationV2(
        candidate_id=candidate_id,
        per_eye_snr_db=(snr, snr, snr),
        minimum_eye_snr_db=snr,
        training_mse=0.0,
        sampling_offset_ui=0.1,
        timing_locked=True,
        decision_errors=0,
        measured_symbols=1000,
        ltp=ltp,
    )


def _families(scenarios):
    # Family of every declared scenario, by the evaluator's scenario (frozen, so hashable).
    return {item.scenario: item.family for item in scenarios}


ALL_SCENARIOS = diag.diagnostic_scenarios(CONFIG)
FAMILY_OF = _families(ALL_SCENARIOS)


def _score(scenario, codes):
    """Known score surface: 20 dB minus loss / 4 minus the squared code distance to a target.

    * base: the target is the v1 reference (0, 2, 2, 2), so it is always best;
    * extended: the target is (2, -2, 2, 2), at the new edge of the low stage;
    * stress: the base surface, 0.5 dB lower everywhere.
    """
    family = FAMILY_OF[scenario]
    target = (2, -2, 2, 2) if family == "extended" else (0, 2, 2, 2)
    penalty = 0.5 if family == "stress" else 0.0
    distance = sum((code - goal) ** 2 for code, goal in zip(codes, target))
    return 20.0 - scenario.loss_db / 4 - distance - penalty


def _measure(profile, scenario, config):
    # Fake measure function: the whole 1715 catalog, in catalog order.
    return tuple(_evaluation(c.candidate_id, _score(scenario, c.indices)) for c in diag.stage1b_catalog(config.shelf_zero))


def _stage1a_measure(profile, scenario, config):
    # The same surface for a fake Stage 1a run: the 625 catalog, in its order.
    return tuple(_evaluation(c.candidate_id, _score(scenario, c.indices)) for c in ctle_v2_catalog(config.shelf_zero))


def _subset():
    # Both stress centers, their extended versions and two stress variants of each: 8 scenarios.
    wanted = set(diag.STRESS_CENTER_IDS)
    wanted |= {f"ext-{center}" for center in diag.STRESS_CENTER_IDS}
    wanted |= {f"stress-{name}-{center}" for name in ("rlm", "pvt-slow") for center in diag.STRESS_CENTER_IDS}
    return tuple(item for item in ALL_SCENARIOS if item.scenario_id in wanted)


# ----------------------------------------------------------------- scenarios


def test_declared_scenarios_form_three_families_of_24_with_unique_ids():
    """The 72 scenarios are three families of 24, with the declared unique IDs."""
    ids = [item.scenario_id for item in ALL_SCENARIOS]
    assert len(ids) == len(set(ids)) == 72
    assert [sum(item.family == family for item in ALL_SCENARIOS) for family in diag.FAMILIES] == [24, 24, 24]
    stage1a_ids = [item.scenario_id for item in stage1a.diagnostic_scenarios(CONFIG)]
    # Base: the Stage 1a IDs; extended: the same with "ext-"; stress: 12 variants x 2 centers.
    assert ids[:24] == stage1a_ids
    assert ids[24:48] == [f"ext-{sid}" for sid in stage1a_ids]
    assert ids[48:] == [
        f"stress-{variant.name}-{center}" for center in diag.STRESS_CENTER_IDS for variant in diag.STRESS_VARIANTS
    ]


def test_base_family_is_the_stage1a_grid_unchanged():
    """The base family is the Stage 1a grid itself, so it can be checked against a Stage 1a run."""
    for item, original in zip(ALL_SCENARIOS[:24], stage1a.diagnostic_scenarios(CONFIG)):
        # Equal dataclasses: every field, the seed included.
        assert item.scenario == original.scenario
        assert item.base_id == item.scenario_id
        assert item.hf_noise_mv == 0.0


def test_extended_family_adds_the_planning_terms_and_nothing_else():
    """Each extended scenario is its base scenario plus exactly the planning-value terms."""
    base = {item.scenario_id: item.scenario for item in ALL_SCENARIOS[:24]}
    # sigma_HF is declared like the input noise: 1.4 mV rms after the AFE alone.
    sigma_hf = input_noise_sigma(1.4 / LEVEL_UNIT_MV, CONFIG.samples_per_ui, CONFIG.afe_bandwidth)
    for item in ALL_SCENARIOS[24:48]:
        original = base[item.base_id]
        # The aggressors (if any) drift 100 ppm; without crosstalk there is nothing to drift.
        crosstalk = None if original.crosstalk is None else replace(original.crosstalk, frequency_offset_ppm=100.0)
        expected = replace(
            original,
            crosstalk=crosstalk,
            transmitter=TransmitterImpairment(rlm=0.96, snr_db=31.0),
            sigma_hf=sigma_hf,
            jitter_rms_ui=0.01,
        )
        assert item.scenario == expected
        assert item.hf_noise_mv == 1.4


def test_each_stress_variant_changes_one_term_of_its_center():
    """Each stress variant differs from its center in one field only, so its effect is that term alone."""
    base = {item.scenario_id: item.scenario for item in ALL_SCENARIOS[:24]}
    # Which scenario field each kind of variant changes.
    changed_field = {
        "refl-echo": "reflections",
        "refl-notch": "reflections",
        "tx-ffe-mild": "transmitter",
        "tx-ffe-strong": "transmitter",
        "rlm": "transmitter",
        "tx-noise": "transmitter",
        "hf-noise": "sigma_hf",
        "xt-drift": "crosstalk",
        "rj": "jitter_rms_ui",
        "pvt-slow": "corner",
        "pvt-fast": "corner",
        "pvt-peaking": "corner",
    }
    for item in ALL_SCENARIOS[48:]:
        center = base[item.base_id]
        differing = [f.name for f in fields(center) if getattr(item.scenario, f.name) != getattr(center, f.name)]
        assert differing == [changed_field[item.variant]]
    # The drift variant changes only the aggressors' clock offset.
    drift = next(item for item in ALL_SCENARIOS if item.variant == "xt-drift")
    assert drift.scenario.crosstalk == replace(base[drift.base_id].crosstalk, frequency_offset_ppm=100.0)


def test_invalid_variants_and_scenarios_are_rejected():
    """Bad variants and inconsistent scenario declarations are rejected."""
    with pytest.raises(ValueError):
        diag.StressVariant("two words", "bad name")
    with pytest.raises(ValueError):
        diag.StressVariant("noise", "negative noise", hf_noise_mv=-1.0)
    # The drift variant needs aggressors to act on.
    no_crosstalk = ALL_SCENARIOS[0].scenario
    drift = next(v for v in diag.STRESS_VARIANTS if v.name == "xt-drift")
    with pytest.raises(ValueError):
        diag.stress_scenario(no_crosstalk, drift, CONFIG)
    item = ALL_SCENARIOS[0]
    # Unknown family; a stress scenario without its variant; a base scenario with a foreign base.
    for change in (dict(family="other"), dict(family="stress"), dict(base_id="loss-28-x")):
        with pytest.raises(ValueError):
            replace(item, **change)


# ------------------------------------------------------------------- catalog


def test_catalog_subsets_are_nested_and_keep_the_catalog_order():
    """The 125, 625 and 1715 catalogs are nested, in catalog order, with the expected centers."""
    catalog = diag.stage1b_catalog(CONFIG.shelf_zero)
    subsets = diag.catalog_subsets(catalog)
    assert {name: len(subset) for name, subset in subsets.items()} == {"125": 125, "625": 625, "1715": 1715}
    # The 625 part is the Stage 1a catalog in its own order; the 125 part is its shelf-off part.
    assert list(subsets["625"]) == list(ctle_v2_catalog())
    assert list(subsets["125"]) == [c for c in ctle_v2_catalog() if c.indices[0] == 0]
    assert diag.center_ids() == {"125": "ctle-S0-L2-M2-H2", "625": "ctle-S2-L2-M2-H2", "1715": "ctle-S2-L1-M1-H1"}


def test_compact_drops_the_ltp_but_keeps_its_two_values():
    """compact() drops the LTP histograms (memory) but keeps the two LTP values the CSV needs."""
    ltp = HistogramLtp((20.0, 21.0, 22.0), 20.0, (5, 5, 5, 5), (0, 0, 0), (False, False, False), True)
    measured = diag.compact([_evaluation("ctle-S0-L0-M0-H0", 15.0, ltp), _evaluation("ctle-S0-L0-M0-H1", 14.0)])
    # The histograms are gone; everything else is unchanged.
    assert all(result.ltp is None for result in measured.results)
    assert measured.results[0] == replace(_evaluation("ctle-S0-L0-M0-H0", 15.0), ltp=None)
    assert measured.ltp_valid == (True, None)
    assert measured.ltp_minimum_eye_db[0] == 20.0 and np.isnan(measured.ltp_minimum_eye_db[1])
    # The three parts must have one entry per candidate.
    with pytest.raises(ValueError):
        diag.MeasuredScenario(measured.results, (True,), measured.ltp_minimum_eye_db)


# ------------------------------------------------------- rows and the summary


def _rows(scenarios, profiles=("P1",)):
    # Scenario rows of a synthetic run.
    catalog = diag.stage1b_catalog(CONFIG.shelf_zero)
    measured = {(p, item.scenario_id): diag.compact(_measure(p, item.scenario, CONFIG)) for p in profiles for item in scenarios}
    return diag.build_scenario_rows(measured, profiles, scenarios, catalog)


def test_rows_on_a_known_score_surface():
    """Headroom, benefits, oracle codes and best constants match values worked out by hand."""
    scenarios = _subset()
    rows = _rows(scenarios)
    # One row per scenario and catalog.
    assert len(rows) == 8 * 3
    row = {(r["scenario_id"], r["catalog"]): r for r in rows}
    center = diag.STRESS_CENTER_IDS[0]
    extended = f"ext-{center}"
    # Base: the v1 reference is the optimum of every catalog.
    for name in diag.CATALOG_NAMES:
        assert row[(center, name)]["headroom_vs_reference_db"] == 0.0
    assert row[(center, "1715")]["range_benefit_db"] == 0.0
    # Extended, target (2, -2, 2, 2): best of 125 is (0, 0, 2, 2), 8 dB below the optimum;
    # best of 625 is (2, 0, 2, 2), 4 dB below; the reference (0, 2, 2, 2) is 20 dB below.
    assert row[(extended, "125")]["headroom_vs_reference_db"] == pytest.approx(12.0)
    assert row[(extended, "625")]["headroom_vs_reference_db"] == pytest.approx(16.0)
    assert row[(extended, "1715")]["headroom_vs_reference_db"] == pytest.approx(20.0)
    assert row[(extended, "625")]["shelf_benefit_db"] == pytest.approx(4.0)
    assert row[(extended, "1715")]["range_benefit_db"] == pytest.approx(4.0)
    assert row[(extended, "1715")]["oracle_id"] == "ctle-S2-L-2-M2-H2"
    assert row[(extended, "1715")]["oracle_low_code"] == -2
    # Each benefit is only defined on its own catalog's row.
    assert np.isnan(row[(extended, "125")]["shelf_benefit_db"]) and np.isnan(row[(extended, "625")]["range_benefit_db"])
    # The best constant of the extended family is its common optimum; of the base family, the reference.
    assert row[(extended, "1715")]["best_constant_id"] == "ctle-S2-L-2-M2-H2"
    assert row[(center, "1715")]["best_constant_id"] == "ctle-S0-L2-M2-H2"


def test_summary_gate_paired_deltas_and_stress_effects():
    """The gate, the paired changes and the stress effects match the known surface."""
    summary = diag.summarize(_rows(_subset()), ("P1",))
    gate = summary["gate"]["per_profile"]["P1"]
    # The gate uses the extended family: mean headroom 12 / 16 / 20 dB.
    assert (gate["mean_headroom_125_db"], gate["mean_headroom_625_db"], gate["mean_headroom_1715_db"]) == pytest.approx(
        (12.0, 16.0, 20.0)
    )
    assert gate["pass"] and summary["gate"]["stage_1b_pass"]
    families = summary["profiles"]["P1"]["families"]
    # Every extended optimum uses code -2 of the low stage.
    assert families["extended"]["oracle_codes_1715"]["low"]["-2"] == 2
    # Extended minus base: the same best SNR, a reference 20 dB lower, so 20 dB more headroom.
    deltas = families["extended"]["minus_base"]
    assert deltas["best_snr_db"]["mean"] == pytest.approx(0.0)
    assert deltas["reference_snr_db"]["mean"] == pytest.approx(-20.0)
    assert deltas["headroom_db"]["mean"] == pytest.approx(20.0)
    # Stress: 0.5 dB lower everywhere, so the best candidate does not move.
    effects = summary["profiles"]["P1"]["stress_effects"]
    assert set(effects) == {"rlm", "pvt-slow"}
    for loss in ("12", "28"):
        effect = effects["rlm"][loss]
        assert effect["delta_best_db"] == pytest.approx(-0.5)
        assert effect["delta_reference_db"] == pytest.approx(-0.5)
        assert effect["delta_headroom_db"] == pytest.approx(0.0)
        assert effect["best_changed"] is False


def test_gate_has_no_value_without_the_extended_family():
    # Only the base family: the gate family is missing, so the gate cannot pass.
    base_only = tuple(item for item in _subset() if item.family == "base")
    summary = diag.summarize(_rows(base_only), ("P2",))
    assert summary["gate"]["per_profile"]["P2"]["mean_headroom_1715_db"] is None
    assert not summary["gate"]["stage_1b_pass"]


def test_stress_effects_without_their_center_have_no_deltas():
    # A stress scenario whose center was not run (as in a partial run).
    alone = tuple(item for item in _subset() if item.family == "stress")[:1]
    effects = diag.summarize(_rows(alone), ("P1",))["profiles"]["P1"]["stress_effects"]
    (effect,) = (value for by_loss in effects.values() for value in by_loss.values())
    assert np.isnan(effect["delta_best_db"]) and effect["best_changed"] is None


def test_json_ready_replaces_nan_and_numpy_types():
    """json_ready makes the summary writable as strict JSON (no NaN, no numpy types)."""
    value = diag.json_ready({"a": np.float64(np.nan), "b": (np.int64(3), np.bool_(True)), "c": [np.inf, 1.5]})
    assert value == {"a": None, "b": [3, True], "c": [None, 1.5]}
    assert type(value["b"][0]) is int and type(value["b"][1]) is bool


# ----------------------------------------------------------------- end to end


def test_run_diagnostic_writes_all_outputs_and_refuses_to_overwrite(tmp_path):
    """A run writes the five files with the expected rows and fields, and never overwrites a run."""
    scenarios = _subset()
    output = tmp_path / "diagnostic"
    lines = []
    summary = diag.run_diagnostic(
        output, profiles=("P1", "P4"), config=CONFIG, scenarios=scenarios, measure=_measure, progress=lines.append
    )
    assert sorted(path.name for path in output.iterdir()) == [
        "candidate_scores.csv",
        "manifest.json",
        "report.md",
        "scenario_summary.csv",
        "summary.json",
    ]
    # One progress line per profile and scenario.
    assert len(lines) == 2 * 8
    with (output / "candidate_scores.csv").open(encoding="utf-8", newline="") as stream:
        candidate_rows = list(csv.DictReader(stream))
    assert len(candidate_rows) == 2 * 8 * 1715
    # The catalog flags: 125 shelf-off candidates with codes >= 0, 625 with codes >= 0.
    first = [row for row in candidate_rows if row["profile"] == "P1" and row["scenario_id"] == scenarios[0].scenario_id]
    assert sum(row["in_v1_catalog"] == "True" for row in first) == 125
    assert sum(row["in_625_catalog"] == "True" for row in first) == 625
    with (output / "scenario_summary.csv").open(encoding="utf-8", newline="") as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == 2 * 8 * 3
    # summary.json holds the returned summary (NaN written as null).
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == diag.json_ready(summary)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["benchmark_id"] == "ml-equalizer-3stage-sim-v2b"
    assert manifest["diagnostic_version"] == diag.DIAGNOSTIC_VERSION
    assert manifest["catalog"]["candidates"] == 1715 and manifest["catalog"]["v2_candidates"] == 625
    assert [s["index"] for s in manifest["catalog"]["stage_ladders"]["low"]] == list(range(-2, 5))
    assert [item["scenario_id"] for item in manifest["scenarios"]] == [item.scenario_id for item in scenarios]
    assert len(manifest["families"]["stress"]["variants"]) == 12
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "Stage 1b gate: pass" in report and "### P4" in report
    # A second run into the same directory is refused before any measurement.
    with pytest.raises(FileExistsError):
        diag.run_diagnostic(output, scenarios=scenarios, measure=_measure, progress=None)


@pytest.mark.parametrize(
    "arguments",
    [
        dict(profiles=("P9",)),  # unknown profile
        dict(profiles=("P1", "P1")),  # repeated profile
        dict(workers=0),  # no workers
        dict(workers=True),  # a boolean is not a worker count
    ],
)
def test_run_diagnostic_rejects_invalid_arguments(tmp_path, arguments):
    """Unknown or repeated profiles and bad worker counts are rejected before any work."""
    with pytest.raises(ValueError):
        diag.run_diagnostic(tmp_path / "out", scenarios=_subset(), measure=_measure, progress=None, **arguments)


def test_run_diagnostic_needs_a_stage1a_run_to_check_against(tmp_path):
    """--check-against without a Stage 1a run fails before any work."""
    with pytest.raises(FileNotFoundError):
        diag.run_diagnostic(tmp_path / "out", scenarios=_subset(), measure=_measure, progress=None, check_against=tmp_path)


def _stage1a_run(path, measure=_stage1a_measure, config=CONFIG):
    # A fake Stage 1a run of the two stress centers.
    scenarios = tuple(item for item in stage1a.diagnostic_scenarios(config) if item.scenario_id in diag.STRESS_CENTER_IDS)
    stage1a.run_diagnostic(path, profiles=("P1", "P4"), config=config, scenarios=scenarios, measure=measure, progress=None)


def test_check_against_stage1a_passes_when_the_base_family_reproduces_it(tmp_path):
    """Equal scores on every shared cell give a passing check."""
    _stage1a_run(tmp_path / "stage1a")
    summary = diag.run_diagnostic(
        tmp_path / "stage1b", profiles=("P1",), scenarios=_subset(), measure=_measure, progress=None,
        check_against=tmp_path / "stage1a",
    )
    check = summary["stage1a_check"]
    # Shared: profile P1, the two base scenarios and the 625 Stage 1a candidates.
    assert check["status"] == "pass"
    assert (check["profiles"], check["scenarios"], check["candidates"]) == (["P1"], 2, 625)
    assert check["max_abs_delta_db"] == 0.0
    assert "Stage 1a run" in (tmp_path / "stage1b" / "report.md").read_text(encoding="utf-8")


def test_check_against_stage1a_reports_a_changed_score(tmp_path):
    """A changed Stage 1a score is found and counted."""
    def shifted(profile, scenario, config):
        # The Stage 1a surface with one candidate 0.1 dB higher.
        results = list(_stage1a_measure(profile, scenario, config))
        results[7] = replace(results[7], minimum_eye_snr_db=results[7].minimum_eye_snr_db + 0.1)
        return tuple(results)

    _stage1a_run(tmp_path / "stage1a", measure=shifted)
    summary = diag.run_diagnostic(
        tmp_path / "stage1b", profiles=("P1", "P4"), scenarios=_subset(), measure=_measure, progress=None,
        check_against=tmp_path / "stage1a",
    )
    check = summary["stage1a_check"]
    # One changed candidate in each of 2 scenarios and 2 profiles.
    assert check["status"] == "fail"
    assert check["differing_scores"] == 4
    assert check["max_abs_delta_db"] == pytest.approx(0.1)


def test_check_against_stage1a_is_skipped_for_different_settings(tmp_path):
    # A Stage 1a run with other symbol counts cannot be compared score by score.
    _stage1a_run(tmp_path / "stage1a", config=replace(CONFIG, adaptation_symbols=4000))
    summary = diag.run_diagnostic(
        tmp_path / "stage1b", profiles=("P1",), scenarios=_subset(), measure=_measure, progress=None,
        check_against=tmp_path / "stage1a",
    )
    assert summary["stage1a_check"]["status"] == "skipped"
    assert "evaluator settings" in summary["stage1a_check"]["reason"]


def test_measure_scenario_returns_the_whole_catalog_in_order(monkeypatch):
    # Shrink the catalog to three candidates (one with extended codes) so the real evaluator runs quickly.
    catalog = diag.stage1b_catalog(CONFIG.shelf_zero)
    small = (catalog[0], catalog[400], catalog[-1])
    monkeypatch.setattr(diag, "stage1b_catalog", lambda shelf_zero: small)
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
    # An extended scenario with crosstalk: TX noise, RLM, sigma_HF, jitter and clock drift are on.
    wanted = "ext-loss-12-skin-065-noise-low-xt-icn3"
    scenario = next(item.scenario for item in diag.diagnostic_scenarios(config) if item.scenario_id == wanted)
    results = diag.measure_scenario("P4", scenario, config)
    assert [r.candidate_id for r in results] == [c.candidate_id for c in small]
    assert all(r.valid for r in results)


def test_parse_names_cli_help_and_a_quick_run(monkeypatch, tmp_path):
    """Name parsing, --help and a quick command-line run (with the fake measure) work."""
    assert diag.parse_names("P1, P4", ("P1", "P4"), "profiles") == ("P1", "P4")
    for bad in ("P5", "P1,P1", ""):
        with pytest.raises(Exception):
            diag.parse_names(bad, ("P1", "P4"), "profiles")
    # --help prints the options and exits with code 0.
    with pytest.raises(SystemExit) as exit_info:
        diag.main(["--help"])
    assert exit_info.value.code == 0
    # A quick run of two families, with the fake measure in place of the evaluator.
    original = diag.run_diagnostic
    monkeypatch.setattr(diag, "run_diagnostic", lambda *args, **kwargs: original(*args, measure=_measure, **kwargs))
    output = tmp_path / "quick"
    assert diag.main(["--quick", "--profiles", "p1", "--families", "base,extended", "--workers", "1", "--output", str(output)]) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["quick"] is True
    assert manifest["evaluator_config"]["adaptation_symbols"] == diag.QUICK_SYMBOLS
    # The quick scenarios of the two families: the 12 dB center and its extended version.
    assert [item["scenario_id"] for item in manifest["scenarios"]] == list(diag.QUICK_SCENARIO_IDS[:2])
    # An unknown family is a usage error.
    with pytest.raises(SystemExit):
        diag.main(["--families", "base,other"])
