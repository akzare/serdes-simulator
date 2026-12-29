"""Tests for the catalog-range probe (ctle_v2_range_probe.py).

The catalog tests check the extension against the v1 zero ladders by hand.
The end-to-end tests run the probe with a synthetic measure function (no
simulation) whose score surface is known, so every range gain can be worked
out by hand. One test runs the real evaluator on a few extended candidates.
"""

import csv
import dataclasses
import json

import numpy as np
import pytest

from serdes_sim import ctle_v2_analysis as analysis
from serdes_sim import ctle_v2_diagnostic as diagnostic
from serdes_sim import ctle_v2_range_probe as probe
from serdes_sim.ctle_benchmark_v2 import CandidateEvaluationV2, CtleBenchmarkV2Config, CtleScenarioV2
from serdes_sim.ctle_cascade import CtleStageSetting
from serdes_sim.ctle_cascade_v2 import candidate_response, ctle_v2_catalog

# ------------------------------------------------------------------ helpers


def _evaluation(candidate_id, snr):
    # A minimal synthetic measurement of one valid candidate.
    return CandidateEvaluationV2(
        candidate_id=candidate_id,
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


def _target(scenario):
    # 12 dB loss: the best candidate S1-L2-M2-H2 lies inside the v2 catalog.
    # Higher loss: the best candidate S3-L-2-M0-H0 needs two extra low-stage codes.
    return (1, 2, 2, 2) if scenario.loss_db == 12.0 else (3, -2, 0, 0)


def _score(candidate, target, shift=0.0):
    # 20 dB minus the squared code distance to the target, plus an optional shift.
    return 20.0 - sum((code - goal) ** 2 for code, goal in zip(candidate.indices, target)) + shift


def _probe_measure(profile, scenario, config, extra_codes):
    # Fake probe measure: the known surface over the whole probe catalog, in catalog order.
    target = _target(scenario)
    catalog = probe.range_probe_catalog(config.shelf_zero, extra_codes)
    return tuple(_evaluation(candidate.candidate_id, _score(candidate, target)) for candidate in catalog)


def _stage1a_measure(profile, scenario, config, shift=0.0):
    # The same surface over the 625-candidate v2 catalog, as a Stage 1a run measures it.
    target = _target(scenario)
    catalog = ctle_v2_catalog(config.shelf_zero)
    return tuple(_evaluation(candidate.candidate_id, _score(candidate, target, shift)) for candidate in catalog)


def _scenarios():
    # Two declared scenarios: 12 dB loss (low noise) and 28 dB loss (high noise, crosstalk).
    wanted = ("loss-12-skin-035-noise-low-xt-none", "loss-28-skin-065-noise-high-xt-icn3")
    return tuple(item for item in diagnostic.diagnostic_scenarios(CtleBenchmarkV2Config()) if item.scenario_id in wanted)


def _run_probe(path, **arguments):
    # A real probe output directory, written from the synthetic measurements.
    return probe.run_range_probe(
        path,
        config=CtleBenchmarkV2Config(trainer="ls"),
        scenarios=_scenarios(),
        measure=_probe_measure,
        progress=None,
        **arguments,
    )


def _write_stage1a(path, shift=0.0):
    # A Stage 1a run of P1 on the same scenarios and surface (625 candidates).
    return diagnostic.run_diagnostic(
        path,
        profiles=("P1",),
        config=CtleBenchmarkV2Config(trainer="ls"),
        scenarios=_scenarios(),
        measure=lambda profile, scenario, config: _stage1a_measure(profile, scenario, config, shift),
        progress=None,
    )


# ------------------------------------------------------------------ catalog


def test_extension_continues_each_zero_ladder_with_its_average_step():
    settings = probe.v2_settings()
    # Codes -2 and -1: code 0 minus two and one average steps (0.0075, 0.0175 and 0.035 cycles/UI).
    expected = {"low": (0.055, 0.0625), "mid": (0.105, 0.1225), "high": (0.210, 0.245)}
    for stage, zeros in expected.items():
        ladder = probe.extended_stage_settings(settings[stage], 2)
        assert [setting.index for setting in ladder] == [-2, -1, 0, 1, 2, 3, 4]
        assert [setting.fz for setting in ladder[:2]] == pytest.approx(zeros)
        # Every setting keeps the stage's two poles.
        assert {(setting.fp1, setting.fp2) for setting in ladder} == {(settings[stage][0].fp1, settings[stage][0].fp2)}
        # Codes 0..4 are the v1 settings themselves; only the new codes are extended settings.
        assert ladder[2:] == settings[stage]
        assert all(type(setting) is CtleStageSetting for setting in ladder[2:])
        assert all(isinstance(setting, probe.ExtendedStageSetting) for setting in ladder[:2])


def test_extended_settings_accept_only_negative_codes_and_a_valid_zero():
    # Codes 0 and above belong to the v1 settings.
    with pytest.raises(ValueError):
        probe.ExtendedStageSetting(0, 0.05, 0.15, 0.60)
    # The zero must stay above 0 Hz and below the first pole.
    with pytest.raises(ValueError):
        probe.ExtendedStageSetting(-1, 0.0, 0.15, 0.60)
    with pytest.raises(ValueError):
        probe.ExtendedStageSetting(-1, 0.20, 0.15, 0.60)
    # The v1 setting still rejects negative codes: the frozen v1 catalog is unchanged.
    with pytest.raises(ValueError):
        CtleStageSetting(-1, 0.05, 0.15, 0.60)
    low = probe.v2_settings()["low"]
    # At least one extra code ...
    with pytest.raises(ValueError):
        probe.extended_stage_settings(low, 0)
    # ... but not so many that the zero reaches 0 Hz: 0.070 - 10 x 0.0075 < 0.
    with pytest.raises(ValueError):
        probe.extended_stage_settings(low, 10)
    # The ladder must start at code 0.
    with pytest.raises(ValueError):
        probe.extended_stage_settings(low[1:], 2)


def test_probe_catalog_holds_the_v2_catalog_in_its_own_order():
    catalog = probe.range_probe_catalog()
    ids = [candidate.candidate_id for candidate in catalog]
    # 5 shelf codes x 7 codes per stage, cubed, with unique IDs.
    assert len(catalog) == 5 * 7**3 == 1715
    assert len(set(ids)) == len(ids)
    assert "ctle-S1-L-2-M0-H4" in ids
    # The candidates without a code below 0 are exactly the v2 catalog, in its order.
    assert tuple(candidate for candidate in catalog if probe.is_v2_candidate(candidate)) == ctle_v2_catalog()
    # One extra code: 5 x 6 x 6 x 6.
    assert len(probe.range_probe_catalog(extra_codes=1)) == 1080


@pytest.mark.parametrize("pattern", ["ctle-S0-L{}-M0-H0", "ctle-S0-L0-M{}-H0", "ctle-S0-L0-M0-H{}"])
def test_codes_below_zero_give_more_peaking(pattern):
    catalog = {candidate.candidate_id: candidate for candidate in probe.range_probe_catalog()}
    frequencies = np.array([0.0, 0.05, 0.1, 0.25, 0.5])
    # Gain of the shelf-off cascade without the AFE, for codes 0, -1 and -2 of one stage.
    gains = [
        np.abs(candidate_response(catalog[pattern.format(code)], frequencies, afe_bandwidth=None))
        for code in (0, -1, -2)
    ]
    # Every code has unity gain at DC ...
    assert [gain[0] for gain in gains] == pytest.approx([1.0, 1.0, 1.0])
    # ... and each lower code has more gain at every other frequency.
    assert np.all(gains[1][1:] > gains[0][1:])
    assert np.all(gains[2][1:] > gains[1][1:])


def test_measure_scenario_runs_the_real_evaluator_on_extended_candidates(monkeypatch):
    # Three candidates with codes below 0 keep the real evaluator quick.
    wanted = {"ctle-S0-L-2-M-2-H-2", "ctle-S2-L-1-M0-H2", "ctle-S4-L-2-M4-H-1"}
    small = tuple(candidate for candidate in probe.range_probe_catalog() if candidate.candidate_id in wanted)
    monkeypatch.setattr(probe, "range_probe_catalog", lambda shelf_zero, extra_codes: small)
    # Small grids and short streams, as in the diagnostic's own evaluator test.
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
    results = probe.measure_scenario("P1", CtleScenarioV2(12.0, 0.5, 0.05, 0.005, seed=1), config, 2)
    assert [result.candidate_id for result in results] == [candidate.candidate_id for candidate in small]
    assert all(result.valid for result in results)


# --------------------------------------------------------------- end to end


def test_range_probe_end_to_end_on_a_known_surface(tmp_path):
    output = tmp_path / "probe"
    summary = _run_probe(output)
    # The four output files.
    assert sorted(path.name for path in output.iterdir()) == [
        "candidate_scores.csv",
        "manifest.json",
        "probe_summary.json",
        "report.md",
    ]
    # probe_summary.json holds exactly the returned summary.
    assert json.loads((output / probe.SUMMARY_NAME).read_text(encoding="utf-8")) == summary
    assert (summary["extra_codes"], summary["candidates"], summary["v2_candidates"]) == (2, 1715, 625)

    p1 = summary["profiles"]["P1"]
    # 28 dB, target S3-L-2-M0-H0 at 20 dB: the best v2 candidate S3-L0-M0-H0 is 4 dB lower and
    # S3-L-1-M0-H0 1 dB lower. 12 dB: the target is inside the v2 catalog. Means over both:
    assert p1["range_gain_db"]["1"]["mean"] == pytest.approx(1.5)
    assert p1["range_gain_db"]["2"]["mean"] == pytest.approx(2.0)
    assert p1["range_gain_db"]["2"]["max"] == pytest.approx(4.0)
    # Only the low stage needs the range here.
    assert p1["range_gain_one_stage_db"]["low"]["mean"] == pytest.approx(2.0)
    assert p1["range_gain_one_stage_db"]["mid"]["max"] == pytest.approx(0.0)
    assert p1["range_gain_one_stage_db"]["high"]["max"] == pytest.approx(0.0)
    # Headroom over S0-L2-M2-H2 (squared distance 33 at 28 dB, 1 at 12 dB): (29 + 1) / 2 and (33 + 1) / 2.
    assert p1["headroom_v2_db"]["mean"] == pytest.approx(15.0)
    assert p1["headroom_extended_db"]["mean"] == pytest.approx(17.0)
    # The 28 dB best uses low code -2, the new edge, 1 dB above code -1.
    assert p1["best_uses_extension"] == 1
    assert p1["oracle_codes"]["low"] == {"-2": 1, "-1": 0, "0": 0, "1": 0, "2": 1, "3": 0, "4": 0}
    assert p1["edges"]["low"]["first"] == {"code": -2, "count": 1, "mean_step_db": 1.0}
    assert p1["edges"]["mid"]["first"]["count"] == 0
    assert p1["by_loss"]["28"]["range_gain_db"] == {"1": 3.0, "2": 4.0}
    record = next(item for item in p1["scenarios"] if item["loss"] == "28")
    assert (record["best_v2_id"], record["best_id"]) == ("ctle-S3-L0-M0-H0", "ctle-S3-L-2-M0-H0")
    # Both links already reach the 11 dB floor with the v2 catalog.
    assert p1["operational"]["scenarios"] == 2
    assert p1["operational"]["reach_floor_only_with_extension"] == 0
    # 2 dB of mean gain is above the 0.2 dB threshold: widen.
    assert summary["decision"]["mean_range_gain_db"] == pytest.approx({"P1": 2.0, "P4": 2.0})
    assert summary["decision"]["widen"] is True
    assert summary["consistency"] is None
    report = (output / probe.REPORT_NAME).read_text(encoding="utf-8")
    assert "**Decision: widen the stages in Stage 1b.**" in report
    assert "0.0550 / 0.0625 / 0.0700" in report

    # candidate_scores.csv: one row per profile, scenario and candidate; 125 of them form the v1 catalog.
    with (output / "candidate_scores.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 2 * 1715
    assert sum(row["in_v1_catalog"] == "True" for row in rows) == 2 * 2 * 125
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["diagnostic_version"] == probe.PROBE_VERSION
    catalog = manifest["catalog"]
    assert (catalog["candidates"], catalog["v1_candidates"], catalog["v2_candidates"]) == (1715, 125, 625)
    assert manifest["probe"]["extra_codes"] == 2

    # The Stage 1a analysis tool reads a probe run too; its edges start at code -2.
    result = analysis.analyze(analysis.load_run(output))
    assert result["profiles"]["P1"]["edges"]["low"]["first"]["code"] == -2
    assert "Low (-2..4)" in analysis.render_markdown(result)

    # A second run into the same directory is refused before any measurement.
    with pytest.raises(FileExistsError):
        _run_probe(output)


def test_range_probe_keeps_the_catalog_when_the_v2_catalog_holds_every_best(tmp_path):
    def inside(profile, scenario, config, extra_codes):
        # The best candidate S1-L2-M2-H2 lies inside the v2 catalog in every scenario.
        catalog = probe.range_probe_catalog(config.shelf_zero, extra_codes)
        return tuple(_evaluation(c.candidate_id, _score(c, (1, 2, 2, 2))) for c in catalog)

    summary = probe.run_range_probe(
        tmp_path / "probe",
        profiles=("P1",),
        config=CtleBenchmarkV2Config(trainer="ls"),
        scenarios=_scenarios(),
        measure=inside,
        progress=None,
    )
    # No gain anywhere, so the catalog stays.
    assert summary["profiles"]["P1"]["range_gain_db"]["2"]["max"] == 0.0
    assert summary["profiles"]["P1"]["best_uses_extension"] == 0
    assert summary["decision"]["widen"] is False
    report = (tmp_path / "probe" / probe.REPORT_NAME).read_text(encoding="utf-8")
    assert "**Decision: keep the catalog and record the limit.**" in report


def test_range_summary_counts_links_that_reach_the_floor_only_with_the_extension(tmp_path):
    _run_probe(tmp_path / "probe", profiles=("P1",))
    summary = probe.range_summary(analysis.load_run(tmp_path / "probe"), floor_db=18.0)
    operational = summary["profiles"]["P1"]["operational"]
    # 12 dB: 20 dB with the v2 catalog, kept. 28 dB: 16 dB with the v2 catalog,
    # below 18 dB; the extended best (20 dB) reaches it.
    assert operational["scenarios"] == 1
    assert operational["range_gain_db"]["mean"] == 0.0
    assert operational["reach_floor_only_with_extension"] == 1


def test_consistency_check_against_a_stage_1a_run(tmp_path):
    _write_stage1a(tmp_path / "stage1a")
    summary = _run_probe(tmp_path / "probe", check_against=tmp_path / "stage1a")
    check = summary["consistency"]
    # Only P1 is in both runs; all 625 v2 candidates are shared and reproduce exactly.
    assert check["status"] == "pass"
    assert (check["profiles"], check["scenarios"], check["candidates"]) == (["P1"], 2, 625)
    assert check["max_abs_delta_db"] == 0.0
    assert "**pass**" in (tmp_path / "probe" / probe.REPORT_NAME).read_text(encoding="utf-8")

    run = analysis.load_run(tmp_path / "probe")
    # Scores 0.03 dB lower in the Stage 1a run: every shared score differs.
    _write_stage1a(tmp_path / "shifted", shift=-0.03)
    failed = probe.consistency_check(run, analysis.load_run(tmp_path / "shifted"))
    assert failed["status"] == "fail"
    assert failed["max_abs_delta_db"] == pytest.approx(0.03)
    assert failed["differing_scores"] == 2 * 625
    # Different evaluator settings give different scores by design: the check is skipped.
    main = analysis.load_run(tmp_path / "stage1a")
    other_config = {**main.manifest["evaluator_config"], "measurement_symbols": 4000}
    changed = dataclasses.replace(main, manifest={**main.manifest, "evaluator_config": other_config})
    skipped = probe.consistency_check(run, changed)
    assert skipped["status"] == "skipped"
    assert "evaluator settings" in skipped["reason"]
    # A Stage 1a run has no code below 0, so it is not a range-probe run.
    with pytest.raises(ValueError, match="not a range-probe run"):
        probe.range_summary(main)


@pytest.mark.parametrize(
    "arguments, error",
    [
        (dict(profiles=("P9",)), ValueError),  # unknown profile
        (dict(profiles=("P1", "P1")), ValueError),  # repeated profile
        (dict(workers=0), ValueError),  # no workers
        (dict(extra_codes=0), ValueError),  # no extension
        (dict(check_against="missing-run"), FileNotFoundError),  # no run to check against
    ],
)
def test_run_range_probe_rejects_invalid_arguments(tmp_path, arguments, error):
    # A missing run to check against, inside the test's own folder.
    if "check_against" in arguments:
        arguments = {**arguments, "check_against": tmp_path / arguments["check_against"]}
    with pytest.raises(error):
        _run_probe(tmp_path / "out", **arguments)
    # Nothing was written.
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------- CLI


def test_main_runs_a_quick_probe_with_a_replaced_measure(tmp_path, monkeypatch, capsys):
    # main looks the measure function up when it runs, so the fake one replaces the evaluator.
    monkeypatch.setattr(probe, "measure_scenario", _probe_measure)
    output = tmp_path / "quick"
    assert probe.main(["--quick", "--profiles", "P1", "--workers", "1", "--output", str(output)]) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    # Quick mode: the two quick scenarios and short streams, flagged in the manifest.
    assert manifest["quick"] is True
    assert [item["scenario_id"] for item in manifest["scenarios"]] == list(diagnostic.QUICK_SCENARIO_IDS)
    assert manifest["evaluator_config"]["measurement_symbols"] == diagnostic.QUICK_SYMBOLS
    printed = capsys.readouterr().out
    assert "1 profiles x 2 scenarios x 1715 candidates" in printed
    assert "Decision: widen the stages" in printed
    assert "**Quick run:**" in (output / probe.REPORT_NAME).read_text(encoding="utf-8")


def test_main_help_exits_cleanly():
    with pytest.raises(SystemExit) as exit_info:
        probe.main(["--help"])
    assert exit_info.value.code == 0
