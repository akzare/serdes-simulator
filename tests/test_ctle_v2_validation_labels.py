"""Tests for the Stage 2 validation labels (ctle_v2_validation_labels.py).

The two scenario families are checked against their definitions: the Latin
hypercube's strata and ranges, the conversion of every factor, and the Stage
1b stress scenarios the stress-drift family is built from. The run itself is
checked with a fake measure function on a known score surface, so every
number in summary.json can be worked out by hand.
"""

import csv
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from serdes_sim import ctle_v2_analysis as analysis
from serdes_sim import ctle_v2_diagnostic as stage1a
from serdes_sim import ctle_v2_validation_labels as labels
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import CandidateEvaluationV2, CtleBenchmarkV2Config, input_noise_sigma

# The evaluator settings the label runs use.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# The default families: 32 continuous and 24 stress-drift scenarios.
SCENARIOS = labels.label_scenarios(CONFIG)
# One continuous scenario's factor values, all inside their ranges.
VALUES = {
    "loss_db": 20.0,
    "skin_fraction": 0.5,
    "input_noise_mv": 3.0,
    "post_noise_mv": 1.5,
    "icn_mv": 2.0,
    "hf_noise_mv": 1.0,
    "tx_rlm": 0.95,
    "tx_snr_db": 31.0,
    "jitter_rms_ui": 0.01,
}
# The reference CTLE's codes (shelf, low, mid, high) and a far target for the fake surface.
REFERENCE_CODES = (0, 2, 2, 2)
FAR_TARGET = (2, -2, 2, 2)


def _score(scenario, codes):
    """Known score surface: 20 dB minus loss / 4 minus the squared code distance to a target.

    The target is the reference CTLE without aggressors (headroom 0) and
    FAR_TARGET with them (headroom 2**2 + 4**2 = 20 dB).
    """
    target = REFERENCE_CODES if scenario.crosstalk is None else FAR_TARGET
    distance = sum((code - goal) ** 2 for code, goal in zip(codes, target))
    return 20.0 - scenario.loss_db / 4 - distance


def _evaluation(candidate_id, snr):
    """A minimal synthetic measurement of one candidate."""
    return CandidateEvaluationV2(
        candidate_id=candidate_id,
        per_eye_snr_db=(snr, snr, snr),
        minimum_eye_snr_db=snr,
        training_mse=0.0,
        sampling_offset_ui=0.1,
        timing_locked=True,
        decision_errors=0,
        measured_symbols=1000,
    )


def _measure(profile, scenario, config):
    """Fake measure function: the whole 1715 catalog, in catalog order, on the known surface."""
    return tuple(_evaluation(c.candidate_id, _score(scenario, c.indices)) for c in diag.stage1b_catalog(config.shelf_zero))


def _subset():
    """One continuous scenario with aggressors, one without, and one stress-drift scenario."""
    continuous = [item for item in SCENARIOS if item.family == "continuous"]
    with_xt = next(item for item in continuous if item.scenario.crosstalk is not None)
    without_xt = next(item for item in continuous if item.scenario.crosstalk is None)
    drift = next(item for item in SCENARIOS if item.family == "stress-drift")
    return (with_xt, without_xt, drift)


# ----------------------------------------------------------------- sampling
def test_latin_hypercube_puts_one_point_in_every_stratum():
    # In every dimension the 10 points fall into the 10 strata once each.
    points = labels.latin_hypercube(10, 3, np.random.default_rng(0))
    assert points.shape == (10, 3)
    assert np.all((points >= 0) & (points < 1))
    for column in range(3):
        np.testing.assert_array_equal(np.sort(np.floor(points[:, column] * 10)), np.arange(10))


@pytest.mark.parametrize("count", [0, True, 2.5])
def test_latin_hypercube_rejects_bad_counts(count):
    # Zero, a bool or a non-integer count is an error.
    with pytest.raises(ValueError):
        labels.latin_hypercube(count, 2, np.random.default_rng(0))


def test_continuous_values_are_in_range_rounded_and_reproducible():
    # Every drawn value lies in its range, is rounded and is a plain float.
    values = labels.continuous_values(32, labels.DEFAULT_SEED)
    for row in values:
        for factor in labels.CONTINUOUS_FACTORS:
            value = row[factor.name]
            assert factor.low <= value <= factor.high
            assert value == round(value, factor.decimals)
            assert type(value) is float
    # The same seed repeats the family; another seed draws a new one.
    assert values == labels.continuous_values(32, labels.DEFAULT_SEED)
    assert values != labels.continuous_values(32, labels.DEFAULT_SEED + 1)


@pytest.mark.parametrize(
    "arguments",
    [("x", 1.0, 1.0, 2), ("x", 2.0, 1.0, 2), ("x", float("nan"), 1.0, 2), ("x", 0.0, 1.0, -1), ("x", 0.0, 1.0, True)],
)
def test_continuous_factor_rejects_bad_ranges(arguments):
    # An empty, reversed or NaN range, or bad decimals, is an error.
    with pytest.raises(ValueError):
        labels.ContinuousFactor(*arguments)


# ---------------------------------------------------------------- scenarios
def test_continuous_scenario_converts_every_factor():
    # Every factor lands in the evaluator's scenario in level units.
    unit = stage1a.LEVEL_UNIT_MV
    item = labels.continuous_scenario(4, VALUES, 100, CONFIG)
    scenario = item.scenario
    assert item.scenario_id == "cont-05"
    assert (item.family, item.variant, item.base_id) == ("continuous", "", "")
    # Its own seed, derived from the family seed and its index.
    assert scenario.seed == 105
    assert (scenario.loss_db, scenario.skin_fraction) == (20.0, 0.5)
    # Input and HF-stage noise are declared by their rms after the AFE; post noise directly.
    expected_in = input_noise_sigma(3.0 / unit, CONFIG.samples_per_ui, CONFIG.afe_bandwidth)
    expected_hf = input_noise_sigma(1.0 / unit, CONFIG.samples_per_ui, CONFIG.afe_bandwidth)
    assert scenario.sigma_in == pytest.approx(expected_in)
    assert scenario.sigma_hf == pytest.approx(expected_hf)
    assert scenario.sigma_post == pytest.approx(1.5 / unit)
    assert (scenario.transmitter.rlm, scenario.transmitter.snr_db) == (0.95, 31.0)
    assert scenario.jitter_rms_ui == 0.01
    # Crosstalk: the Stage 1a NEXT/FEXT split of 2 mV ICN, with the aggressor clocks drifting.
    assert scenario.crosstalk == replace(stage1a.crosstalk_for_icn(2.0), frequency_offset_ppm=labels.DRIFT_PPM)
    assert item.crosstalk == stage1a.CrosstalkSetting("icn", 2.0)
    assert item.factors == VALUES


@pytest.mark.parametrize("icn_mv", [-0.5, 0.0, -0.0])
def test_continuous_scenario_without_aggressors(icn_mv):
    # An ICN draw at or below zero means no aggressors, declared as a plain 0.0 mV.
    item = labels.continuous_scenario(0, {**VALUES, "icn_mv": icn_mv}, 100, CONFIG)
    assert item.scenario.crosstalk is None
    assert item.crosstalk.name == "none"
    assert item.crosstalk.icn_mv == 0.0 and math.copysign(1.0, item.crosstalk.icn_mv) == 1.0


def test_default_families_have_the_declared_sizes():
    # 32 continuous plus 24 stress-drift scenarios, all with unique IDs.
    ids = [item.scenario_id for item in SCENARIOS]
    assert len(ids) == len(set(ids)) == 56
    continuous = [item for item in SCENARIOS if item.family == "continuous"]
    assert [item.scenario_id for item in continuous] == [f"cont-{k:02d}" for k in range(1, 33)]
    # A quarter of the ICN strata lie below zero, so about 8 scenarios have no aggressors.
    without = [item for item in continuous if item.scenario.crosstalk is None]
    assert len(without) == sum(item.factors["icn_mv"] <= 0 for item in continuous)
    assert 8 <= len(without) <= 9
    # Every aggressor of both families drifts.
    for item in SCENARIOS:
        if item.scenario.crosstalk is not None:
            assert item.scenario.crosstalk.frequency_offset_ppm == labels.DRIFT_PPM
    # The family filter keeps one family only.
    assert {item.family for item in labels.label_scenarios(CONFIG, ("stress-drift",))} == {"stress-drift"}


def test_stress_drift_is_the_stage1b_stress_family_with_drifting_aggressors():
    # Each scenario is its Stage 1b stress twin (or center) with only the aggressor clock changed.
    stage1b = {item.scenario_id: item for item in diag.diagnostic_scenarios(CONFIG)}
    drift = [item for item in SCENARIOS if item.family == "stress-drift"]
    assert len(drift) == 24
    for item in drift:
        twin_id = item.base_id if item.variant == "center" else f"stress-{item.variant}-{item.base_id}"
        source = stage1b[twin_id].scenario
        expected = replace(source, crosstalk=replace(source.crosstalk, frequency_offset_ppm=labels.DRIFT_PPM))
        assert item.scenario == expected
        assert item.scenario_id == f"sdrift-{item.variant}-{item.base_id}"
    # The xt-drift variant is left out (on a drifting center it is the center itself).
    assert "xt-drift" not in {item.variant for item in drift}
    assert {item.base_id for item in drift} == set(diag.STRESS_CENTER_IDS)


@pytest.mark.parametrize(
    "changes",
    [{"family": "base"}, {"variant": "rlm"}, {"family": "stress-drift"}, {"hf_noise_mv": -1.0}, {"hf_noise_mv": float("nan")}],
)
def test_label_scenario_rejects_bad_fields(changes):
    # Only this tool's families; a variant exactly for stress-drift; a valid sigma_HF.
    with pytest.raises(ValueError):
        replace(SCENARIOS[0], **changes)


def test_scenario_metadata_adds_the_drawn_factors():
    # The Stage 1b fields, plus the factors (empty for stress-drift).
    continuous = SCENARIOS[0]
    metadata = labels.scenario_metadata(continuous)
    assert metadata["factors"] == continuous.factors
    assert set(diag.scenario_metadata(continuous)) | {"factors"} == set(metadata)
    assert labels.scenario_metadata(SCENARIOS[-1])["factors"] == {}


# ---------------------------------------------------------------------- run
def test_run_labels_writes_the_stage1b_layout(tmp_path):
    # Two profiles and three scenarios on the known surface.
    output = tmp_path / "labels"
    lines = []
    summary = labels.run_labels(
        output, profiles=("P1", "P4"), config=CONFIG, scenarios=_subset(), measure=_measure, progress=lines.append
    )
    # The four outputs, one progress line per task.
    assert {path.name for path in output.iterdir()} == {"candidate_scores.csv", "manifest.json", "summary.json", "report.md"}
    assert len(lines) == 2 * 3
    with (output / "candidate_scores.csv").open(encoding="utf-8", newline="") as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == 2 * 3 * 1715
    # The manifest says how to rebuild the scenarios.
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["diagnostic_version"] == labels.DIAGNOSTIC_VERSION
    assert manifest["sampling"] == {"families": list(labels.FAMILIES), "count": 32, "seed": labels.DEFAULT_SEED}
    assert [entry["scenario_id"] for entry in manifest["scenarios"]] == [item.scenario_id for item in _subset()]
    assert manifest["scenarios"][0]["factors"] == _subset()[0].factors
    # Headroom: 20 dB in the scenarios with aggressors (one continuous, the stress-drift one), else 0.
    continuous = summary["P1"]["continuous"]
    assert continuous["scenarios"] == 2
    assert continuous["headroom_db"]["mean"] == pytest.approx(10.0)
    assert summary["P4"]["stress-drift"]["headroom_db"]["mean"] == pytest.approx(20.0)
    assert continuous["invalid_measurements"] == continuous["unlocked_measurements"] == 0
    # The stored summary and the report agree with the returned one.
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == json.loads(json.dumps(summary))
    assert "| P1 | continuous | 2 |" in (output / "report.md").read_text(encoding="utf-8")


def test_run_labels_output_reads_with_the_stage1a_loader(tmp_path):
    # The analysis loader reads the run; its scores are the fake surface.
    output = tmp_path / "labels"
    subset = _subset()
    labels.run_labels(output, profiles=("P1",), config=CONFIG, scenarios=subset, measure=_measure, progress=None)
    run = analysis.load_run(output)
    by_id = {c.candidate_id: c for c in diag.stage1b_catalog(CONFIG.shelf_zero)}
    for row, item in enumerate(subset):
        expected = [_score(item.scenario, by_id[candidate_id].indices) for candidate_id in run.candidate_ids]
        np.testing.assert_allclose(run.profiles["P1"].scores[row], expected)


def test_run_labels_rejects_bad_input(tmp_path):
    # Bad profiles, workers or scenarios fail before any work; an existing folder is never reused.
    def run(output=tmp_path / "new", **changes):
        """run_labels with valid defaults, except for the given changes."""
        arguments = {"profiles": ("P1",), "scenarios": _subset(), "measure": _measure, "progress": None}
        arguments.update(changes)
        return labels.run_labels(output, **arguments)

    for changes in ({"profiles": ("P5",)}, {"profiles": ("P1", "P1")}, {"workers": 0}, {"workers": True}):
        with pytest.raises(ValueError):
            run(**changes)
    with pytest.raises(ValueError):
        run(scenarios=(_subset()[0], _subset()[0]))
    with pytest.raises(FileExistsError):
        run(output=tmp_path)
    # A measure function that does not return the whole catalog in order is an error.
    with pytest.raises(RuntimeError):
        run(measure=lambda profile, scenario, config: _measure(profile, scenario, config)[::-1])
    assert not (tmp_path / "new").exists()


class _Stop(Exception):
    """Stands for a run that stops (a crash, a kill or a Ctrl+C) in the middle."""


def test_a_stopped_run_resumes_with_the_same_results(tmp_path):
    # An uninterrupted run gives the expected files.
    whole = tmp_path / "whole"
    labels.run_labels(whole, profiles=("P1", "P4"), config=CONFIG, scenarios=_subset(), measure=_measure, progress=None)
    assert not (tmp_path / "whole.checkpoint").exists()

    # A second run stops after four of its six tasks.
    output = tmp_path / "stopped"
    calls = []

    def stopping(profile, scenario, config):
        """The fake measure function, stopping the run at the fifth task."""
        if len(calls) == 4:
            raise _Stop
        calls.append(profile)
        return _measure(profile, scenario, config)

    with pytest.raises(_Stop):
        labels.run_labels(output, profiles=("P1", "P4"), config=CONFIG, scenarios=_subset(), measure=stopping, progress=None)
    # No outputs yet, but the four finished tasks are on disk.
    assert not output.exists()
    assert len(list((tmp_path / "stopped.checkpoint").glob("*.pkl"))) == 4

    # Without --resume, the run refuses to start over the old checkpoint.
    with pytest.raises(FileExistsError, match="--resume"):
        labels.run_labels(output, profiles=("P1", "P4"), config=CONFIG, scenarios=_subset(), measure=_measure, progress=None)

    # With --resume, only the two missing tasks are measured, and the counter continues at 5.
    resumed_calls = []
    lines = []

    def counting(profile, scenario, config):
        """The fake measure function, counting its calls."""
        resumed_calls.append(profile)
        return _measure(profile, scenario, config)

    labels.run_labels(
        output, profiles=("P1", "P4"), config=CONFIG, scenarios=_subset(), measure=counting, progress=lines.append, resume=True
    )
    assert len(resumed_calls) == 2
    assert lines[0] == "resuming: 4 of 6 tasks were finished earlier"
    assert lines[1].startswith("[5/6]") and lines[2].startswith("[6/6]")
    # The outputs equal the uninterrupted run's, byte for byte, and the checkpoint is gone.
    for name in ("candidate_scores.csv", "manifest.json", "summary.json", "report.md"):
        assert (output / name).read_bytes() == (whole / name).read_bytes()
    assert not (tmp_path / "stopped.checkpoint").exists()


def test_resume_refuses_a_checkpoint_of_other_settings(tmp_path):
    # Stop a P1-only run after one task, then resume it as a P4 run: the fingerprints differ.
    output = tmp_path / "out"

    def stopping(profile, scenario, config):
        """Measure one task, then stop."""
        if (tmp_path / "out.checkpoint" / "P1_{}.pkl".format(_subset()[0].scenario_id)).exists():
            raise _Stop
        return _measure(profile, scenario, config)

    with pytest.raises(_Stop):
        labels.run_labels(output, profiles=("P1",), config=CONFIG, scenarios=_subset(), measure=stopping, progress=None)
    with pytest.raises(ValueError, match="other settings"):
        labels.run_labels(output, profiles=("P4",), config=CONFIG, scenarios=_subset(), measure=_measure, progress=None, resume=True)


def test_main_quick_runs_two_continuous_and_one_stress_drift_scenario(tmp_path, monkeypatch, capsys):
    # The quick command with the fake measure: its scenarios, short streams and sampling.
    original = labels.run_labels
    monkeypatch.setattr(labels, "run_labels", lambda *args, **kwargs: original(*args, measure=_measure, **kwargs))
    output = tmp_path / "quick"
    assert labels.main(["--quick", "--output", str(output), "--workers", "1", "--profiles", "p1"]) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["quick"] is True
    assert [entry["scenario_id"] for entry in manifest["scenarios"]] == ["cont-01", "cont-02", *labels.QUICK_STRESS_IDS]
    assert manifest["evaluator_config"]["adaptation_symbols"] == labels.QUICK_SYMBOLS
    assert manifest["sampling"]["count"] == labels.QUICK_COUNT
    assert "Report:" in capsys.readouterr().out


def test_main_passes_resume_to_the_run(tmp_path, monkeypatch):
    # --resume reaches run_labels; without it, resume stays False.
    seen = []
    original = labels.run_labels
    monkeypatch.setattr(
        labels, "run_labels", lambda *args, **kwargs: seen.append(kwargs["resume"]) or original(*args, measure=_measure, **kwargs)
    )
    common = ["--quick", "--workers", "1", "--profiles", "p1"]
    labels.main(common + ["--output", str(tmp_path / "a")])
    labels.main(common + ["--output", str(tmp_path / "b"), "--resume"])
    assert seen == [False, True]


def test_main_rejects_a_zero_count(tmp_path):
    # --count must be at least one.
    with pytest.raises(SystemExit):
        labels.main(["--count", "0", "--output", str(tmp_path / "out")])
