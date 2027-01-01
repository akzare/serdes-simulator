"""Tests for the baud-rate probe (ctle_v2_baud_rate_probe.py).

A fake per-link function stands in for the selectors and the oracle. Its
oracle is a known score surface, so every regret and gap can be worked out
by hand:

* every design predicts the surface itself (regret 0), unless a test boosts
  the second-best candidate for one profile and design: it is then chosen
  and loses exactly 1 dB (the surface falls by 1 dB per code step next to
  its best);
* the half-UI samples and lock offsets are the truth plus known errors.

No test here runs the real selectors: the ML gate's tests do that on a probe
link, and these tests must stay light.
"""

import csv
import json
import re

import numpy as np
import pytest

from serdes_sim import ctle_physics_baud_v2 as baud
from serdes_sim import ctle_physics_v2 as physics
from serdes_sim import ctle_v2_baud_rate_probe as probe
from serdes_sim import ctle_v2_fast_diagnostic as fd
from serdes_sim import ctle_v2_ml_gate as gate
from serdes_sim import ctle_v2_validation_labels as labels
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import RECEIVER_PROFILES, CtleBenchmarkV2Config

# The evaluator settings the probe uses by default (the labels' settings).
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# The 1715-candidate catalog and its IDs; the oracle's values come in this order.
CATALOG = diag.stage1b_catalog(CONFIG.shelf_zero)
CATALOG_IDS = tuple(candidate.candidate_id for candidate in CATALOG)
# The best codes (shelf, low, mid, high) of the fake oracle surface.
TARGET = (0, 2, 2, 2)
# The fake truth: a T/2 pulse with its cursor (1.0) at T/2 position 8, and the true lock offsets of B and C.
TAPS = CONFIG.pulse_pre + 1 + CONFIG.pulse_post
TRUE_HALF_SPACED = np.exp(-np.abs(np.arange(2 * TAPS) - 2 * CONFIG.pulse_pre) / 3.0)
TRUE_OFFSETS = {"B": -11 / 32, "C": -18 / 32}
# The fake baud-rate estimate: every half-UI sample 0.001 too high, and the joint fit's offsets one lock step late.
HALF_ERROR = 0.001
STEP = baud.fine_step(CONFIG.timing_resolution)
# Every output file of a probe run.
OUTPUT_FILES = ("probe.csv", "prior.json", "manifest.json", "summary.json", "report.md")


def _surface(scenario):
    """Known oracle surface (dB): 20 minus loss / 4 minus the squared code distance to TARGET, in catalog order."""
    values = []
    for candidate in CATALOG:
        distance = sum((code - goal) ** 2 for code, goal in zip(candidate.indices, TARGET))
        values.append(20.0 - scenario.loss_db / 4 - distance)
    return np.array(values)


def _fake_prior():
    """A valid prior that the fake per-link function ignores (its numbers reach the manifest)."""
    rules = {
        rule: baud.RulePrior(rule, np.ones(physics.SelectorSettings().transfer_fft_size // 2 + 1), 500.0, (-0.3, -0.5), (0.1, 0.2), (1e-7, 4e-7))
        for rule in baud.PRIOR_RULES
    }
    settings = gate.GATE_SETTINGS
    return baud.BaudRatePrior((settings.reference_id, *settings.noise_reference_ids), settings.transfer_fft_size, rules, ("prior-01",))


def _fake_evaluate(scenario, scenario_id, config, profiles, designs, prior, with_oracle, boost=(), seen=None):
    """Fake per-link work: the oracle is the known surface, and every design predicts it.

    boost: (profile, design) pairs whose second-best candidate is predicted
    1.5 dB too high (it is chosen and loses 1 dB). seen: a list that gets
    (link ID, design names, with_oracle) of every call.
    """
    if seen is not None:
        seen.append((scenario_id, tuple(designs), with_oracle))
    surface = _surface(scenario)
    # Candidates from best to worst; order[1] is one of the candidates 1 dB below the best.
    order = np.argsort(-surface, kind="stable")
    truth = baud.ReferenceTruth(TRUE_HALF_SPACED, {"B": np.zeros(TAPS), "C": np.zeros(TAPS)}, dict(TRUE_OFFSETS))
    results = {}
    for profile in profiles:
        per_design = {}
        for name, design in designs.items():
            # The prediction: the surface itself, with the second-best candidate boosted if asked.
            predicted = surface.copy()
            if (profile, name) in boost:
                predicted[order[1]] += 1.5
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
    # The oracle of every profile is the surface itself.
    oracle = {profile: surface.copy() for profile in profiles}
    return gate.ScenarioOutcome(scenario_id, results, truths, oracle, 1.0)


def _with(**knobs):
    """The fake per-link function with some boosts, or with a call log."""
    return lambda *arguments: _fake_evaluate(*arguments, **knobs)


def _run(output, **changes):
    """run_probe on two links, P1 and P4, with the fake per-link function and the fake prior, except for the given changes."""
    arguments = {"count": 2, "profiles": ("P1", "P4"), "evaluate": _fake_evaluate, "progress": None, "prior": _fake_prior()}
    arguments.update(changes)
    return probe.run_probe(output, **arguments)


def _read_csv(path):
    """Rows of a CSV file as dicts."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


# ------------------------------------------------------------------ links
def test_probe_links_are_new_continuous_links():
    # Continuous links with their own IDs and seeds (7301 onwards), apart from every other family.
    links = probe.probe_links(CONFIG, 3)
    assert [item.scenario_id for item in links] == ["probe-01", "probe-02", "probe-03"]
    assert [item.scenario.seed for item in links] == [7301, 7302, 7303]
    assert {item.family for item in links} == {"continuous"}
    probe.check_links_apart(links, baud.PRIOR_COUNT)


@pytest.mark.parametrize(
    "seed, family",
    [
        (labels.DEFAULT_SEED, "validation (continuous)"),
        (0, "validation (Stage 1b lists)"),
        (fd.CALIBRATION_SEED, "Stage 3 calibration"),
        (baud.PRIOR_SEED, "baud-rate prior"),
    ],
)
def test_links_that_reuse_another_familys_seeds_are_refused(seed, family):
    # A link with another family's seed would share that scenario's random numbers.
    # Seed 0 gives the link seeds 1 and 2; seed 1 is the one of every Stage 1a and 1b scenario.
    links = probe.probe_links(CONFIG, 2, seed)
    with pytest.raises(ValueError, match=re.escape(family)):
        probe.check_links_apart(links, baud.PRIOR_COUNT)


def test_scaled_designs_multiply_only_the_records():
    # Scale 1 is the gate's designs themselves; the other scales follow them, named '-x2', '-x4'.
    designs = probe.scaled_designs(gate.DESIGNS, (1, 2, 4))
    names = list(gate.DESIGNS)
    assert list(designs) == names + [f"{name}-x2" for name in names] + [f"{name}-x4" for name in names]
    for name, design in gate.DESIGNS.items():
        assert designs[name] == design
    # Only the recorded symbols per visit grow: 4 rounds x settings x (100 settle + scale x segment).
    symbols = {name: physics.acquisition_symbols(design.settings) for name, design in designs.items()}
    assert symbols["four-setting-x2"] == 4 * 4 * (100 + 2 * 1_000) == 33_600
    assert symbols["baud-rate-x4"] == 4 * 3 * (100 + 4 * 1_366) == 66_768
    # The method stays, and the role says the records are longer.
    assert designs["a-only-x2"].method == baud.METHOD_A_ONLY
    assert designs["a-only-x2"].role.endswith("records x2")


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_scaled_designs_reject_bad_scales(bad):
    # A scale is a positive integer; True is not accepted as 1.
    with pytest.raises(ValueError):
        probe.scaled_designs(gate.DESIGNS, (1, bad))


# -------------------------------------------------------------------- run
def test_run_scores_every_design_against_the_oracle(tmp_path):
    # Two links, scales 1 and 2; the baud-rate design is boosted for P4 only.
    seen = []
    summary = _run(tmp_path / "out", scales=(1, 2), evaluate=_with(boost={("P4", "baud-rate")}, seen=seen))
    assert all((tmp_path / "out" / name).is_file() for name in OUTPUT_FILES)
    assert not (tmp_path / "out.checkpoint").exists()
    # Each link ran once, with the oracle, and with every design at both scales.
    assert [call[0] for call in seen] == ["probe-01", "probe-02"]
    assert all(call[2] is True for call in seen)
    assert set(seen[0][1]) == {*gate.DESIGNS, *(f"{name}-x2" for name in gate.DESIGNS)}
    # One row per profile, link and design.
    assert len(_read_csv(tmp_path / "out" / "probe.csv")) == 2 * 2 * 2 * len(gate.DESIGNS)
    # The exact designs have no regret; the boosted one loses 1 dB, and so does its paired gap to four-setting.
    p1, p4 = summary["profiles"]["P1"], summary["profiles"]["P4"]
    assert p1["baud-rate"]["regret_db"]["mean"] == 0.0
    assert p4["baud-rate"]["regret_db"]["mean"] == pytest.approx(1.0)
    assert p4["baud-rate"]["gap_interval"]["mean"] == pytest.approx(1.0)
    assert p4["baud-rate"]["regret_above_db"] == {"0.2": 2, "0.5": 2}
    assert p4["baud-rate-x2"]["regret_db"]["mean"] == 0.0
    # Symbols, and the estimate errors against the truth: 205 half-UI samples each 0.001 off; offsets 1/64 UI off.
    assert p1["baud-rate-x2"]["acquisition_symbols"] == 4 * 3 * (100 + 2 * 1_366)
    assert p1["baud-rate"]["half_sample_error"]["median"] == pytest.approx(TAPS * HALF_ERROR**2)
    assert p1["baud-rate"]["offset_error_b_ui"]["mean"] == pytest.approx(1 / 64)
    assert p1["four-setting"]["offset_error_c_ui"]["count"] == 0
    # The manifest names the links, scales and designs; the report has one table per profile and the prior.
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["links"]["ids"] == ["probe-01", "probe-02"] and manifest["links"]["seed"] == probe.PROBE_SEED
    assert manifest["scales"] == [1, 2]
    assert manifest["acquisition_symbols"]["four-setting-x2"] == 33_600
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "## P1" in report and "## P4" in report and "## Prior" in report


def test_quick_mode_runs_two_links(tmp_path):
    # Quick mode ignores the link count, and the report says it is not for analysis.
    summary = _run(tmp_path / "out", count=5, quick=True)
    assert summary["profiles"]["P1"]["baud-rate"]["links"] == probe.QUICK_COUNT
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "quick run: not for analysis" in report


def test_run_rejects_bad_input(tmp_path):
    # An existing folder, an unknown profile, a bool count, scales without 1 or repeated, and validation seeds.
    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        _run(existing)
    with pytest.raises(ValueError):
        _run(tmp_path / "a", profiles=("P9",))
    with pytest.raises(ValueError):
        _run(tmp_path / "b", count=True)
    with pytest.raises(ValueError):
        _run(tmp_path / "c", scales=(2,))
    with pytest.raises(ValueError):
        _run(tmp_path / "d", scales=(1, 1))
    with pytest.raises(ValueError, match="validation"):
        _run(tmp_path / "e", seed=labels.DEFAULT_SEED)
    # A refused run writes nothing.
    assert not any((tmp_path / name).exists() for name in "abcde")


class _Stop(Exception):
    """Stands for a run that stops (a crash, a kill or a Ctrl+C) in the middle."""


def test_a_stopped_probe_resumes_with_the_same_results(tmp_path):
    # An uninterrupted run gives the reference files.
    whole = tmp_path / "whole"
    _run(whole)
    # A second run stops after the first link.
    output = tmp_path / "stopped"
    calls = []

    def stopping(*arguments):
        """The fake worker, stopping the run at the second link."""
        if calls:
            raise _Stop
        calls.append(arguments[1])
        return _fake_evaluate(*arguments)

    with pytest.raises(_Stop):
        _run(output, evaluate=stopping)
    assert not output.exists()
    assert len(list((tmp_path / "stopped.checkpoint").glob("*.pkl"))) == 1
    # Without --resume the run refuses; with it, only the missing link runs.
    with pytest.raises(FileExistsError, match="--resume"):
        _run(output)
    resumed = []
    _run(output, evaluate=lambda *arguments: resumed.append(arguments[1]) or _fake_evaluate(*arguments), resume=True)
    assert resumed == ["probe-02"]
    # The outputs equal the uninterrupted run's, byte for byte, and the checkpoint is gone.
    for name in OUTPUT_FILES:
        assert (output / name).read_bytes() == (whole / name).read_bytes()
    assert not (tmp_path / "stopped.checkpoint").exists()


# ------------------------------------------------------------ command line
def test_main_needs_an_output_folder_and_integer_scales(tmp_path):
    # A full run must name its output folder, so it never writes into data/ by accident; scales are integers.
    with pytest.raises(SystemExit):
        probe.main([])
    with pytest.raises(SystemExit):
        probe.main(["--output", str(tmp_path / "x"), "--scales", "1,two"])


def test_main_passes_its_options_to_the_run(tmp_path, monkeypatch, capsys):
    # --links, --profiles, --scales and --resume reach run_probe; the fake worker and prior do the work.
    seen = []
    original = probe.run_probe

    def fake_run(*args, **kwargs):
        """The real run with the fake worker and prior."""
        seen.append(kwargs)
        return original(*args, evaluate=_fake_evaluate, prior=_fake_prior(), **kwargs)

    monkeypatch.setattr(probe, "run_probe", fake_run)
    arguments = ["--output", str(tmp_path / "a"), "--links", "2", "--profiles", "p1", "--scales", "1,2", "--workers", "1"]
    assert probe.main(arguments) == 0
    assert "P1: mean regret baud-rate " in capsys.readouterr().out
    options = seen[0]
    assert options["count"] == 2 and tuple(options["profiles"]) == ("P1",)
    assert options["scales"] == (1, 2) and options["resume"] is False
