"""Tests for the Stage 3 fast evaluator (ctle_fast_v2.py).

The symbol counts are checked against the frozen plan values (section 9.1),
the stream rule against its promises (same key, same streams; new key, new
streams; a random start phase only for drifting aggressors), and one real
fast measurement against the full evaluator on an easy scenario.
"""

from dataclasses import replace

import numpy as np
import pytest

from serdes_sim import ctle_fast_v2 as fast
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import (
    RECEIVER_PROFILES,
    CandidateEvaluationV2,
    CrosstalkImpairment,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    coarse_to_fine_search_v2,
)
from serdes_sim.ctle_cascade_v2 import v1_reference_candidate

# The labels' evaluator settings (Stage 1b and Stage 2 runs).
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# A plain scenario, and the same link with fixed-phase and with drifting aggressors.
PLAIN = CtleScenarioV2(loss_db=12.0, skin_fraction=0.5, sigma_in=0.02, sigma_post=0.01, seed=7)
FIXED = replace(PLAIN, crosstalk=CrosstalkImpairment(next_rms=0.01, fext_rms=0.03))
DRIFTING = replace(PLAIN, crosstalk=CrosstalkImpairment(next_rms=0.01, fext_rms=0.03, frequency_offset_ppm=100.0))


# ------------------------------------------------------------------ settings
def test_settings_defaults_are_the_frozen_values():
    # Plan section 9.1: LS on 2,000 training symbols, 8,000 measured, random aggressor phase.
    settings = fast.FastSettings()
    assert (settings.training_symbols, settings.measurement_symbols, settings.trainer) == (2_000, 8_000, "ls")
    assert settings.random_aggressor_phase is True


@pytest.mark.parametrize(
    "changes",
    [
        {"training_symbols": 0},
        {"training_symbols": True},
        {"measurement_symbols": 2.5},
        {"trainer": "rls"},
        {"random_aggressor_phase": 1},
    ],
)
def test_settings_reject_bad_values(changes):
    # Counts must be positive integers (not booleans), the trainer known, the flag a bool.
    with pytest.raises(ValueError):
        fast.FastSettings(**changes)


# ------------------------------------------------------------- symbol counts
def test_symbol_counts_match_the_plan():
    # Settle 256 for every profile (the noise filter); delay = cursor 4 + FFE pre-taps.
    expected = {"P1": 10_261, "P2": 10_262, "P3": 10_263, "P4": 10_261}
    for name, profile in RECEIVER_PROFILES.items():
        assert fast.settle_symbols(profile, CONFIG) == 256
        delay = 4 + profile.ffe_pre
        assert fast.stream_lengths(profile, CONFIG, fast.FastSettings()) == (256 + delay + 2_000, 256 + delay + 8_000)
        # Charged: settle + delay + training + measured (the second warm-up is not charged).
        assert fast.charged_symbols(profile, CONFIG, fast.FastSettings()) == expected[name]


def test_fast_config_changes_only_the_streams_and_the_trainer():
    # Everything else (AFE, pulse window, clock grid) stays as in the labels.
    profile = RECEIVER_PROFILES["P2"]
    config = fast.fast_config(profile, CONFIG, fast.FastSettings(trainer="nlms"))
    assert config == replace(CONFIG, adaptation_symbols=2_262, measurement_symbols=8_262, trainer="nlms")


# ------------------------------------------------------------------- streams
def test_measurement_seed_is_reproducible_and_key_dependent():
    # The same key gives the same values (a resumed run repeats them exactly).
    assert fast.measurement_seed(7, (1, 2, 3), 64) == fast.measurement_seed(7, (1, 2, 3), 64)
    # Other keys or another scenario seed give other seeds.
    seeds = {fast.measurement_seed(7, (1, 2, k), 64)[0] for k in range(50)}
    assert len(seeds) == 50
    assert fast.measurement_seed(8, (1, 2, 3), 64)[0] != fast.measurement_seed(7, (1, 2, 3), 64)[0]
    # The phase is one of the 64 fine steps, and it takes many values over many keys.
    phases = [fast.measurement_seed(7, (k,), 64)[1] for k in range(200)]
    assert min(phases) >= 0 and max(phases) < 64 and len(set(phases)) > 30


def test_scenario_key_is_stable_and_distinguishes_ids():
    # CRC-32 of the ID: the same every run, different for different IDs.
    assert fast.scenario_key("cont-01") == fast.scenario_key("cont-01")
    assert fast.scenario_key("cont-01") != fast.scenario_key("cont-02")


def test_measurement_scenario_randomizes_only_drifting_aggressors():
    key = (1, 2, 3)
    # Drifting aggressors: new seed and a random start phase on the 1/64-UI grid.
    drifting = fast.measurement_scenario(DRIFTING, key, 64)
    seed, phase = fast.measurement_seed(DRIFTING.seed, key, 64)
    assert drifting.seed == seed
    assert drifting.crosstalk.phase_offset_ui == phase / 64
    assert replace(drifting, seed=DRIFTING.seed, crosstalk=DRIFTING.crosstalk) == DRIFTING
    # Fixed-phase aggressors and no aggressors: only the seed changes.
    for scenario in (FIXED, PLAIN):
        own = fast.measurement_scenario(scenario, key, 64)
        assert own == replace(scenario, seed=seed)
    # With the random phase switched off, the drifting phase stays too.
    assert fast.measurement_scenario(DRIFTING, key, 64, random_phase=False) == replace(DRIFTING, seed=seed)


def test_full_repeat_changes_only_the_seed():
    # The full repeat keeps the labels' aggressor phase.
    repeat = fast.full_repeat_scenario(DRIFTING, (5, 0), 64)
    assert repeat == replace(DRIFTING, seed=fast.measurement_seed(DRIFTING.seed, (5, 0), 64)[0])


# ------------------------------------------------------------- measurements
@pytest.fixture(scope="module")
def reference_results():
    """Two fast measurements of the reference CTLE on the same key, one on another key, and the full label."""
    profile = RECEIVER_PROFILES["P1"]
    candidate = v1_reference_candidate()
    evaluator = fast.FastEvaluator(profile, CONFIG)
    first = evaluator.measure(DRIFTING, candidate, (1, 0, 0))
    again = evaluator.measure(DRIFTING, candidate, (1, 0, 0))
    other = evaluator.measure(DRIFTING, candidate, (1, 0, 1))
    full = CtleV2Evaluator(profile, CONFIG)
    label = full.evaluate(full.prepare(DRIFTING), candidate)
    return evaluator, first, again, other, label


def test_fast_measurement_uses_the_frozen_lengths(reference_results):
    # Exactly 8,000 measured symbols, and the charged count of P1.
    evaluator, first, _, _, _ = reference_results
    assert first.valid and first.measured_symbols == 8_000
    assert evaluator.charged_symbols == 10_261


def test_same_key_repeats_and_new_key_draws_new_noise(reference_results):
    # The same key gives the identical measurement; another key an independent one.
    _, first, again, other, _ = reference_results
    assert first == again
    assert other.minimum_eye_snr_db != first.minimum_eye_snr_db


def test_fast_measurement_is_close_to_the_label(reference_results):
    # An easy 12 dB link: the fast score is within a few tenths of a dB of the full label.
    _, first, _, other, label = reference_results
    for result in (first, other):
        assert abs(result.minimum_eye_snr_db - label.minimum_eye_snr_db) < 0.5


def test_fast_search_gives_every_candidate_its_own_key():
    # A fake evaluator on a known surface records the keys it is given.
    catalog = diag.stage1b_catalog(CONFIG.shelf_zero)
    index_of = {candidate.candidate_id: k for k, candidate in enumerate(catalog)}
    target = (2, 0, 1, 3)

    class Recorder:
        """Stands for FastEvaluator: a score that falls with the distance to `target`."""

        def __init__(self):
            self.keys = []

        def measure(self, scenario, candidate, key_values):
            self.keys.append(tuple(key_values))
            distance = sum((code - goal) ** 2 for code, goal in zip(candidate.indices, target))
            snr = 20.0 - distance
            return CandidateEvaluationV2(
                candidate_id=candidate.candidate_id,
                per_eye_snr_db=(snr, snr, snr),
                minimum_eye_snr_db=snr,
                training_mse=0.0,
                sampling_offset_ui=0.0,
                timing_locked=True,
                decision_errors=0,
                measured_symbols=8_000,
            )

    recorder = Recorder()
    result = fast.fast_search(recorder, PLAIN, catalog, (9, 1, 2, fast.TASK_SEARCH))
    # Every key is the given prefix plus the measured candidate's catalog index, all distinct.
    assert len(set(recorder.keys)) == len(recorder.keys) == len(result.evaluations)
    assert all(key[:4] == (9, 1, 2, fast.TASK_SEARCH) for key in recorder.keys)
    assert {key[4] for key in recorder.keys} == {index_of[e.candidate_id] for e in result.evaluations}
    # The search itself is the benchmark's: the same choice as a direct call on the same surface.
    direct = coarse_to_fine_search_v2(lambda c: Recorder().measure(PLAIN, c, ()), catalog)
    assert result.best.candidate_id == direct.best.candidate_id
