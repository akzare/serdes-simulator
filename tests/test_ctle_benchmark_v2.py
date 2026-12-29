"""Tests for the v2 candidate evaluator (ctle_benchmark_v2.py)."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import oaconvolve

from serdes_sim.adapt import ls_ffe_dfe
from serdes_sim.ctle_benchmark import CandidateEvaluation, coarse_to_fine_search
from serdes_sim.ctle_benchmark_v2 import (
    RECEIVER_PROFILES,
    TIMING_RULES,
    TRAINERS,
    CandidateEvaluationV2,
    CrosstalkImpairment,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    ReceiverProfile,
    coarse_to_fine_search_v2,
    input_noise_sigma,
    lock_sampling_phase,
    ls_train,
    run_dfe,
    sample_symbol_spaced,
)
from serdes_sim.ctle_cascade_v2 import (
    afe_analog,
    analog_response,
    candidate_response,
    ctle_v2_catalog,
    filtered_impulse,
    rectangle_pulse,
    v1_reference_candidate,
)
from serdes_sim.equalizers import decision_feedback
from serdes_sim.signal import symbols_to_levels


def _small_config(**changes):
    # Short streams and FFTs, so one evaluation takes a few milliseconds.
    config = CtleBenchmarkV2Config(
        channel_fft_size=2048,
        filter_fft_size=4096,
        adaptation_symbols=3000,
        measurement_symbols=3000,
        pulse_post=60,
        noise_taps=64,
        noise_fft_size=1024,
        trainer="ls",
    )
    return replace(config, **changes)


def _scenario(**changes):
    # A moderate channel: 16 dB loss, input noise and a little post-CTLE noise.
    scenario = CtleScenarioV2(loss_db=16.0, skin_fraction=0.5, sigma_in=0.05, sigma_post=0.005, seed=3)
    return replace(scenario, **changes)


# --------------------------------------------------------------- definitions


def test_profiles_match_the_v2_plan():
    # (pre taps, post taps, DFE taps, clock rule) of P1-P4, V2 plan section 5.1.
    assert {name: (p.ffe_pre, p.ffe_post, p.dfe_taps, p.timing) for name, p in RECEIVER_PROFILES.items()} == {
        "P1": (1, 4, 0, "mm"),
        "P2": (2, 8, 0, "mm"),
        "P3": (3, 12, 0, "mm"),
        "P4": (1, 2, 4, "bb"),
    }


@pytest.mark.parametrize("change", [dict(ffe_pre=-1), dict(ffe_post=1.5), dict(dfe_taps=True), dict(timing="cdr")])
def test_receiver_profile_rejects_invalid_values(change):
    values = dict(name="X", ffe_pre=1, ffe_post=1, dfe_taps=0, timing="mm")
    values.update(change)
    with pytest.raises(ValueError):
        ReceiverProfile(**values)


@pytest.mark.parametrize(
    "build",
    [
        lambda: CrosstalkImpairment(),  # both aggressors off
        lambda: CrosstalkImpairment(next_rms=-0.1),  # negative rms
        lambda: CrosstalkImpairment(next_rms=0.1, phase_offset_ui=1.0),  # offset must be < 1 UI
        lambda: CtleScenarioV2(20.0, 1.5, 0.05, 0.01, seed=1),  # skin share above 1
        lambda: CtleScenarioV2(20.0, 0.5, -0.05, 0.01, seed=1),  # negative noise
        lambda: CtleScenarioV2(20.0, 0.5, 0.05, 0.01, seed=True),  # boolean seed
        lambda: CtleBenchmarkV2Config(timing_resolution=40),  # not a multiple of 16
        lambda: CtleBenchmarkV2Config(trainer="rls"),  # unknown trainer
        lambda: CtleBenchmarkV2Config(filter_fft_size=2048),  # shorter than the channel
    ],
)
def test_invalid_scenarios_impairments_and_configs_are_rejected(build):
    with pytest.raises(ValueError):
        build()


def test_input_noise_sigma_gives_the_requested_rms_after_the_afe():
    sigma = input_noise_sigma(0.02, samples_per_ui=16, afe_bandwidth=0.75)
    # Filter white noise of that sigma with the AFE and measure the rms.
    rng = np.random.default_rng(2)
    noise = rng.normal(0.0, sigma, 2**18)
    afe = analog_response(*afe_analog(0.75), np.fft.fftfreq(noise.size, d=1 / 16))
    filtered = np.real(np.fft.ifft(np.fft.fft(noise) * afe))
    assert np.std(filtered) == pytest.approx(0.02, rel=0.02)
    # Without an AFE the noise is not filtered, so sigma_in is the rms itself.
    assert input_noise_sigma(0.02, 16, afe_bandwidth=None) == 0.02


# ------------------------------------------------------------ clock recovery


def test_symmetric_pulse_locks_at_its_peak_for_every_rule():
    # A symmetric pulse balances p(t - T) = p(t + T) exactly at its peak.
    t = np.arange(640) / 64
    pulse = np.exp(-0.5 * ((t - 5.0) / 0.6) ** 2)
    for rule in TIMING_RULES:
        instant, locked = lock_sampling_phase(pulse, 64, rule)
        assert locked
        assert instant == int(np.argmax(pulse))


def test_mm_and_bb_lock_points_balance_an_asymmetric_pulse():
    resolution = 64
    t = np.arange(1280) / resolution
    # Fast rise, slow exponential tail: more post-cursor than pre-cursor ISI.
    pulse = np.where(t < 5.0, np.exp(-0.5 * ((t - 5.0) / 0.5) ** 2), np.exp(-(t - 5.0) / 1.5))
    peak = int(np.argmax(pulse))
    # Largest change between two neighboring grid points: the lock tolerance.
    step = np.max(np.abs(np.diff(pulse)))
    for rule, distance in (("mm", resolution), ("bb", resolution // 2)):
        instant, locked = lock_sampling_phase(pulse, resolution, rule)
        assert locked
        # The tail pulls the lock point later than the peak, but by less than half a UI.
        assert peak < instant <= peak + resolution // 2
        # At the lock point the two compared samples are equal, within the grid step.
        assert abs(pulse[instant - distance] - pulse[instant + distance]) <= 2 * step


def test_lock_reports_failure_when_no_balance_point_is_near_the_peak():
    resolution = 64
    t = np.arange(1280) / resolution
    # A step with a very slow decay: p(t - T) < p(t + T) everywhere near the peak.
    pulse = np.where(t < 5.0, 0.0, np.exp(-(t - 5.0) / 50.0))
    instant, locked = lock_sampling_phase(pulse, resolution, "mm")
    assert not locked
    # The best compromise is still returned, within half a UI of the peak.
    assert abs(instant - int(np.argmax(pulse))) <= resolution // 2


def test_sample_symbol_spaced_takes_one_sample_per_ui_and_zero_fills():
    # pulse[k] = k + 1, so zero-filled positions are easy to tell apart.
    pulse = np.arange(1, 101, dtype=float)
    taps = sample_symbol_spaced(pulse, instant=20, resolution=10, n_pre=3, n_post=9)
    # Positions 20 + 10 * (-3..9) = -10, 0, 10, ..., 110; -10, 100 and 110 are outside.
    assert taps.tolist() == [0.0, 1.0, 11.0, 21.0, 31.0, 41.0, 51.0, 61.0, 71.0, 81.0, 91.0, 0.0, 0.0]
    # The main cursor taps[n_pre] is the sample at the instant.
    assert taps[3] == pulse[20]


# ---------------------------------------------------------- training and DFE


def test_ls_train_matches_the_reference_least_squares_trainer():
    rng = np.random.default_rng(5)
    levels = symbols_to_levels(rng.integers(0, 4, 4000)).astype(float)
    # A short pulse with pre- and post-cursors, plus noise.
    pulse = np.array([0.05, 0.2, 1.0, 0.45, 0.2, 0.1, 0.05])
    rx = np.convolve(levels, pulse)[: levels.size] + rng.normal(0, 0.05, levels.size)
    for n_fb, skip in ((0, 0), (0, 25), (3, 10)):
        fast = ls_train(rx, levels, n_pre=2, n_post=5, cursor=2, n_fb=n_fb, skip=skip)
        slow = ls_ffe_dfe(rx, levels, n_pre=2, n_post=5, cursor=2, n_fb=n_fb, skip=skip)
        # Same taps and same per-row residuals as the loop-based trainer.
        assert np.allclose(fast.ffe, slow.ffe)
        assert np.allclose(fast.fb, slow.fb)
        assert np.allclose(fast.squared_error, slow.squared_error)


def test_run_dfe_equals_the_sequential_dfe_even_with_error_bursts():
    rng = np.random.default_rng(6)
    symbols = rng.integers(0, 4, 3000)
    levels = symbols_to_levels(symbols).astype(float)
    fb = np.array([-0.5, -0.2, -0.1, -0.05])
    # FFE output = level + post-cursor ISI that the DFE cancels + strong noise,
    # so that decision errors and error propagation happen.
    isi = np.zeros(levels.size)
    for j, tap in enumerate(fb):
        isi[j + 1 :] -= tap * levels[: levels.size - j - 1]
    y = levels + isi + rng.normal(0, 0.6, levels.size)
    soft, decided = run_dfe(y, fb, symbols, scale=1.0)
    expected_decided, expected_soft = decision_feedback(y, fb, scale=1.0)
    # Bit-for-bit the same decisions and soft values as the sample-by-sample DFE.
    assert np.array_equal(decided, expected_decided)
    assert np.allclose(soft, expected_soft)
    # The comparison only means something if there were errors to propagate.
    assert np.count_nonzero(decided != symbols) > 10
    # Without feedback taps the DFE is just the slicer.
    plain_soft, plain_decided = run_dfe(y, [], symbols, scale=1.0)
    assert np.array_equal(plain_decided, decision_feedback(y, [], scale=1.0)[0])
    assert np.array_equal(plain_soft, y)


# ------------------------------------------------------------------ evaluator


def test_evaluation_is_deterministic_valid_and_locked():
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], _small_config())
    candidate = v1_reference_candidate()
    # Two independent preparations of the same scenario give identical results.
    first = evaluator.evaluate(evaluator.prepare(_scenario()), candidate)
    second = evaluator.evaluate(evaluator.prepare(_scenario()), candidate)
    assert first == second
    assert first.valid and first.timing_locked
    assert first.candidate_id == "ctle-S0-L2-M2-H2"
    # The selection score is the worst of the three eyes.
    assert first.minimum_eye_snr_db == min(first.per_eye_snr_db)
    assert np.isfinite(first.minimum_eye_snr_db)
    # The clock rule only searches within half a UI of the peak.
    assert abs(first.sampling_offset_ui) <= 0.5
    assert first.ltp is not None


@pytest.mark.parametrize("profile", sorted(RECEIVER_PROFILES))
@pytest.mark.parametrize("trainer", TRAINERS)
def test_every_profile_and_trainer_gives_a_valid_result(profile, trainer):
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES[profile], _small_config(trainer=trainer))
    scenario = _scenario(crosstalk=CrosstalkImpairment(next_rms=0.005, fext_rms=0.015))
    # A shelf candidate, so the new stage is exercised too.
    candidate = ctle_v2_catalog()[3 * 125 + 62]
    result = evaluator.evaluate(evaluator.prepare(scenario), candidate)
    assert result.valid, result.invalid_reason
    assert result.candidate_id == "ctle-S3-L2-M2-H2"


def test_crosstalk_source_has_the_requested_rms_after_the_afe():
    config = _small_config()
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], config)
    crosstalk = CrosstalkImpairment(next_rms=0.02, fext_rms=0.06)
    prepared = evaluator.prepare(_scenario(sigma_in=0.0, sigma_post=0.0, crosstalk=crosstalk))

    def afe(frequencies):
        # Receiver input: the AFE only, no shelf and no CTLE.
        return analog_response(*afe_analog(0.75), frequencies)

    rng = np.random.default_rng(9)
    for source, target in ((prepared.next_source, 0.02), (prepared.fext_source, 0.06)):
        # The aggressor's response to one symbol at 64 samples per UI.
        fine = filtered_impulse(source, afe, 16, config.filter_fft_size, lead_ui=config.lead_ui, upsample=4)
        pulse = rectangle_pulse(fine, 64)
        # A random PAM4 aggressor waveform built from that response (independent check).
        levels = symbols_to_levels(rng.integers(0, 4, 20_000)).astype(float)
        train = np.zeros(levels.size * 64)
        train[::64] = levels
        waveform = oaconvolve(train, pulse)[pulse.size : levels.size * 64]
        assert np.std(waveform) == pytest.approx(target, rel=0.03)


def test_crosstalk_reaching_the_sampler_depends_on_the_ctle():
    config = _small_config()
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], config)
    prepared = evaluator.prepare(_scenario(crosstalk=CrosstalkImpairment(next_rms=0.02)))
    energies = []
    # Strongest (L0-M0-H0) and weakest (L4-M4-H4) peaking in v1 order.
    for candidate in (ctle_v2_catalog()[0], ctle_v2_catalog()[124]):
        # The evaluator's internal steps: receiver response, then crosstalk pulses.
        response = candidate_response(candidate, evaluator._frequencies, config.afe_bandwidth)
        pulses = evaluator._crosstalk_pulses(prepared, response, instant=64 * 12)
        assert set(pulses) == {"next"}
        energies.append(np.sum(pulses["next"] ** 2))
    # Peaking amplifies the high-pass NEXT coupling, so more crosstalk gets through.
    assert energies[0] > 1.3 * energies[1]


def test_no_crosstalk_means_no_aggressor_pulses():
    config = _small_config()
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], config)
    prepared = evaluator.prepare(_scenario())
    assert prepared.next_source is None and prepared.fext_source is None
    response = candidate_response(v1_reference_candidate(), evaluator._frequencies, config.afe_bandwidth)
    assert evaluator._crosstalk_pulses(prepared, response, instant=640) == {}


def test_crosstalk_lowers_the_eye_snr_of_the_same_streams():
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P3"], _small_config())
    clean = _scenario(sigma_in=0.03)
    # Same victim and noise streams (the seed does not depend on crosstalk), plus aggressors.
    noisy = replace(clean, crosstalk=CrosstalkImpairment(next_rms=0.02, fext_rms=0.06))
    candidate = v1_reference_candidate()
    snr_clean = evaluator.evaluate(evaluator.prepare(clean), candidate).minimum_eye_snr_db
    snr_noisy = evaluator.evaluate(evaluator.prepare(noisy), candidate).minimum_eye_snr_db
    assert snr_noisy < snr_clean - 1.0


# -------------------------------------------------------------- coarse-to-fine


def _distance_scores(target):
    # Synthetic evaluator: score = minus the squared code distance to `target`.
    def evaluate(candidate):
        distance = sum((code - goal) ** 2 for code, goal in zip(candidate.indices, target))
        return CandidateEvaluationV2(candidate.candidate_id, (0.0, 0.0, 0.0), -float(distance), 0.0, 0.0, True, 0, 100)

    return evaluate


def test_coarse_to_fine_uses_27_coarse_points_on_125_and_81_on_625():
    full = coarse_to_fine_search_v2(_distance_scores((3, 1, 3, 1)), ctle_v2_catalog())
    v1_part = coarse_to_fine_search_v2(_distance_scores((0, 1, 3, 1)), ctle_v2_catalog(include_shelf=False))
    # Codes {0, 2, 4} per control: 3**4 points with the shelf, 3**3 without.
    assert full.coarse_evaluations == 81
    assert v1_part.coarse_evaluations == 27
    # One refinement around the best coarse point reaches the optimum here.
    assert full.best.candidate_id == "ctle-S3-L1-M3-H1"
    assert v1_part.best.candidate_id == "ctle-S0-L1-M3-H1"
    # Total: the coarse grid plus at most the 3**4 - 1 new neighbors.
    assert 81 < len(full.evaluations) <= 81 + 80


def test_coarse_to_fine_on_the_shelf_off_catalog_matches_v1():
    v2_catalog = ctle_v2_catalog(include_shelf=False)

    def score(low, mid, high):
        # A bumpy score with ties, so tie-breaking is exercised too.
        return -float(abs(low - 1) + abs(mid - 3) + abs(high - 1)) + 0.5 * ((low + mid) % 2)

    def evaluate_v2(candidate):
        _, low, mid, high = candidate.indices
        return CandidateEvaluationV2(candidate.candidate_id, (0.0,) * 3, score(low, mid, high), 0.0, 0.0, True, 0, 1)

    def evaluate_v1(candidate):
        return CandidateEvaluation(
            candidate.candidate_id, (0.0,) * 3, score(candidate.low.index, candidate.mid.index, candidate.high.index), 0.0
        )

    v2 = coarse_to_fine_search_v2(evaluate_v2, v2_catalog)
    v1 = coarse_to_fine_search(evaluate_v1)
    # Same measured set and the same winner, once "S0-" is removed from the v2 IDs.
    assert {e.candidate_id.replace("S0-", "") for e in v2.evaluations} == {e.candidate_id for e in v1.evaluations}
    assert v2.best.candidate_id.replace("S0-", "") == v1.best.candidate_id
    assert v2.coarse_evaluations == v1.coarse_evaluations == 27
