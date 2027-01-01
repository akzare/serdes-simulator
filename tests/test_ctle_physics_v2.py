"""Tests for the Stage 2 physics selector (ctle_physics_v2.py).

Each step is checked on its own against an exact or independent answer:
the acquisition layout by counting, the pulse fit on noise-free synthetic
records (exact recovery), the RLM estimate and the noise split on records
with known values, the transfer and lock on the evaluator's own pulses, and
the figure of merit against a least-squares equalizer trained and measured
on long simulated streams. The end-to-end test runs the selector on a small
catalog against its oracle.
"""

from dataclasses import replace

import numpy as np
import pytest

from serdes_sim import ctle_physics_v2 as physics
from serdes_sim.adapt import decision_delay, estimate_scale
from serdes_sim.equalizers import ffe_output
from serdes_sim.ctle_benchmark_v2 import (
    RECEIVER_PROFILES,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    TransmitterImpairment,
    lock_sampling_phase,
    ls_train,
    run_dfe,
    sample_symbol_spaced,
)
from serdes_sim.ctle_cascade_v2 import candidate_response, ctle_v2_catalog, EXTENDED_STAGE_CODES
from serdes_sim.eye import electrical_eye_snr_db, soft_level_stats
from serdes_sim.signal import LEVELS

# The evaluator settings the Stage 2 diagnostics use.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# The default selector settings.
SETTINGS = physics.SelectorSettings()
# The full 1715-candidate catalog and a lookup by ID.
FULL_CATALOG = ctle_v2_catalog(CONFIG.shelf_zero, extra_codes=EXTENDED_STAGE_CODES)
BY_ID = {candidate.candidate_id: candidate for candidate in FULL_CATALOG}
# A small catalog for fast tests: shelf 0 or 2 and stage codes -2, 2 or 4. It holds A, B and C.
SMALL_CATALOG = tuple(
    candidate
    for candidate in FULL_CATALOG
    if candidate.indices[0] in (0, 2) and all(code in (-2, 2, 4) for code in candidate.indices[1:])
)


def _toy_pulse(n_taps=205, cursor=4):
    """A smooth pulse: rising pre-cursors, a cursor of 1 and an exponential tail, in level units."""
    taps = np.arange(n_taps) - cursor
    pulse = np.where(taps < 0, 0.2 * np.exp(taps / 1.5), np.exp(-np.maximum(taps, 0) / 6.0))
    return pulse / pulse[cursor]


def _synthetic_acquisition(pulses, levels, noise_std=0.0, seed=0, settings=SETTINGS):
    """A ReferenceAcquisition whose every setting sees its own pulse (dict name -> pulse) plus white noise."""
    symbols = physics.reference_pattern(settings, CONFIG)
    rows = physics.acquisition_rows(settings, CONFIG)
    sent = levels[symbols]
    rng = np.random.default_rng(seed)
    samples = {}
    for name, pulse in pulses.items():
        # Received stream: the sent levels through the pulse, plus noise; keep the recorded rows.
        stream = np.convolve(sent, pulse)[: symbols.size] + noise_std * rng.standard_normal(symbols.size)
        samples[name] = stream[rows[name]]
    return physics.ReferenceAcquisition(
        settings=physics.reference_settings(settings, CONFIG.timing_resolution),
        symbols=symbols,
        samples=samples,
        rows=rows,
        acquisition_symbols=physics.acquisition_symbols(settings),
        aggressor_phase_steps=0,
    )


# ----------------------------------------------------------------- settings
@pytest.mark.parametrize(
    "changes",
    [
        {"segments_per_setting": True},  # bool is not an integer
        {"segment_symbols": 0},  # empty segments
        {"settle_symbols": -1},  # negative settle
        {"pattern_order": 12},  # no PRBS12 taps
        {"pattern_seed": 0},  # the all-zero LFSR state
        {"noise_lags": physics.MODEL_LAGS + 1},  # more lags than the model keeps
        {"transfer_fft_size": 1023},  # odd FFT
        {"tail_time_constants_ui": (5.0, float("nan"))},  # NaN time constant
        {"tail_time_constants_ui": (5.0, 5.0)},  # equal (collinear) time constants
        {"noise_reference_ids": ()},  # no noise reference
        {"noise_reference_ids": (physics.REFERENCE_A_ID,)},  # A cannot be its own noise reference
        {"noise_sources": ("input", "input")},  # repeated source
        {"noise_sources": ("thermal",)},  # unknown source
        {"half_ui_reference": 1},  # the A/2 switch must be a bool
        {"half_ui_reference": "no"},  # a string is not a bool
    ],
)
def test_settings_reject_bad_values(changes):
    # Every invalid setting fails with a clear ValueError at construction.
    with pytest.raises(ValueError):
        replace(SETTINGS, **changes)


def test_settings_are_hashable_and_store_tuples():
    # Lists become tuples, so the settings can key the catalog-model cache.
    settings = physics.SelectorSettings(tail_time_constants_ui=[5, 20], noise_sources=["input", "post"])
    assert settings.tail_time_constants_ui == (5.0, 20.0)
    assert settings.noise_sources == ("input", "post")
    assert hash(settings) == hash(physics.SelectorSettings(tail_time_constants_ui=(5.0, 20.0), noise_sources=("input", "post")))


# -------------------------------------------------------------- acquisition
def test_reference_settings_order_and_phases():
    # A, A half a UI later, then the noise references at their locks.
    items = physics.reference_settings(SETTINGS, 64)
    assert [item.name for item in items] == ["A", "A/2", "B", "C"]
    assert [item.candidate_id for item in items] == [
        physics.REFERENCE_A_ID,
        physics.REFERENCE_A_ID,
        physics.REFERENCE_B_ID,
        physics.REFERENCE_C_ID,
    ]
    assert [item.phase_steps for item in items] == [0, 32, 0, 0]


def test_baud_rate_settings_leave_out_a_half():
    # Without the half-UI reference, the rounds visit A, B and C only, and the cost counts three visits.
    settings = physics.SelectorSettings(half_ui_reference=False)
    items = physics.reference_settings(settings, 64)
    assert [item.name for item in items] == ["A", "B", "C"]
    assert [item.phase_steps for item in items] == [0, 0, 0]
    assert physics.acquisition_symbols(settings) == 4 * 3 * (100 + 1000)
    rows = physics.acquisition_rows(settings, CONFIG)
    assert set(rows) == {"A", "B", "C"}
    # The gate's equal split of about 17,600 symbols: 1,366 recorded per visit.
    assert physics.acquisition_symbols(replace(settings, segment_symbols=1366)) == 17_592
    # The default keeps A/2, as in Stage 2.
    assert SETTINGS.half_ui_reference is True
    assert physics.acquisition_symbols(SETTINGS) == 17_600


def test_acquisition_rows_interleave_without_overlap():
    # Every setting records segments_per_setting segments of segment_symbols samples.
    settings = physics.SelectorSettings(segments_per_setting=3, segment_symbols=50, settle_symbols=7)
    rows = physics.acquisition_rows(settings, CONFIG)
    assert all(index.size == 3 * 50 for index in rows.values())
    # No sample is recorded twice, and the first one has a full pulse window of history.
    everything = np.concatenate(list(rows.values()))
    assert np.unique(everything).size == everything.size
    assert everything.min() == physics.pulse_taps(CONFIG) - 1 + 7
    # Round robin: within a round, A comes before A/2, B and C.
    starts = {name: index[0] for name, index in rows.items()}
    assert starts["A"] < starts["A/2"] < starts["B"] < starts["C"]
    # The stream ends with the last recorded sample; the cost counts settles and segments.
    assert everything.max() == physics.pulse_taps(CONFIG) - 1 + physics.acquisition_symbols(settings) - 1
    assert physics.acquisition_symbols(settings) == 3 * 4 * (7 + 50)


def test_reference_pattern_is_long_enough_and_deterministic():
    # The pattern covers history plus acquisition, and repeats exactly for the same settings.
    pattern = physics.reference_pattern(SETTINGS, CONFIG)
    assert pattern.size == physics.pulse_taps(CONFIG) - 1 + physics.acquisition_symbols(SETTINGS)
    assert set(np.unique(pattern)) <= {0, 1, 2, 3}
    np.testing.assert_array_equal(pattern, physics.reference_pattern(SETTINGS, CONFIG))


# ---------------------------------------------------------------- pulse fit
def test_autocorrelation_matches_direct_sums():
    # r[l] = sum_n x[n] x[n + l], one row at a time or all rows at once.
    rng = np.random.default_rng(3)
    values = rng.standard_normal((3, 20))
    lags = physics.autocorrelation(values, 5)
    for row in range(3):
        for lag in range(5):
            assert lags[row, lag] == pytest.approx(np.dot(values[row, : 20 - lag], values[row, lag:]))
    # Lags beyond the sequence are zero.
    assert np.all(physics.autocorrelation(np.ones(3), 6)[3:] == 0)


def test_fit_pulse_recovers_a_pulse_in_its_model_exactly():
    # A pulse with free taps to +40 UI and a tail that is one of the basis exponentials.
    explicit = CONFIG.pulse_pre + 1 + SETTINGS.explicit_post_ui
    pulse = _toy_pulse()
    tail = np.arange(explicit, pulse.size) - (explicit - 1)
    pulse[explicit:] = 0.01 * np.exp(-tail / 20.0)
    acquisition = _synthetic_acquisition({"A": pulse}, LEVELS.astype(float), noise_std=0.0)
    fit = physics.fit_pulse(acquisition.samples["A"], acquisition.rows["A"], LEVELS[acquisition.symbols].astype(float), CONFIG, SETTINGS)
    # Noise-free records inside the model: exact pulse and a zero residual.
    np.testing.assert_allclose(fit.pulse, pulse, atol=1e-9)
    assert np.all(np.abs(fit.residual_lags) < 1e-15)
    # Explicit taps plus one amplitude per time constant.
    assert fit.parameters == explicit + len(SETTINGS.tail_time_constants_ui)


def test_fit_pulse_residual_measures_white_noise():
    # White noise of std 0.05: residual lag 0 near 0.0025 and the other lags near 0.
    pulse = _toy_pulse()
    acquisition = _synthetic_acquisition({"A": pulse}, LEVELS.astype(float), noise_std=0.05, seed=11)
    fit = physics.fit_pulse(acquisition.samples["A"], acquisition.rows["A"], LEVELS[acquisition.symbols].astype(float), CONFIG, SETTINGS)
    assert fit.residual_lags[0] == pytest.approx(0.0025, rel=0.08)
    assert np.all(np.abs(fit.residual_lags[1:]) < 0.0003)
    # With noise the pulse is still close (a few times 0.05 / sqrt(4000) per tap).
    assert np.max(np.abs(fit.pulse[:45] - pulse[:45])) < 0.01


def test_estimate_rlm_recovers_the_inner_levels():
    # Records sent with RLM 0.94 at A, B and C (A/2 is ignored by the estimate).
    rlm = 0.94
    pulse = _toy_pulse()
    pulses = {"A": pulse, "A/2": 0.5 * pulse, "B": 0.9 * pulse, "C": 1.1 * pulse}
    acquisition = _synthetic_acquisition(pulses, physics.rlm_levels(rlm), noise_std=0.02, seed=5)
    assert physics.estimate_rlm(acquisition, CONFIG, SETTINGS) == pytest.approx(rlm, abs=2e-3)


# ------------------------------------------------------- transfer and timing
def _true_fine_pulse(candidate, evaluator, prepared):
    """The evaluator's fine pulse of one candidate (nominal corner)."""
    response = candidate_response(candidate, evaluator._frequencies, CONFIG.afe_bandwidth)
    return evaluator._symbol_response(prepared.channel_impulse, response)


@pytest.fixture(scope="module")
def channel_20db():
    """A 20 dB channel without noise, and its evaluator."""
    scenario = CtleScenarioV2(loss_db=20.0, skin_fraction=0.5, sigma_in=0.0, sigma_post=0.0, seed=1)
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], CONFIG)
    return evaluator, evaluator.prepare(scenario)


@pytest.mark.parametrize("rule", ["mm", "bb"])
def test_transfer_and_lock_reproduce_the_true_pulses(channel_20db, rule):
    # True A pulses at the lock and half a UI later, moved to every small-catalog candidate.
    evaluator, prepared = channel_20db
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    fine_a = _true_fine_pulse(BY_ID[physics.REFERENCE_A_ID], evaluator, prepared)
    instant, _ = lock_sampling_phase(fine_a, 64, rule)
    phase0 = physics.PulseFit(sample_symbol_spaced(fine_a, instant, 64, 4, 200), np.zeros(4), None, 0, 0)
    half = physics.PulseFit(sample_symbol_spaced(fine_a, instant + 32, 64, 4, 200), np.zeros(4), None, 0, 0)
    spectra = physics.transfer_spectra(physics.reference_spectrum(phase0, half, SETTINGS.transfer_fft_size), model)
    instants, offsets, locked = physics.lock_candidates(spectra, rule, 64)
    pulses = physics.sample_spectra(spectra, instants, 4, 205)
    for row, candidate in enumerate(SMALL_CATALOG):
        fine = _true_fine_pulse(candidate, evaluator, prepared)
        true_instant, true_locked = lock_sampling_phase(fine, 64, rule)
        truth = sample_symbol_spaced(fine, true_instant, 64, 4, 200)
        # Both find a lock. The reported offset (lock minus peak) agrees within two
        # fine steps: the lock and the peak of the rebuilt pulse may each move one step.
        assert locked[row] == true_locked
        true_offset = (true_instant - int(np.argmax(fine))) / 64
        assert abs(offsets[row] - true_offset) <= 2 / 64 + 1e-12
        # The transferred pulse matches to a small fraction of the cursor energy
        # (measured: at most 4e-4 on this catalog).
        assert np.sum((pulses[row] - truth) ** 2) / truth[4] ** 2 < 2e-3


def test_catalog_model_shapes_and_references():
    # One row per candidate, the reference rows where the IDs are, positive noise power.
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    ids = [candidate.candidate_id for candidate in SMALL_CATALOG]
    assert model.candidate_ids == tuple(ids)
    assert ids[model.reference_index] == physics.REFERENCE_A_ID
    assert [ids[row] for row in model.noise_reference_indices] == [physics.REFERENCE_B_ID, physics.REFERENCE_C_ID]
    assert model.input_lags.shape == model.hf_lags.shape == model.crosstalk_lags.shape == (len(ids), physics.MODEL_LAGS)
    assert np.all(model.input_lags[:, 0] > 0) and np.all(model.crosstalk_lags[:, 0] > 0)
    # The reference's own ratio is exactly 1.
    np.testing.assert_allclose(model.transfer_ratios[model.reference_index], 1.0)
    # A catalog without the references is rejected.
    with pytest.raises(ValueError):
        physics.build_catalog_model(SMALL_CATALOG[:3], CONFIG, SETTINGS)


# -------------------------------------------------------------- noise split
def test_split_noise_recovers_known_variances():
    # Residual lags built exactly from known variances at A, B and C.
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    truth = {"input": 0.004, "crosstalk": 0.0008, "hf": 0.0015, "post": 0.0002, "tx": 0.003}
    pulse = _toy_pulse()
    fits = {}
    for row in (model.reference_index, *model.noise_reference_indices):
        dummy = physics.PulseFit(pulse * (1 + 0.1 * row / len(SMALL_CATALOG)), np.zeros(4), None, 0, 0)
        lags = sum(value * physics.noise_shapes(source, row, dummy, model, 4) for source, value in truth.items())
        fits[row] = physics.PulseFit(dummy.pulse, lags, None, 0, 0)
    split = physics.split_noise(fits, model, SETTINGS)
    for source, value in truth.items():
        assert split.variance(source) == pytest.approx(value, rel=1e-6, abs=1e-12)
    assert split.condition_number > 1 and split.relative_residual < 1e-9


def test_noise_split_validation_and_lookup():
    # One variance per source; negative or NaN variances are rejected; absent sources read as 0.
    with pytest.raises(ValueError):
        physics.NoiseSplit(("input",), (0.1, 0.2), 1.0, 0.0)
    with pytest.raises(ValueError):
        physics.NoiseSplit(("input",), (-0.1,), 1.0, 0.0)
    split = physics.NoiseSplit(("input", "post"), (0.1, 0.2), 3.0, 0.0)
    assert split.variance("post") == 0.2 and split.variance("hf") == 0.0


# ---------------------------------------------------------- figure of merit
def _measured_snr(pulse, noise_filter, profile, levels, tx_std, n_symbols=60_000, seed=7):
    """Eye SNR of a least-squares FFE/DFE trained and measured on simulated streams (the evaluator's steps)."""
    rng = np.random.default_rng(seed)
    cursor = 4

    def stream(n):
        # Random symbols, the sent levels with TX noise, then the channel pulse and colored noise.
        symbols = rng.integers(0, 4, n)
        sent = levels[symbols] + tx_std * rng.standard_normal(n)
        noise = np.convolve(rng.standard_normal(n + noise_filter.size - 1), noise_filter, mode="valid")
        return symbols, np.convolve(sent, pulse)[:n] + noise

    train_symbols, train_rx = stream(n_symbols)
    test_symbols, test_rx = stream(n_symbols)
    settle = pulse.size + 20
    nominal = LEVELS[train_symbols].astype(float)
    trained = ls_train(train_rx, nominal, profile.ffe_pre, profile.ffe_post, cursor, n_fb=profile.dfe_taps, skip=settle)
    scale = estimate_scale(train_rx, nominal, trained.ffe, trained.fb, cursor, profile.ffe_pre, skip=settle)
    delay = decision_delay(cursor, profile.ffe_pre)
    aligned = ffe_output(test_rx, trained.ffe)[delay:]
    soft, _ = run_dfe(aligned, trained.fb, test_symbols[: aligned.size], scale)
    means, stds = soft_level_stats(soft[settle:], test_symbols[: aligned.size][settle:])
    return float(np.min(electrical_eye_snr_db(means, stds)))


@pytest.mark.parametrize("profile_name", ["P1", "P4"])
def test_figure_of_merit_matches_a_trained_equalizer(profile_name):
    # A lossy pulse, colored noise, RLM 0.95 and TX noise: the closed form against simulation.
    profile = RECEIVER_PROFILES[profile_name]
    pulse = _toy_pulse()
    noise_filter = np.array([0.03, -0.012, 0.004])
    levels = physics.rlm_levels(0.95)
    tx_std = 0.05
    noise_lags = physics.autocorrelation(noise_filter, physics.MODEL_LAGS)[None, :]
    predicted = physics.predicted_eye_snr_db(pulse[None, :], noise_lags, levels, tx_std**2, profile, 4)[0]
    measured = _measured_snr(pulse, noise_filter, profile, levels, tx_std)
    # Without decision errors the DFE's feedback is ideal, so the two agree to the estimate's noise.
    assert predicted == pytest.approx(measured, abs=0.12)


def test_figure_of_merit_jitter_lowers_the_snr_and_needs_slopes():
    # Jitter adds noise, more on the outer levels; without slopes it is ignored.
    profile = RECEIVER_PROFILES["P1"]
    pulse = _toy_pulse()[None, :]
    slopes = np.gradient(pulse, axis=1)
    noise = np.zeros((1, physics.MODEL_LAGS))
    noise[0, 0] = 0.001
    levels = LEVELS.astype(float)
    clean = physics.predicted_eye_snr_db(pulse, noise, levels, 0.0, profile, 4)[0]
    jittery = physics.predicted_eye_snr_db(pulse, noise, levels, 0.0, profile, 4, slopes, 0.02**2)
    assert jittery[0] < clean
    assert physics.predicted_eye_snr_db(pulse, noise, levels, 0.0, profile, 4, None, 0.02**2)[0] == clean


def test_figure_of_merit_rejects_short_noise_lags():
    # The noise lags must cover every FFE tap.
    with pytest.raises(ValueError):
        physics.predicted_eye_snr_db(_toy_pulse()[None, :], np.ones((1, 2)), LEVELS.astype(float), 0.0, RECEIVER_PROFILES["P3"], 4)


# ---------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def stressed_scenario():
    """A 20 dB channel with every Stage 1b noise term, no crosstalk (fast)."""
    return CtleScenarioV2(
        loss_db=20.0,
        skin_fraction=0.5,
        sigma_in=0.04,
        sigma_post=0.01,
        seed=3,
        transmitter=TransmitterImpairment(rlm=0.96, snr_db=31.0),
        sigma_hf=0.02,
        jitter_rms_ui=0.01,
    )


def test_simulate_acquisition_is_deterministic(stressed_scenario):
    # Same scenario, same records; another seed, other noise.
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], CONFIG)
    prepared = evaluator.prepare(stressed_scenario)
    first = physics.simulate_acquisition(evaluator, prepared, BY_ID, "mm", SETTINGS)
    second = physics.simulate_acquisition(evaluator, prepared, BY_ID, "mm", SETTINGS)
    for name in first.samples:
        np.testing.assert_array_equal(first.samples[name], second.samples[name])
        assert first.samples[name].size == SETTINGS.segments_per_setting * SETTINGS.segment_symbols
    other = physics.simulate_acquisition(
        evaluator, evaluator.prepare(replace(stressed_scenario, seed=4)), BY_ID, "mm", SETTINGS
    )
    assert not np.array_equal(first.samples["A"], other.samples["A"])


@pytest.mark.parametrize("profile_name", ["P1", "P4"])
def test_selector_tracks_its_oracle(stressed_scenario, profile_name):
    # On the small catalog the selector's choice is near the oracle's best, and RLM is found.
    profile = RECEIVER_PROFILES[profile_name]
    evaluator = CtleV2Evaluator(profile, CONFIG)
    prepared = evaluator.prepare(stressed_scenario)
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    acquisition = physics.simulate_acquisition(evaluator, prepared, BY_ID, profile.timing, SETTINGS)
    prediction = physics.run_selector(acquisition, model, profile, CONFIG, SETTINGS)
    oracle = physics.oracle_prediction(physics.oracle_inputs(evaluator, prepared, SMALL_CATALOG, profile.timing), profile, CONFIG)
    # Regret against the oracle, the bias of the prediction, and the RLM estimate.
    assert oracle.max() - oracle[prediction.chosen_index] < 0.1
    assert abs(np.mean(prediction.predicted_db - oracle)) < 0.3
    assert prediction.rlm == pytest.approx(0.96, abs=0.01)
    # Every predicted lock was found, and the noise references fit their transferred pulses
    # (measured misfit: at most 3e-4 of the cursor energy).
    assert prediction.timing_locked.all()
    assert all(value < 2e-3 for value in prediction.transfer_misfit.values())
    assert prediction.acquisition_symbols == physics.acquisition_symbols(SETTINGS)


def test_run_selector_rejects_mismatched_references(stressed_scenario):
    # An acquisition made with other noise references cannot be used with this model.
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], CONFIG)
    prepared = evaluator.prepare(stressed_scenario)
    three = physics.SelectorSettings(noise_reference_ids=(physics.REFERENCE_B_ID,))
    acquisition = physics.simulate_acquisition(evaluator, prepared, BY_ID, "mm", three)
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    with pytest.raises(ValueError):
        physics.run_selector(acquisition, model, RECEIVER_PROFILES["P1"], CONFIG, SETTINGS)


def test_run_selector_needs_the_half_ui_record():
    # The Stage 2 selector builds the T/2 pulse from A/2, so a baud-rate acquisition is refused.
    settings = physics.SelectorSettings(half_ui_reference=False)
    pulse = _toy_pulse()
    acquisition = _synthetic_acquisition({"A": pulse, "B": pulse, "C": pulse}, LEVELS.astype(float), 0.01, settings=settings)
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, settings)
    with pytest.raises(ValueError, match="A/2"):
        physics.run_selector(acquisition, model, RECEIVER_PROFILES["P1"], CONFIG, settings)


def test_operation_count_adds_up():
    # Every step counts positive operations; the total is the one-time part plus n times the per-candidate part.
    counts = physics.operation_count(625, RECEIVER_PROFILES["P3"], CONFIG, SETTINGS)
    once = sum(value for key, value in counts.items() if key.startswith("once_"))
    per = sum(value for key, value in counts.items() if key.startswith("per_candidate_"))
    assert all(value > 0 for value in counts.values())
    assert counts["total"] == once + 625 * per
    # Without A/2, one setting fewer is fitted.
    baud_rate = physics.operation_count(625, RECEIVER_PROFILES["P3"], CONFIG, replace(SETTINGS, half_ui_reference=False))
    assert baud_rate["once_pulse_fits"] < counts["once_pulse_fits"]
