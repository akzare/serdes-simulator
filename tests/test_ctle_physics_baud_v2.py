"""Tests for the baud-rate physics of the Stage 5 ML gate (ctle_physics_baud_v2.py).

Each building block is checked against an independent answer: the transfer
matrix against an FFT convolution and against the evaluator's own true
pulses (this fixes the sign and the unit of the lock offset), the prior's
precision against the inverse of its covariance, the prior builder on two
links, and the joint fit on noise-free truth, where it must find the true
lock offsets and beat the A-only interpolation. The end-to-end test runs the
selector on a small catalog against its oracle.
"""

from dataclasses import replace

import numpy as np
import pytest

from serdes_sim import ctle_physics_baud_v2 as baud
from serdes_sim import ctle_physics_v2 as physics
from serdes_sim.ctle_benchmark_v2 import (
    RECEIVER_PROFILES,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    TransmitterImpairment,
)
from serdes_sim.ctle_cascade_v2 import EXTENDED_STAGE_CODES, ctle_v2_catalog

# The evaluator settings of the Stage 2 and Stage 5 diagnostics.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
# The gate's baud-rate settings: A, B and C only, 1,366 recorded symbols per visit (17,592 in all).
SETTINGS = physics.SelectorSettings(half_ui_reference=False, segment_symbols=1366)
# The full 1715-candidate catalog and a lookup by ID.
FULL_CATALOG = ctle_v2_catalog(CONFIG.shelf_zero, extra_codes=EXTENDED_STAGE_CODES)
BY_ID = {candidate.candidate_id: candidate for candidate in FULL_CATALOG}
# A small catalog for fast tests: shelf 0 or 2 and stage codes -2, 2 or 4. It holds A, B and C.
SMALL_CATALOG = tuple(
    candidate
    for candidate in FULL_CATALOG
    if candidate.indices[0] in (0, 2) and all(code in (-2, 2, 4) for code in candidate.indices[1:])
)
# Sizes of the pulse window: 205 UI taps, 410 T/2 samples, 45 explicit taps, cursor at T/2 position 8.
TAPS = physics.pulse_taps(CONFIG)
WINDOW = 2 * TAPS
ROWS = baud.explicit_taps(CONFIG, SETTINGS)
CURSOR = 2 * CONFIG.pulse_pre


@pytest.fixture(scope="module")
def channel_20db():
    """A 20 dB channel without noise, its evaluator and its prepared scenario."""
    scenario = CtleScenarioV2(loss_db=20.0, skin_fraction=0.5, sigma_in=0.0, sigma_post=0.0, seed=1)
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], CONFIG)
    return evaluator, evaluator.prepare(scenario)


@pytest.fixture(scope="module")
def two_link_prior():
    """A prior from the first two prior links (the gate uses 64)."""
    return baud.build_prior(CONFIG, BY_ID, SETTINGS, baud.prior_links(CONFIG, count=2))


def _truth_prior(truth, scale=1.0):
    """A prior made from one link's own truth: its spectrum, its offsets (one fine step spread), its misfit."""
    normalized = truth.half_spaced / truth.half_spaced[CURSOR]
    spectrum = np.abs(np.fft.rfft(normalized, SETTINGS.transfer_fft_size)) ** 2
    spectrum = np.maximum(spectrum, baud.SPECTRUM_FLOOR * spectrum.max())
    step = baud.fine_step(CONFIG.timing_resolution)
    names = [item.name for item in baud.noise_reference_items(SETTINGS, CONFIG.timing_resolution)]
    # A model error of 1e-8 per tap (relative to the cursor squared), so every data tap has a variance.
    rule_prior = baud.RulePrior("mm", spectrum, scale, tuple(truth.offsets[name] for name in names), (step,) * len(names), (1e-8,) * len(names))
    return baud.BaudRatePrior(
        reference_ids=(SETTINGS.reference_id, *SETTINGS.noise_reference_ids),
        fft_size=SETTINGS.transfer_fft_size,
        rules={"mm": rule_prior},
        link_ids=("truth",),
    )


def _truth_fits(truth, pulse_a):
    """Pulse fits that hold the true pulses, with a tiny residual noise (1e-12) and 10,000 records."""
    fits = {physics.SETTING_A: physics.PulseFit(pulse_a, np.array([1e-12, 0, 0, 0]), None, 48, 10_000)}
    for name, pulse in truth.pulses.items():
        fits[name] = physics.PulseFit(pulse, np.array([1e-12, 0, 0, 0]), None, 48, 10_000)
    return fits


# --------------------------------------------------------- building blocks
def test_transfer_matrix_matches_an_fft_convolution():
    # S @ x must equal the filtered, shifted T/2 pulse read every second sample (an FFT path).
    rng = np.random.default_rng(5)
    x = rng.standard_normal(WINDOW)
    ratios = baud.reference_ratios(BY_ID, SETTINGS, CONFIG.timing_resolution)
    size = SETTINGS.transfer_fft_size
    for offset in (0.0, 0.37, -1.25):
        matrix = baud.transfer_matrix(ratios[physics.SETTING_B], offset, ROWS, WINDOW, size)
        # The same filter as a product of spectra, with the delay as a phase ramp and no Nyquist bin.
        response = ratios[physics.SETTING_B] * np.exp(2j * np.pi * np.arange(size // 2 + 1) * offset / size)
        response[-1] = 0.0
        expected = np.fft.irfft(np.fft.rfft(x, size) * response, size)[2 * np.arange(ROWS)]
        np.testing.assert_allclose(matrix @ x, expected, atol=1e-12)


@pytest.mark.parametrize("rule", ["mm", "bb"])
def test_transfer_matrix_moves_the_true_pulse_of_a_to_b_and_c(channel_20db, rule):
    # A's true T/2 pulse, filtered by H_r/H_A and read at the true lock offset, is the true pulse of B (and C).
    evaluator, prepared = channel_20db
    truth = baud.reference_truth(evaluator, prepared, BY_ID, SETTINGS, rule)
    ratios = baud.reference_ratios(BY_ID, SETTINGS, CONFIG.timing_resolution)
    cursor = truth.half_spaced[CURSOR]
    step = baud.fine_step(CONFIG.timing_resolution)
    for name, pulse in truth.pulses.items():
        offset = truth.offsets[name]
        # The true offset is a whole number of lock steps.
        assert offset / step == pytest.approx(round(offset / step), abs=1e-9)
        matrix = baud.transfer_matrix(ratios[name], offset, ROWS, WINDOW, SETTINGS.transfer_fft_size)
        misfit = np.sum((pulse[:ROWS] - matrix @ truth.half_spaced) ** 2) / cursor**2
        # Small at the true offset, the T/2 transfer's model error (measured: 4e-6 to 4e-5)...
        assert misfit < 2e-3
        # ... and much larger four lock steps (1/16 UI) away: the offset's sign and unit are right.
        for wrong in (offset - 4 * step, offset + 4 * step):
            shifted = baud.transfer_matrix(ratios[name], wrong, ROWS, WINDOW, SETTINGS.transfer_fft_size)
            assert np.sum((pulse[:ROWS] - shifted @ truth.half_spaced) ** 2) / cursor**2 > 10 * misfit


def test_pulse_precision_is_the_inverse_covariance():
    # On the whole period, the circulant precision times the circulant covariance is the identity.
    size = 16
    spectrum = 1.0 + np.cos(np.linspace(0, np.pi, size // 2 + 1)) ** 2
    precision = baud.pulse_precision(spectrum, size, size)
    covariance_column = np.fft.irfft(spectrum, size)
    covariance = covariance_column[np.subtract.outer(np.arange(size), np.arange(size)) % size]
    np.testing.assert_allclose(precision @ covariance, np.eye(size), atol=1e-12)
    # It is symmetric, and a window is its leading block.
    np.testing.assert_allclose(precision, precision.T, atol=1e-14)
    np.testing.assert_array_equal(baud.pulse_precision(spectrum, size, 6), precision[:6, :6])


def test_half_spaced_pulse_interleaves():
    # UI samples at even positions, half-UI samples at odd ones.
    np.testing.assert_array_equal(baud.half_spaced_pulse(np.array([1.0, 2.0]), np.array([10.0, 20.0])), [1, 10, 2, 20])


def test_fit_noise_variance_uses_the_fit_and_the_levels():
    # Residual variance over (records x mean level power): 0.5 / (1000 x 5).
    fit = physics.PulseFit(np.zeros(3), np.array([0.5, 0.1]), None, 3, 1000)
    assert baud.fit_noise_variance(fit, np.array([-3.0, -1.0, 1.0, 3.0])) == pytest.approx(0.5 / 5000)


# ------------------------------------------------------------------ priors
def test_prior_links_are_new_scenarios():
    # New IDs and seeds (9101, 9102, ...), apart from the validation family's seeds (2028-2059).
    links = baud.prior_links(CONFIG, count=3)
    assert [item.scenario_id for item in links] == ["prior-01", "prior-02", "prior-03"]
    assert [item.scenario.seed for item in links] == [9101, 9102, 9103]
    assert all(item.family == "continuous" for item in links)


def test_build_prior_from_two_links(two_link_prior):
    # Both rules, positive floored spectra, a positive scale, offsets on the lock grid and small model errors.
    prior = two_link_prior
    assert prior.reference_ids == (physics.REFERENCE_A_ID, physics.REFERENCE_B_ID, physics.REFERENCE_C_ID)
    assert prior.link_ids == ("prior-01", "prior-02")
    step = baud.fine_step(CONFIG.timing_resolution)
    for rule in baud.PRIOR_RULES:
        rule_prior = prior.rule(rule)
        assert rule_prior.spectrum.size == SETTINGS.transfer_fft_size // 2 + 1
        assert rule_prior.spectrum.min() >= baud.SPECTRUM_FLOOR * rule_prior.spectrum.max() * (1 - 1e-12)
        assert rule_prior.scale > 0
        assert all(spread >= step for spread in rule_prior.offset_std)
        assert all(0 <= error < 2e-3 for error in rule_prior.model_error)
    # Deterministic: the same links give the same prior.
    again = baud.build_prior(CONFIG, BY_ID, SETTINGS, baud.prior_links(CONFIG, count=2))
    np.testing.assert_array_equal(again.rule("mm").spectrum, prior.rule("mm").spectrum)
    assert again.rule("bb").offset_mean == prior.rule("bb").offset_mean


def test_build_prior_needs_baud_rate_settings_and_links():
    # Settings with A/2, or no link at all, are refused.
    with pytest.raises(ValueError):
        baud.build_prior(CONFIG, BY_ID, physics.SelectorSettings(), baud.prior_links(CONFIG, count=1))
    with pytest.raises(ValueError):
        baud.build_prior(CONFIG, BY_ID, SETTINGS, ())


def test_prior_summary_and_json(two_link_prior):
    # The summary gives offsets in UI (half the T/2 value); the JSON adds the spectra.
    summary = two_link_prior.summary()
    rule_prior = two_link_prior.rule("mm")
    assert summary["rules"]["mm"]["offset_mean_ui"] == [value / 2 for value in rule_prior.offset_mean]
    content = two_link_prior.to_json()
    assert len(content["rules"]["bb"]["spectrum"]) == SETTINGS.transfer_fft_size // 2 + 1
    assert content["link_ids"] == ["prior-01", "prior-02"]


@pytest.mark.parametrize(
    "changes",
    [
        {"rule": "peak"},  # no receiver profile uses it
        {"spectrum": np.array([1.0, 0.0, 1.0])},  # a zero has no inverse
        {"scale": 0.0},  # the scale must be positive
        {"scale": True},  # bool is not a number here
        {"offset_std": (0.0, 0.1)},  # a zero spread
        {"offset_mean": (0.0,)},  # one value for two references
        {"model_error": (-1.0, 0.0)},  # a negative variance
        {"offset_mean": (float("nan"), 0.0)},  # NaN
    ],
)
def test_rule_prior_rejects_bad_values(changes):
    # Every invalid value fails with a clear ValueError at construction.
    good = {"rule": "mm", "spectrum": np.ones(5), "scale": 1.0, "offset_mean": (0.0, 0.0), "offset_std": (0.1, 0.1), "model_error": (0.0, 0.0)}
    good.update(changes)
    with pytest.raises(ValueError):
        baud.RulePrior(**good)


def test_baud_rate_prior_rejects_a_spectrum_of_the_wrong_size():
    # Eight-point FFT: five bins; a three-bin spectrum does not fit.
    rule_prior = baud.RulePrior("mm", np.ones(3), 1.0, (0.0, 0.0), (0.1, 0.1), (0.0, 0.0))
    with pytest.raises(ValueError):
        baud.BaudRatePrior(("A", "B", "C"), 8, {"mm": rule_prior}, ())
    with pytest.raises(ValueError):
        baud.BaudRatePrior(("A", "B", "C"), 4, {"bb": rule_prior}, ())  # stored under another rule


# --------------------------------------------------------------- joint fit
def test_a_only_with_a_white_prior_gives_zero_half_samples():
    # A white prior links no sample to another, so its interpolation of the half-UI samples is zero.
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    rule_prior = baud.RulePrior("mm", np.ones(SETTINGS.transfer_fft_size // 2 + 1), 1.0, (0.0, 0.0), (0.1, 0.1), (0.0, 0.0))
    prior = baud.BaudRatePrior((SETTINGS.reference_id, *SETTINGS.noise_reference_ids), SETTINGS.transfer_fft_size, {"mm": rule_prior}, ())
    pulse = np.zeros(TAPS)
    pulse[CONFIG.pulse_pre] = 1.0
    fits = {physics.SETTING_A: physics.PulseFit(pulse, np.array([1e-4, 0, 0, 0]), None, 48, 1000)}
    estimate = baud.estimate_half_samples(fits, np.array([-3.0, -1, 1, 3]), model, SETTINGS, CONFIG, prior, "mm", baud.METHOD_A_ONLY)
    np.testing.assert_allclose(estimate.half_samples, 0.0, atol=1e-12)
    assert estimate.method == baud.METHOD_A_ONLY and estimate.evaluations == 0


def test_joint_fit_finds_the_true_offsets_and_beats_a_only(channel_20db):
    # On noise-free truth, with a prior made from the same link, the joint fit finds the true lock
    # offsets and completes the T/2 pulse far better than the A-only interpolation.
    evaluator, prepared = channel_20db
    truth = baud.reference_truth(evaluator, prepared, BY_ID, SETTINGS, "mm")
    prior = _truth_prior(truth)
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    fits = _truth_fits(truth, truth.half_spaced[0::2])
    levels = np.array([-3.0, -1.0, 1.0, 3.0])
    joint = baud.estimate_half_samples(fits, levels, model, SETTINGS, CONFIG, prior, "mm", baud.METHOD_JOINT)
    a_only = baud.estimate_half_samples(fits, levels, model, SETTINGS, CONFIG, prior, "mm", baud.METHOD_A_ONLY)
    for name, offset in truth.offsets.items():
        assert joint.offsets[name] == pytest.approx(offset, abs=1e-12)
    # Squared error over the cursor squared (measured: joint 6e-5, A-only 1.5e-2).
    joint_error = baud.half_sample_error(joint.half_samples, truth, CONFIG)
    a_only_error = baud.half_sample_error(a_only.half_samples, truth, CONFIG)
    assert joint_error < 0.1 * a_only_error
    # The search visited the coarse grid and the 9 x 9 fine grid.
    assert joint.evaluations >= 81


def test_joint_fit_refuses_a_data_tap_without_variance(channel_20db):
    # With no fit noise and no model error, a data tap would get an infinite weight.
    evaluator, prepared = channel_20db
    truth = baud.reference_truth(evaluator, prepared, BY_ID, SETTINGS, "mm")
    prior = _truth_prior(truth)
    rule_prior = replace(prior.rule("mm"), model_error=(0.0, 0.0))
    prior = replace(prior, rules={"mm": rule_prior})
    fits = _truth_fits(truth, truth.half_spaced[0::2])
    fits = {name: replace(fit, residual_lags=np.zeros(4)) for name, fit in fits.items()}
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    with pytest.raises(ValueError):
        baud.estimate_half_samples(fits, np.array([-3.0, -1, 1, 3]), model, SETTINGS, CONFIG, prior, "mm")


# ---------------------------------------------------------------- selector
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


@pytest.mark.parametrize("profile_name", ["P1", "P4"])
def test_baud_rate_selector_tracks_its_oracle(stressed_scenario, two_link_prior, profile_name):
    # On the small catalog the baud-rate choice is near the oracle's best, and RLM is found.
    profile = RECEIVER_PROFILES[profile_name]
    evaluator = CtleV2Evaluator(profile, CONFIG)
    prepared = evaluator.prepare(stressed_scenario)
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    acquisition = physics.simulate_acquisition(evaluator, prepared, BY_ID, profile.timing, SETTINGS)
    # The acquisition records A, B and C only: 4 rounds x 3 visits x (100 + 1,366) symbols.
    assert [item.name for item in acquisition.settings] == ["A", "B", "C"]
    assert acquisition.acquisition_symbols == 17_592
    result = baud.run_baud_rate_selector(acquisition, model, profile, CONFIG, SETTINGS, two_link_prior)
    oracle = physics.oracle_prediction(physics.oracle_inputs(evaluator, prepared, SMALL_CATALOG, profile.timing), profile, CONFIG)
    prediction = result.prediction
    # Regret against the oracle (measured: 0.000 dB for P1 and P4; A-only: 0.000 and 0.169 dB).
    assert oracle.max() - oracle[prediction.chosen_index] < 0.1
    assert prediction.rlm == pytest.approx(0.96, abs=0.01)
    assert prediction.timing_locked.all()
    # The fitted offsets are within two lock steps of the truth (measured: exact).
    truth = baud.reference_truth(evaluator, prepared, BY_ID, SETTINGS, profile.timing)
    step = baud.fine_step(CONFIG.timing_resolution)
    for name, offset in truth.offsets.items():
        assert abs(result.estimate.offsets[name] - offset) <= 2 * step + 1e-12


def test_baud_rate_selector_rejects_mismatched_inputs(stressed_scenario, two_link_prior):
    # Settings with A/2, a prior of another FFT size, or an unknown method are refused.
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], CONFIG)
    prepared = evaluator.prepare(stressed_scenario)
    model = physics.build_catalog_model(SMALL_CATALOG, CONFIG, SETTINGS)
    acquisition = physics.simulate_acquisition(evaluator, prepared, BY_ID, "mm", SETTINGS)
    profile = RECEIVER_PROFILES["P1"]
    with pytest.raises(ValueError):
        baud.run_baud_rate_selector(acquisition, model, profile, CONFIG, physics.SelectorSettings(), two_link_prior)
    with pytest.raises(ValueError):
        baud.run_baud_rate_selector(acquisition, model, profile, CONFIG, replace(SETTINGS, transfer_fft_size=2048), two_link_prior)
    with pytest.raises(ValueError):
        baud.run_baud_rate_selector(acquisition, model, profile, CONFIG, SETTINGS, two_link_prior, method="three-setting")
