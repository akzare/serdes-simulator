import numpy as np
import pytest

from serdes_sim.channel import lossy_channel_impulse
from serdes_sim.ctle_tuning import SIGNAL_POWER, mmse_snr_db, noise_autocovariance, noise_power_gain, tune_ctle, wiener_mmse


def test_single_tap_mmse_matches_the_closed_form():
    # No ISI, one tap: J = P * v / (P + v) with symbol power P.
    for v in (0.01, 0.2, 1.0):
        got = wiener_mmse([1.0], 0, v, n_pre=0, n_post=0)
        assert abs(got - SIGNAL_POWER * v / (SIGNAL_POWER + v)) < 1e-12


def test_mmse_is_near_zero_without_noise_when_isi_can_be_inverted():
    assert wiener_mmse([1.0, 0.5], 0, 1e-12, n_pre=0, n_post=40) < 1e-6


def test_more_taps_never_increase_the_mmse():
    pulse = np.array([0.2, 1.0, 0.7, 0.4, 0.2])
    values = [wiener_mmse(pulse, 1, 0.05, n_pre=2, n_post=n) for n in (0, 2, 6, 12)]
    assert values == sorted(values, reverse=True)


def test_mmse_snr_conversion():
    assert abs(mmse_snr_db(SIGNAL_POWER / 100) - 20.0) < 1e-12


def test_noise_power_gain_is_below_one_for_a_low_pass_and_above_one_for_a_peaking_ctle():
    assert noise_power_gain(0.3, 0.3, 0.8, 16) < 1.0  # zero cancels pole 1: pure low-pass
    assert noise_power_gain(0.1, 0.3, 0.9, 16) > 1.0


def test_tuning_helps_a_lossy_channel_and_equalizing_ctles_compensate_most_of_the_loss():
    h = lossy_channel_impulse(18.0, 16)
    for sigma in (0.005, 0.03, 0.1):
        res = tune_ctle(h, 16, sigma_in=sigma, n_pre=3, n_post=6)
        assert res.table[0][3] == res.best_snr_db
        assert all(res.table[i][3] >= res.table[i + 1][3] for i in range(len(res.table) - 1))
        assert res.improvement_db > 1.0, sigma
    eq = tune_ctle(h, 16, 0.005, 3, 6, min_peaking_db=0.0)
    assert eq.peaking_db >= 0.0 and all(row[4] >= 0.0 for row in eq.table)
    assert eq.improvement_db > 1.0 and eq.peaking_db > 5.0


def test_min_peaking_filters_the_candidate_table():
    h = lossy_channel_impulse(18.0, 16)
    everything = tune_ctle(h, 16, 0.03, 3, 6)
    boosting = tune_ctle(h, 16, 0.03, 3, 6, min_peaking_db=6.0)
    assert len(boosting.table) < len(everything.table)
    assert all(row[4] >= 6.0 for row in boosting.table)


def test_predicted_mmse_agrees_with_a_simulated_least_squares_link():
    # The tuner's analytic MMSE must match what a trained FFE achieves in simulation, for a
    # raw channel (white noise) and for a CTLE (aliased, colored noise).
    from serdes_sim.channel import ui_pulse_response
    from serdes_sim.ctle import apply_ctle, noise_shaping_taps
    from serdes_sim.link import LinkConfig, simulate_link

    sps, sigma = 16, 0.05
    h = lossy_channel_impulse(16.0, sps)
    fz, fp1, fp2 = 0.1, 0.3, 0.9
    cases = {
        "raw": (h, None, sigma**2),
        "ctle": (apply_ctle(h, fz, fp1, fp2, sps), tuple(noise_shaping_taps(fz, fp1, fp2, sps, n_taps=96)), noise_autocovariance(fz, fp1, fp2, sigma, 8, sps)),
    }
    for name, (imp, taps, noise) in cases.items():
        pulse, cursor = ui_pulse_response(imp, sps, 3, 40, normalize=False)
        predicted = wiener_mmse(pulse, cursor, noise, n_pre=3, n_post=8)
        res = simulate_link(
            LinkConfig(pulse=pulse, cursor=cursor, noise_sigma=sigma, noise_taps=taps, ffe_pre=3, ffe_post=8,
                       n_train=120_000, n_test=1000, adaptation="ls", seed=2)
        )
        assert abs(res.squared_error.mean() / predicted - 1.0) < 0.05, (name, res.squared_error.mean(), predicted)


def test_tuning_is_deterministic_and_validates_inputs():
    h = lossy_channel_impulse(12.0, 16)
    a = tune_ctle(h, 16, 0.05, 2, 4)
    b = tune_ctle(h, 16, 0.05, 2, 4)
    assert a.best == b.best and a.best_snr_db == b.best_snr_db
    with pytest.raises(ValueError):
        tune_ctle(h, 16, -1.0)
    with pytest.raises(ValueError):
        tune_ctle(h, 16, 0.05, fz_grid=(0.9,), fp1_grid=(0.2,), fp2_grid=(0.3,))
    with pytest.raises(ValueError):
        tune_ctle(h, 16, 0.05, min_peaking_db=200.0)
    with pytest.raises(ValueError):
        wiener_mmse([1.0], 0, -1.0, 0, 0)


def test_colored_noise_mmse_is_unchanged_by_an_invertible_filter_applied_to_signal_and_noise():
    # Filter both the pulse and the (white) noise with the minimum-phase FIR [1, 0.5]. A long FFE can
    # undo it, so the achievable MMSE must equal the unfiltered white-noise value.
    pulse = np.array([0.2, 1.0, 0.6, 0.3])
    sigma2 = 0.05
    f = np.array([1.0, 0.5])
    filtered_pulse = np.convolve(pulse, f)
    r = sigma2 * np.array([f @ f, f[0] * f[1]])  # autocovariance of white noise through f
    base = wiener_mmse(pulse, 1, sigma2, n_pre=6, n_post=60)
    colored = wiener_mmse(filtered_pulse, 1, r, n_pre=6, n_post=60)
    assert abs(colored - base) / base < 0.01


def test_autocovariance_matches_the_noise_power_gain_at_lag_zero_and_decays():
    r = noise_autocovariance(0.1, 0.3, 0.9, sigma_in=0.1, n_lags=6, samples_per_ui=16)
    assert abs(r[0] - 0.1**2 * noise_power_gain(0.1, 0.3, 0.9, 16)) / r[0] < 1e-3
    assert r[0] > abs(r[1]) > 0 and np.all(np.abs(r[1:]) < r[0])
