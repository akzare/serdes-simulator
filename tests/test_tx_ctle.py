import numpy as np
import pytest
from scipy import signal

from serdes_sim.ctle import apply_ctle, ctle_analog, ctle_digital, ctle_peaking_db
from serdes_sim.tx import three_tap_tx


def test_three_tap_tx_normalizes_amplitude():
    taps, cursor = three_tap_tx(pre=-0.05, post=-0.10)
    assert cursor == 1
    assert np.allclose(taps, [-0.05, 0.85, -0.10])
    assert abs(np.abs(taps).sum() - 1.0) < 1e-12


def test_three_tap_tx_rejects_overdriven_taps():
    with pytest.raises(ValueError):
        three_tap_tx(pre=-0.6, post=-0.5)


def test_analog_ctle_has_unity_dc_gain_and_expected_peaking():
    b, a = ctle_analog(0.15, 0.35, 0.8)
    _, h = signal.freqs(b, a, worN=[1e-6])
    assert abs(abs(h[0]) - 1.0) < 1e-6
    # Closed form at the symbol-rate Nyquist frequency (0.5 cycles/UI).
    expected = np.sqrt(1 + (0.5 / 0.15) ** 2) / (np.sqrt(1 + (0.5 / 0.35) ** 2) * np.sqrt(1 + (0.5 / 0.8) ** 2))
    assert abs(ctle_peaking_db(0.15, 0.35, 0.8) - 20 * np.log10(expected)) < 1e-9
    assert ctle_peaking_db(0.15, 0.35, 0.8) > 4.0


def test_digital_ctle_matches_analog_response_below_nyquist():
    sps = 32
    bz, az = ctle_digital(0.15, 0.35, 0.8, sps)
    b, a = ctle_analog(0.15, 0.35, 0.8)
    for f in (0.05, 0.1, 0.25, 0.5):
        _, hd = signal.freqz(bz, az, worN=[2 * np.pi * f / sps])
        _, ha = signal.freqs(b, a, worN=[2 * np.pi * f])
        assert abs(20 * np.log10(abs(hd[0]) / abs(ha[0]))) < 0.05, f


def test_apply_ctle_preserves_dc_and_shortens_the_pulse_tail():
    from serdes_sim.channel import lossy_channel_impulse, ui_pulse_response

    sps = 16
    h = lossy_channel_impulse(12.0, sps)
    eq = apply_ctle(h, 0.15, 0.35, 0.8, sps)
    assert abs(eq.sum() - h.sum()) < 1e-3  # DC gain 1
    raw, c0 = ui_pulse_response(h, sps, 2, 10)
    boosted, c1 = ui_pulse_response(eq, sps, 2, 10)
    assert boosted[c1 + 1] < raw[c0 + 1]  # less first post-cursor ISI after the CTLE


def test_ctle_invalid_frequencies_raise():
    with pytest.raises(ValueError):
        ctle_analog(0.0, 0.3, 0.8)


def test_noise_shaping_taps_reproduce_the_folded_noise_spectrum_and_autocovariance():
    from serdes_sim.ctle import folded_noise_psd, noise_shaping_taps
    from serdes_sim.ctle_tuning import noise_autocovariance

    sps = 16
    taps = noise_shaping_taps(0.1, 0.3, 0.9, sps, n_taps=128)
    spec = np.abs(np.fft.rfft(taps, 1024)) ** 2
    assert np.allclose(spec, folded_noise_psd(0.1, 0.3, 0.9, sps), rtol=0.05, atol=1e-3)
    r_fir = np.array([np.dot(taps[: taps.size - k], taps[k:]) for k in range(5)])
    r_model = noise_autocovariance(0.1, 0.3, 0.9, sigma_in=1.0, n_lags=5, samples_per_ui=sps)
    assert np.allclose(r_fir, r_model, rtol=0.05, atol=0.01 * r_model[0])
    assert taps[0] > 0  # minimum phase: the energy starts at the first tap


def test_folded_noise_psd_is_flat_for_a_transparent_ctle_and_aliases_the_rest():
    from serdes_sim.ctle import folded_noise_psd

    # zero and pole 1 cancel; the second pole is far out -> ~transparent over the band
    flat = folded_noise_psd(0.2, 0.2000001, 2000.0, 16)
    assert np.allclose(flat, flat[0], rtol=0.02)
    assert abs(flat[0] - 1.0) < 0.05
