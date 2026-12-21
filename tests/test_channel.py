import numpy as np
import pytest

from serdes_sim.channel import (
    add_delayed_echo,
    cascade,
    lossy_channel_impulse,
    lossy_channel_magnitude,
    minimum_phase_impulse,
    ui_pulse_response,
)

SPS = 16
N_FFT = 4096


def _db(x):
    return 20 * np.log10(x)


def test_magnitude_hits_requested_loss_at_nyquist_and_unity_at_dc():
    f = np.array([0.0, 0.5])
    for loss in (6.0, 12.0, 20.0):
        for skin in (0.0, 0.5, 1.0):
            mag = lossy_channel_magnitude(f, loss, skin)
            assert mag[0] == 1.0
            assert abs(_db(mag[1]) + loss) < 1e-9, (loss, skin)


def test_loss_shape_follows_skin_fraction():
    # Pure dielectric-like loss is linear in f; pure skin-effect loss goes as sqrt(f).
    loss = 12.0
    linear = lossy_channel_magnitude([0.25], loss, skin_fraction=0.0)[0]
    assert abs(_db(linear) + loss / 2) < 1e-9
    skin = lossy_channel_magnitude([0.125], loss, skin_fraction=1.0)[0]
    assert abs(_db(skin) + loss / 2) < 1e-9


def test_minimum_phase_impulse_reproduces_target_magnitude():
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SPS)
    target = lossy_channel_magnitude(freqs, 12.0)
    h = minimum_phase_impulse(target, N_FFT)
    got = np.abs(np.fft.rfft(h))
    assert np.allclose(got, target, rtol=1e-3, atol=1e-6)
    assert abs(h.sum() - 1.0) < 1e-6  # DC gain


def test_impulse_is_real_causal_like_and_front_loaded():
    h = lossy_channel_impulse(12.0, SPS, N_FFT)
    assert np.isrealobj(h)
    assert int(np.argmax(h)) < 4 * SPS  # peak within the first 4 UI
    energy = np.cumsum(h**2)
    assert energy[8 * SPS] / energy[-1] > 0.95  # minimum phase: energy arrives early


def test_more_loss_gives_larger_postcursors():
    posts = []
    for loss in (4.0, 8.0, 12.0, 16.0):
        taps, cursor = ui_pulse_response(lossy_channel_impulse(loss, SPS, N_FFT), SPS, 2, 10)
        assert abs(taps[cursor] - 1.0) < 1e-12
        posts.append(taps[cursor + 1])
    assert posts == sorted(posts)
    assert posts[0] > 0


def test_pulse_response_of_delta_is_single_main_cursor():
    taps, cursor = ui_pulse_response([1.0], 4, n_pre=2, n_post=3)
    assert cursor == 2
    assert np.allclose(taps, [0, 0, 1, 0, 0, 0])


def test_pulse_response_pads_missing_precursors_with_zeros():
    h = lossy_channel_impulse(8.0, SPS, N_FFT)
    taps, cursor = ui_pulse_response(h, SPS, n_pre=40, n_post=5)
    assert taps.size == 46 and cursor == 40
    assert np.all(taps[:20] == 0.0)


def test_cascade_convolves_and_adds_cursors():
    taps, cursor = cascade([0.1, 0.8, 0.1], 1, [1.0, 0.5], 0)
    assert np.allclose(taps, np.convolve([0.1, 0.8, 0.1], [1.0, 0.5]))
    assert cursor == 1


def test_delayed_echo_adds_scaled_copy_at_the_declared_ui_delay():
    response = add_delayed_echo([1.0, 0.5], rho=-0.1, delay_ui=2, samples_per_ui=4)

    assert response.size == 10
    assert np.allclose(response[:2], [1.0, 0.5])
    assert np.allclose(response[8:], [-0.1, -0.05])
    assert np.all(response[2:8] == 0.0)


def test_delayed_echo_rejects_invalid_settings():
    with pytest.raises(ValueError):
        add_delayed_echo([1.0], rho=1.0, delay_ui=2, samples_per_ui=4)
    with pytest.raises(ValueError):
        add_delayed_echo([1.0], rho=0.1, delay_ui=0, samples_per_ui=4)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        lossy_channel_magnitude([0.1], -1.0)
    with pytest.raises(ValueError):
        lossy_channel_magnitude([0.1], 5.0, skin_fraction=1.5)
    with pytest.raises(ValueError):
        minimum_phase_impulse(np.ones(10), 16)  # wrong length
    with pytest.raises(ValueError):
        minimum_phase_impulse(np.zeros(9), 16)  # non-positive magnitude
    with pytest.raises(ValueError):
        ui_pulse_response([1.0], 0)


def test_unnormalized_main_cursor_is_the_response_to_a_unit_symbol():
    # A flat, lossless channel (unit impulse) must give a main cursor of exactly 1.
    taps, cursor = ui_pulse_response([1.0], 4, n_pre=1, n_post=2, normalize=False)
    assert taps[cursor] == 1.0
    # A channel whose samples sum to 0.5 (DC gain 0.5, short pulse) scales it accordingly.
    taps, cursor = ui_pulse_response([0.5], 4, n_pre=0, n_post=1, normalize=False)
    assert taps[cursor] == 0.5


def test_isi_ratio_vs_phase_has_one_value_per_phase_and_a_unique_best_phase():
    from serdes_sim.channel import isi_ratio_vs_phase

    h = lossy_channel_impulse(12.0, SPS, N_FFT)
    ratios = isi_ratio_vs_phase(h, SPS, n_pre=2, n_post=30)
    assert ratios.shape == (SPS,)
    assert np.all(np.isfinite(ratios))
    assert ratios.min() < ratios.max()


def test_min_isi_phase_is_never_worse_than_the_peak_phase():
    from serdes_sim.channel import isi_ratio_vs_phase

    h = lossy_channel_impulse(16.0, SPS, N_FFT)
    best = ui_pulse_response(h, SPS, 2, 30, phase="min_isi")[0]
    peak = ui_pulse_response(h, SPS, 2, 30, phase="peak")[0]
    isi = lambda t: (np.abs(t).sum() - 1.0)  # taps are normalized to a unit main cursor
    assert isi(best) <= isi(peak) + 1e-9
    ratios = isi_ratio_vs_phase(h, SPS, 2, 30)
    assert abs(isi(best) - ratios.min()) < 1e-9


def test_integer_phase_and_invalid_phase():
    h = lossy_channel_impulse(8.0, SPS, N_FFT)
    a, _ = ui_pulse_response(h, SPS, 2, 10, phase=3)
    b, _ = ui_pulse_response(h, SPS, 2, 10, phase=4)
    assert not np.allclose(a, b)
    for bad in (-1, SPS, "best", 1.5):
        with pytest.raises(ValueError):
            ui_pulse_response(h, SPS, 2, 10, phase=bad)
