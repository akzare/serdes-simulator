import numpy as np
import pytest

from serdes_sim.adapt import decision_delay, estimate_scale, lms_ffe_dfe, wiener_ffe
from serdes_sim.signal import bits_to_symbols, symbols_to_levels


def _data(pulse, n=60_000, sigma=0.0, seed=0):
    rng = np.random.default_rng(seed)
    lv = symbols_to_levels(bits_to_symbols(rng.integers(0, 2, 2 * n))).astype(float)
    rx = np.convolve(lv, pulse)[:n]
    if sigma:
        rx = rx + rng.normal(0, sigma, n)
    return rx, lv


def test_decision_delay_is_cursor_plus_precursor_taps():
    assert decision_delay(cursor=1, n_pre=2) == 3
    assert decision_delay(cursor=0, n_pre=0) == 0


def test_ffe_converges_and_output_is_aligned_with_transmitted_levels():
    pulse = np.array([0.15, 1.0, 0.35, 0.12])
    rx, lv = _data(pulse)
    res = lms_ffe_dfe(rx, lv, n_pre=2, n_post=8, cursor=1, mu=0.02)
    assert res.squared_error[-5000:].mean() < 1e-3
    assert res.squared_error[:200].mean() > 10 * res.squared_error[-5000:].mean()


def test_nlms_matches_wiener_solution():
    pulse = np.array([0.15, 1.0, 0.35, 0.12])
    rx, lv = _data(pulse, sigma=0.05)
    wiener = wiener_ffe(rx, lv, n_pre=2, n_post=8, cursor=1)
    nlms = lms_ffe_dfe(rx, lv, n_pre=2, n_post=8, cursor=1, mu=0.01).ffe
    assert np.max(np.abs(wiener - nlms)) < 0.02


def test_dfe_taps_converge_to_minus_the_postcursors():
    pulse = np.array([1.0, 0.8, 0.4, 0.2])
    rx, lv = _data(pulse, sigma=0.02)
    res = lms_ffe_dfe(rx, lv, n_pre=0, n_post=0, cursor=0, n_fb=3, mu=0.02)
    assert abs(res.ffe[0] - 1.0) < 0.02
    assert np.allclose(res.fb, [-0.8, -0.4, -0.2], atol=0.02)


def test_smaller_step_size_gives_lower_steady_state_error_with_noise():
    pulse = np.array([0.15, 1.0, 0.35, 0.12])
    rx, lv = _data(pulse, sigma=0.1)
    big = lms_ffe_dfe(rx, lv, 2, 8, 1, mu=0.5).squared_error[-10_000:].mean()
    small = lms_ffe_dfe(rx, lv, 2, 8, 1, mu=0.01).squared_error[-10_000:].mean()
    assert small < big


def test_estimate_scale_is_one_for_noise_free_perfect_equalization():
    pulse = np.array([1.0, 0.5])
    rx, lv = _data(pulse, n=20_000)
    res = lms_ffe_dfe(rx, lv, 0, 0, 0, n_fb=1, mu=0.05)
    scale = estimate_scale(rx, lv, res.ffe, res.fb, cursor=0, n_pre=0, skip=2000)
    assert abs(scale - 1.0) < 0.01


def test_estimate_scale_is_below_one_with_noise():
    rx, lv = _data(np.array([1.0]), n=40_000, sigma=0.5)
    res = lms_ffe_dfe(rx, lv, 1, 1, 0, mu=0.01)
    scale = estimate_scale(rx, lv, res.ffe, res.fb, cursor=0, n_pre=1, skip=4000)
    assert 0.9 < scale < 1.0


def test_invalid_arguments_raise():
    rx, lv = _data(np.array([1.0]), n=100)
    with pytest.raises(ValueError):
        lms_ffe_dfe(rx, lv, 1, 1, 0, mu=0.0)
    with pytest.raises(ValueError):
        lms_ffe_dfe(rx, lv, 1, 1, 0, mu=2.0)
    with pytest.raises(ValueError):
        lms_ffe_dfe(rx, lv, -1, 1, 0)


def test_least_squares_recovers_exact_taps_without_noise():
    from serdes_sim.adapt import ls_ffe_dfe

    pulse = np.array([1.0, 0.8, 0.4, 0.2])
    rx, lv = _data(pulse, n=5000)
    res = ls_ffe_dfe(rx, lv, n_pre=0, n_post=0, cursor=0, n_fb=3)
    assert np.allclose(res.ffe, [1.0], atol=1e-9)
    assert np.allclose(res.fb, [-0.8, -0.4, -0.2], atol=1e-9)
    assert res.squared_error.max() < 1e-18


def test_nlms_approaches_the_least_squares_solution():
    from serdes_sim.adapt import ls_ffe_dfe

    pulse = np.array([0.15, 1.0, 0.35, 0.12])
    rx, lv = _data(pulse, sigma=0.05)
    ls = ls_ffe_dfe(rx, lv, 2, 8, 1, skip=2000).ffe
    nlms = lms_ffe_dfe(rx, lv, 2, 8, 1, mu=0.01).ffe
    assert np.max(np.abs(ls - nlms)) < 0.02


def test_target_response_trains_the_ffe_to_a_partial_response():
    from serdes_sim.adapt import ls_ffe_dfe

    pulse = np.array([0.1, 1.0, 0.6, 0.3, 0.15])
    rx, lv = _data(pulse, n=30_000)
    target = [1.0, 0.5]
    res = ls_ffe_dfe(rx, lv, 2, 8, 1, target=target, skip=500)
    cascade = np.convolve(pulse, res.ffe)  # main cursor sits at 1 + 2
    centre = 1 + 2
    assert abs(cascade[centre] - 1.0) < 0.05
    assert abs(cascade[centre + 1] - 0.5) < 0.05
    assert np.abs(np.delete(cascade, [centre, centre + 1])).max() < 0.05


def test_target_with_dfe_is_rejected():
    from serdes_sim.adapt import ls_ffe_dfe

    rx, lv = _data(np.array([1.0, 0.5]), n=500)
    with pytest.raises(ValueError):
        lms_ffe_dfe(rx, lv, 0, 0, 0, n_fb=1, target=[1.0, 0.5])
    with pytest.raises(ValueError):
        ls_ffe_dfe(rx, lv, 0, 0, 0, n_fb=1, target=[1.0, 0.5])
    with pytest.raises(ValueError):
        ls_ffe_dfe(rx[:5], lv[:5], 2, 8, 0)  # not enough samples
