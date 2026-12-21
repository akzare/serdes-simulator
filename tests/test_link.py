import numpy as np
import pytest
from scipy.stats import norm

from serdes_sim.channel import lossy_channel_impulse, ui_pulse_response
from serdes_sim.eye import eye_heights, soft_level_stats
from serdes_sim.link import LinkConfig, received_samples, simulate_link, simulate_prbs_link


def _cfg(pulse, cursor, sigma, **kw):
    kw.setdefault("n_train", 30_000)
    kw.setdefault("n_test", 100_000)
    return LinkConfig(pulse=np.asarray(pulse, dtype=float), cursor=cursor, noise_sigma=sigma, **kw)


def test_ideal_channel_ber_matches_pam4_gray_theory():
    # PAM4 with Gray coding, levels +/-1, +/-3, AWGN sigma: BER ~= 0.75 * Q(1 / sigma).
    for sigma in (0.5, 0.6):
        res = simulate_link(_cfg([1.0], 0, sigma, ffe_pre=1, ffe_post=1, n_test=300_000, mu=0.01, seed=3))
        theory = 0.75 * norm.sf(1.0 / sigma)
        assert 0.96 < res.ber / theory < 1.04, (sigma, res.ber, theory)


def test_estimated_slicer_scale_is_below_one_and_does_not_hurt_ber():
    # Heavy noise makes the MMSE equalizer shrink its output. Compare against slicing the
    # very same soft samples with unscaled thresholds.
    from serdes_sim.equalizers import slice_pam4
    from serdes_sim.metrics import count_bit_errors

    res = simulate_link(_cfg([1.0], 0, 1.2, ffe_pre=1, ffe_post=1, n_test=200_000, mu=0.01, seed=3))
    assert 0.8 < res.scale < 0.95
    unscaled = count_bit_errors(res.tx_symbols, slice_pam4(res.soft, 1.0))
    assert res.bit_errors < unscaled


def test_confidence_interval_brackets_the_measured_ber():
    res = simulate_link(_cfg([1.0], 0, 0.5, ffe_pre=1, ffe_post=1, seed=5))
    assert res.ci[0] <= res.ber <= res.ci[1]
    assert res.n_bits > 150_000


def test_ffe_removes_isi_that_breaks_the_unequalized_link():
    pulse = [0.15, 1.0, 0.35, 0.12]
    bare = simulate_link(_cfg(pulse, 1, 0.05, ffe_pre=0, ffe_post=0, mu=0.005))
    eq = simulate_link(_cfg(pulse, 1, 0.05, ffe_pre=2, ffe_post=8))
    assert bare.ber > 0.05
    assert eq.ber < 1e-4


def test_dfe_handles_strong_postcursors_with_one_ffe_tap():
    res = simulate_link(_cfg([1.0, 0.8, 0.4, 0.2], 0, 0.05, ffe_pre=0, ffe_post=0, dfe_taps=3))
    assert res.ber < 1e-4
    assert np.allclose(res.fb, [-0.8, -0.4, -0.2], atol=0.03)


def test_results_are_reproducible_and_depend_on_the_seed():
    cfg = dict(ffe_pre=1, ffe_post=1, n_train=5000, n_test=20_000)
    a = simulate_link(_cfg([1.0, 0.3], 0, 0.4, seed=1, **cfg))
    b = simulate_link(_cfg([1.0, 0.3], 0, 0.4, seed=1, **cfg))
    c = simulate_link(_cfg([1.0, 0.3], 0, 0.4, seed=2, **cfg))
    assert a.bit_errors == b.bit_errors and np.array_equal(a.ffe, b.ffe)
    assert not (a.bit_errors == c.bit_errors and np.array_equal(a.ffe, c.ffe))


def test_lossy_channel_end_to_end_equalization():
    taps, cursor = ui_pulse_response(lossy_channel_impulse(12.0, 16), 16, n_pre=2, n_post=40)
    bare = simulate_link(_cfg(taps, cursor, 0.1, ffe_pre=0, ffe_post=0, n_test=50_000, mu=0.005))
    eq = simulate_link(_cfg(taps, cursor, 0.1, ffe_pre=3, ffe_post=12, dfe_taps=3))
    assert bare.ber > 0.1
    assert eq.ber < 1e-3


def test_eye_estimate_opens_after_equalization():
    taps, cursor = ui_pulse_response(lossy_channel_impulse(12.0, 16), 16, n_pre=2, n_post=40)
    bare = simulate_link(_cfg(taps, cursor, 0.05, ffe_pre=0, ffe_post=0, n_test=50_000, mu=0.005))
    eq = simulate_link(_cfg(taps, cursor, 0.05, ffe_pre=3, ffe_post=12, dfe_taps=3, n_test=50_000))
    h_bare = eye_heights(*soft_level_stats(bare.soft, bare.tx_symbols)).min()
    h_eq = eye_heights(*soft_level_stats(eq.soft, eq.tx_symbols)).min()
    assert h_bare < 0 < h_eq


def test_least_squares_adaptation_is_at_least_as_good_as_nlms_on_a_hard_channel():
    taps, cursor = ui_pulse_response(lossy_channel_impulse(20.0, 16), 16, n_pre=2, n_post=40)
    base = dict(n_test=60_000, ffe_pre=3, ffe_post=12, dfe_taps=3, seed=4)
    nlms = simulate_link(_cfg(taps, cursor, 0.12, adaptation="nlms", **base))
    ls = simulate_link(_cfg(taps, cursor, 0.12, adaptation="ls", **base))
    assert ls.ber <= nlms.ber


def test_coarser_tap_quantization_raises_ber_and_high_resolution_matches_float():
    taps, cursor = ui_pulse_response(lossy_channel_impulse(20.0, 16), 16, n_pre=2, n_post=40)
    base = dict(n_test=80_000, ffe_pre=3, ffe_post=12, adaptation="ls", tap_full_scale=4.0, seed=4)
    ber = {b: simulate_link(_cfg(taps, cursor, 0.12, tap_bits=b, **base)).ber for b in (3, 4, 5, 8)}
    exact = simulate_link(_cfg(taps, cursor, 0.12, **base)).ber
    assert ber[3] > ber[4] > ber[5] >= ber[8]
    assert ber[3] > 0.1
    assert ber[8] < 0.005 and exact < 0.005


def test_quantized_taps_lie_on_the_quantizer_grid():
    from serdes_sim.fixed_point import lsb

    taps, cursor = ui_pulse_response(lossy_channel_impulse(12.0, 16), 16, n_pre=2, n_post=40)
    res = simulate_link(_cfg(taps, cursor, 0.1, ffe_pre=3, ffe_post=12, tap_bits=6, tap_full_scale=4.0, adaptation="ls"))
    step = lsb(6, 4.0)
    assert np.allclose(res.ffe / step, np.rint(res.ffe / step))


def test_mlse_receiver_matches_a_dfe_on_a_strong_postcursor_channel():
    pulse, cursor = [1.0, 0.7], 0
    base = dict(ffe_pre=0, ffe_post=0, n_test=40_000, seed=2)
    bare = simulate_link(_cfg(pulse, cursor, 0.2, **base))
    dfe = simulate_link(_cfg(pulse, cursor, 0.2, dfe_taps=1, **base))
    mlse = simulate_link(_cfg(pulse, cursor, 0.2, mlse_memory=1, **base))
    assert bare.ber > 0.1
    assert dfe.ber < 1e-3 and mlse.ber < 1e-3
    assert mlse.mlse_response is not None and abs(mlse.mlse_response[1] / mlse.mlse_response[0] - 0.7) < 0.02
    assert mlse.decided.shape == mlse.tx_symbols.shape


def test_partial_response_target_is_used_by_the_mlse_detector():
    taps, cursor = ui_pulse_response(lossy_channel_impulse(16.0, 16), 16, n_pre=2, n_post=40)
    res = simulate_link(
        _cfg(taps, cursor, 0.12, ffe_pre=3, ffe_post=12, mlse_memory=1, target=(1.0, 0.5), adaptation="ls", n_test=40_000)
    )
    assert np.allclose(res.mlse_response, [1.0, 0.5])
    assert res.ber < 1e-2


def test_invalid_receiver_options_raise():
    for kwargs in (
        dict(dfe_taps=2, mlse_memory=1),
        dict(target=(1.0, 0.5)),  # target without MLSE
        dict(mlse_memory=2, target=(1.0, 0.5)),  # wrong length
        dict(adaptation="rls"),
        dict(mlse_memory=-1),
    ):
        with pytest.raises(ValueError):
            simulate_link(_cfg([1.0], 0, 0.1, n_train=500, n_test=500, **kwargs))


def test_colored_noise_taps_change_the_noise_and_keep_runs_reproducible():
    from serdes_sim.ctle import noise_shaping_taps

    taps = noise_shaping_taps(0.1, 0.3, 0.9, 16, n_taps=32)
    cfg = dict(ffe_pre=2, ffe_post=4, n_train=5000, n_test=20_000, seed=3)
    white = simulate_link(_cfg([1.0, 0.3], 0, 0.3, **cfg))
    a = simulate_link(_cfg([1.0, 0.3], 0, 0.3, noise_taps=tuple(taps), **cfg))
    b = simulate_link(_cfg([1.0, 0.3], 0, 0.3, noise_taps=tuple(taps), **cfg))
    assert a.bit_errors == b.bit_errors and np.array_equal(a.ffe, b.ffe)
    assert a.bit_errors != white.bit_errors  # the shaped noise has different power and correlation


def test_received_samples_is_the_pulse_response_plus_seeded_noise():
    lv = np.array([3.0, -1.0, 1.0, -3.0])
    clean = received_samples(lv, [1.0, 0.5], 0.0, np.random.default_rng(0))
    assert np.allclose(clean, [3.0, 0.5, 0.5, -2.5])
    a = received_samples(lv, [1.0, 0.5], 0.2, np.random.default_rng(1))
    b = received_samples(lv, [1.0, 0.5], 0.2, np.random.default_rng(1))
    assert np.array_equal(a, b) and not np.allclose(a, clean)


def test_received_samples_adds_symbol_rate_interference():
    received = received_samples(
        [1.0, -1.0, 3.0],
        [1.0],
        0.0,
        np.random.default_rng(1),
        interference=[0.1, 0.2, 0.3],
    )

    assert np.allclose(received, [1.1, -0.8, 3.3])


def test_prbs_link_reports_exact_checked_bits_and_known_alignment():
    result = simulate_prbs_link(
        _cfg([1.0], 0, 0.0, ffe_pre=0, ffe_post=0, n_train=512, n_test=1000),
        order=7,
        train_seed=1,
        test_seed=2,
        warmup_symbols=128,
    )

    assert result.prbs_order == 7
    assert result.prbs_train_seed == 1
    assert result.prbs_test_seed == 2
    assert result.warmup_symbols == 128
    assert result.n_bits == 2000
    assert result.bit_errors == 0
    assert result.symbol_error_runs == ()


def test_prbs_link_rejects_reused_training_and_test_seed():
    with pytest.raises(ValueError, match="seeds must differ"):
        simulate_prbs_link(
            _cfg([1.0], 0, 0.0, ffe_pre=0, ffe_post=0, n_train=512, n_test=1000),
            order=7,
            train_seed=1,
            test_seed=1,
        )


def test_symbol_rate_aggressor_is_reproducible_in_the_link():
    cfg = _cfg(
        [1.0],
        0,
        0.0,
        ffe_pre=0,
        ffe_post=0,
        n_train=2000,
        n_test=5000,
        aggressor_coupling=(0.08, 0.04),
        aggressor_seed=9,
    )

    first = simulate_link(cfg)
    second = simulate_link(cfg)

    assert first.bit_errors == second.bit_errors
    assert np.array_equal(first.ffe, second.ffe)
