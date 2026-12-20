import itertools

import numpy as np
import pytest

from serdes_sim.equalizers import slice_pam4
from serdes_sim.metrics import count_bit_errors
from serdes_sim.mlse import estimate_response, mlse_pam4
from serdes_sim.signal import LEVELS, bits_to_symbols, symbols_to_levels


def _symbols(n, seed):
    rng = np.random.default_rng(seed)
    return bits_to_symbols(rng.integers(0, 2, 2 * n))


def _observe(sym, g, sigma, seed):
    lv = symbols_to_levels(sym).astype(float)
    y = np.convolve(lv, g)[: lv.size]
    return y + np.random.default_rng(seed).normal(0, sigma, y.size) if sigma else y


def test_recovers_noise_free_sequences_for_several_memories():
    for g in ([1.0], [1.0, 0.6], [1.0, 0.5, -0.3], [0.9, 0.4, 0.2, -0.1]):
        sym = _symbols(400, seed=len(g))
        decided = mlse_pam4(_observe(sym, g, 0.0, 0), g)
        # the first symbols are determined too: every state starts equally likely
        assert np.array_equal(decided[len(g) :], sym[len(g) :]), g


def test_matches_brute_force_maximum_likelihood_on_short_sequences():
    g = np.array([1.0, 0.55, -0.25])
    n = 6
    for seed in range(8):
        sym = _symbols(n, seed)
        y = _observe(sym, g, 0.8, seed)  # heavy noise so the decision is not trivial
        best_metric = np.inf
        for seq in itertools.product(range(4), repeat=n):
            lv = LEVELS[list(seq)].astype(float)
            # the detector assumes an unknown history: any starting state is allowed
            for hist in itertools.product(range(4), repeat=2):
                full = np.concatenate([LEVELS[list(hist)][::-1].astype(float), lv])
                est = np.convolve(full, g)[2 : 2 + n]
                best_metric = min(best_metric, float(np.sum((y - est) ** 2)))
        got = mlse_pam4(y, g)
        lv = LEVELS[got].astype(float)
        got_metric = min(
            float(np.sum((y - np.convolve(np.concatenate([LEVELS[list(h)][::-1].astype(float), lv]), g)[2 : 2 + n]) ** 2))
            for h in itertools.product(range(4), repeat=2)
        )
        assert abs(got_metric - best_metric) < 1e-9, seed


def test_zero_memory_equals_a_plain_slicer():
    rng = np.random.default_rng(3)
    y = rng.normal(0, 2.5, 1000)
    assert np.array_equal(mlse_pam4(y, [1.0]), slice_pam4(y))
    assert np.array_equal(mlse_pam4(0.5 * y, [0.5]), slice_pam4(y))


def test_beats_a_slicer_on_a_channel_with_isi_and_noise():
    g = np.array([1.0, 0.8])
    sym = _symbols(40_000, 5)
    y = _observe(sym, g, 0.25, 6)
    ber_slicer = count_bit_errors(sym, slice_pam4(y)) / (2 * sym.size)
    ber_mlse = count_bit_errors(sym[2:], mlse_pam4(y, g)[2:]) / (2 * (sym.size - 2))
    assert ber_slicer > 0.1
    assert ber_mlse < ber_slicer / 20


def test_estimate_response_recovers_the_true_taps():
    g = np.array([1.0, 0.45, -0.2])
    sym = _symbols(20_000, 7)
    lv = symbols_to_levels(sym).astype(float)
    est = estimate_response(_observe(sym, g, 0.05, 8), lv, memory=2)
    assert np.allclose(est, g, atol=0.01)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        mlse_pam4([0.0, 1.0], [0.0, 1.0])  # zero main cursor
    with pytest.raises(ValueError):
        mlse_pam4([0.0, 1.0], [1.0] * 6)  # too many states
    with pytest.raises(ValueError):
        mlse_pam4([0.0], [])
    with pytest.raises(ValueError):
        estimate_response([0.0] * 3, [0.0] * 3, memory=2)
