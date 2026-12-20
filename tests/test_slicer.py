from pathlib import Path

import numpy as np
import pytest

from serdes_sim.equalizers import slice_pam4
from serdes_sim.metrics import count_bit_errors
from serdes_sim.signal import LEVELS, bits_to_symbols
from serdes_sim.slicer import (
    adaptive_slicer,
    estimate_levels_kmeans,
    estimate_levels_peaks,
    estimate_levels_top_bins,
    fine_tune_levels,
    slicer_snr_db,
    soft_slice,
    windowed_thresholds,
)

GOLDEN = Path(__file__).parent / "data" / "legacy_slicer_golden.npz"


def _symbols(n, seed):
    rng = np.random.default_rng(seed)
    return rng, bits_to_symbols(rng.integers(0, 2, 2 * n))


# ---- equivalence with the original notebooks (stored outputs of the ORIGINAL code) -------------


def test_ports_reproduce_the_stored_outputs_of_the_original_notebook_code():
    g = np.load(GOLDEN)
    x = g["x"]
    assert np.allclose(windowed_thresholds(x, 20, 0.3), g["windowed"], atol=1e-10)

    legacy = adaptive_slicer(x, alpha=0.05, rule="legacy")
    assert np.array_equal(legacy.decisions, g["adaptive_decisions"])
    assert np.allclose(legacy.thresholds, g["adaptive_thresholds"], atol=1e-12)

    levels, thresholds = estimate_levels_top_bins(x, num_bins=60)
    assert np.allclose(levels, g["hist_levels"]) and np.allclose(thresholds, g["hist_thresholds"])
    decisions, err, decided = soft_slice(x, thresholds, levels)
    assert np.array_equal(decisions, g["soft_decisions"])
    assert np.allclose(err, g["soft_error"]) and np.allclose(decided, g["soft_levels"])

    tuned_levels, tuned_thresholds = fine_tune_levels(x, thresholds, levels)
    assert np.allclose(tuned_levels, g["tuned_levels"]) and np.allclose(tuned_thresholds, g["tuned_thresholds"])
    d2, e2, dec2 = soft_slice(x, tuned_thresholds, tuned_levels)
    assert abs(slicer_snr_db(dec2, e2) - float(g["tuned_snr_db"])) < 1e-9


# ---- windowed thresholds ----------------------------------------------------------------------


def _naive_windowed(x, window, alpha):
    mu_g, sd_g = x.mean(), x.std()
    low, mid, high = mu_g - sd_g, mu_g, mu_g + sd_g
    out = np.zeros((x.size, 3))
    for i in range(x.size):
        w = x[max(0, i - window) : i + 1]
        mu, sd = (w.mean(), w.std()) if w.size > 1 else (mu_g, sd_g)
        low = alpha * (mu - sd) + (1 - alpha) * low
        mid = alpha * mu + (1 - alpha) * mid
        high = alpha * (mu + sd) + (1 - alpha) * high
        out[i] = (low, mid, high)
    return out


def test_windowed_thresholds_match_a_naive_loop():
    rng = np.random.default_rng(0)
    for window, alpha in ((1, 0.5), (5, 0.3), (20, 0.1), (60, 1.0)):
        x = rng.normal(0, 2, 400) + rng.choice([-3, 3], 400)
        assert np.allclose(windowed_thresholds(x, window, alpha), _naive_windowed(x, window, alpha), atol=1e-9), (window, alpha)


def test_windowed_thresholds_of_a_constant_signal_are_that_constant():
    out = windowed_thresholds(np.full(50, 1.7), window=10, alpha=0.3)
    assert np.allclose(out, 1.7)


# ---- adaptive slicer ------------------------------------------------------------------------


def test_adaptive_slicer_tracks_gain_and_offset_that_break_fixed_thresholds():
    rng, sym = _symbols(60_000, 1)
    x = 0.8 * LEVELS[sym] + 0.5 + rng.normal(0, 0.2, sym.size)
    fixed = count_bit_errors(sym, slice_pam4(x))
    res = adaptive_slicer(x, alpha=0.01, rule="equal_q", track_estimates=True)
    adaptive = count_bit_errors(sym[2000:], res.decisions[2000:])
    assert fixed > 20 * max(adaptive, 1)
    assert adaptive < 100
    assert np.allclose(res.levels[-1], 0.8 * np.array([-3, -1, 1, 3]) + 0.5, atol=0.05)


def test_adaptive_slicer_beats_fixed_thresholds_under_drift_and_has_a_step_size_tradeoff():
    n = 120_000
    rng, sym = _symbols(n, 2)
    t = np.arange(n)
    x = (0.92 - 0.1 * t / n) * LEVELS[sym] + 0.5 * np.sin(2 * np.pi * t / 20_000) + rng.normal(0, 0.25, n)
    err = lambda d: count_bit_errors(sym[2000:], d[2000:])  # noqa: E731
    fixed = err(slice_pam4(x))
    slow, good, fast = (err(adaptive_slicer(x, alpha=a).decisions) for a in (0.0005, 0.01, 0.3))
    assert good < fixed / 20
    assert good < slow and good < fast  # too slow lags the drift, too fast follows the noise


def test_noise_free_input_converges_to_midpoint_thresholds_with_zero_spread():
    rng, sym = _symbols(5000, 3)
    x = 1.1 * LEVELS[sym] - 0.2
    res = adaptive_slicer(x, alpha=0.05, rule="equal_q", track_estimates=True)
    assert np.array_equal(res.decisions[500:], sym[500:])
    assert np.allclose(res.thresholds[-1], 1.1 * np.array([-2, 0, 2]) - 0.2, atol=1e-6)
    assert np.all(res.sigmas[-1] < 1e-6)


def test_threshold_rules_follow_their_definitions_for_unequal_spreads():
    rng, sym = _symbols(40_000, 4)
    sig = np.array([0.12, 0.2, 0.3, 0.5])[sym]
    x = LEVELS[sym] + rng.normal(0, 1, sym.size) * sig
    results = {r: adaptive_slicer(x, alpha=0.005, rule=r, track_estimates=True) for r in ("midpoint", "equal_q", "legacy")}
    for rule, res in results.items():
        m, s, thr = res.levels[-1], res.sigmas[-1], res.thresholds[-1]
        for j in range(3):
            mid = 0.5 * (m[j] + m[j + 1])
            if rule == "midpoint":
                assert abs(thr[j] - mid) < 1e-12
            elif rule == "equal_q":
                assert abs((thr[j] - m[j]) / s[j] - (m[j + 1] - thr[j]) / s[j + 1]) < 1e-9  # equal Q-function arguments
            else:
                assert thr[j] >= mid - 1e-12  # the original correction is never negative ...
                assert thr[j] - mid < 0.02  # ... and is tiny
    # equal_q moves the threshold towards the quieter level (here the lower one of each pair)
    assert np.all(results["equal_q"].thresholds[-1] < results["midpoint"].thresholds[-1] + 1e-12)
    # and halves the errors compared with the midpoint rule
    errs = {r: count_bit_errors(sym[3000:], res.decisions[3000:]) for r, res in results.items()}
    assert errs["equal_q"] < 0.7 * errs["midpoint"]
    assert abs(errs["legacy"] - errs["midpoint"]) < 0.15 * errs["midpoint"]


def test_adaptive_slicer_validation_and_determinism():
    x = np.array([0.1, 2.9, -3.1, 1.2] * 20)
    a, b = adaptive_slicer(x), adaptive_slicer(x)
    assert np.array_equal(a.decisions, b.decisions) and a.levels is None
    for kwargs in (dict(rule="max"), dict(alpha=0.0), dict(alpha=1.5), dict(initial_thresholds=(0, 1)), dict(initial_levels=(1, 2, 3))):
        with pytest.raises(ValueError):
            adaptive_slicer(x, **kwargs)
    with pytest.raises(ValueError):
        adaptive_slicer(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        windowed_thresholds(np.array([]))
    with pytest.raises(ValueError):
        windowed_thresholds(x, window=0)


# ---- block level estimation -------------------------------------------------------------------


def test_robust_level_estimators_recover_gain_and_offset_and_the_original_method_is_fragile():
    true = 0.9 * LEVELS + 0.2
    for sigma in (0.05, 0.15, 0.3):
        rng, sym = _symbols(10_000, 4)
        x = 0.9 * LEVELS[sym] + 0.2 + rng.normal(0, sigma, sym.size)
        for fn, tol in ((estimate_levels_kmeans, 0.02), (estimate_levels_peaks, 0.05)):
            levels, thresholds = fn(x)
            assert np.allclose(levels, true, atol=tol), (fn.__name__, sigma)
            assert np.allclose(thresholds, 0.5 * (levels[:-1] + levels[1:]))
    # same data as sigma = 0.15 above: four tallest bins land in too few lobes
    rng, sym = _symbols(10_000, 4)
    x = 0.9 * LEVELS[sym] + 0.2 + rng.normal(0, 0.15, sym.size)
    assert np.abs(estimate_levels_top_bins(x)[0] - true).max() > 1.0


def test_level_estimators_fall_back_to_the_default_levels_with_too_few_samples():
    few = np.linspace(-3, 3, 50)
    for fn in (estimate_levels_top_bins, estimate_levels_peaks, estimate_levels_kmeans):
        levels, thresholds = fn(few)
        assert np.allclose(levels, [-3, -1, 1, 3]) and np.allclose(thresholds, [-2, 0, 2])


# ---- soft slicing, fine tuning and SNR ------------------------------------------------------------


def test_soft_slice_fine_tune_and_snr_have_known_values():
    levels = np.array([-3.0, -1.0, 1.0, 3.0])
    thr = np.array([-2.0, 0.0, 2.0])
    sym = np.tile(np.arange(4), 250)
    x = levels[sym] + 0.2  # a pure offset of 0.2 on every level
    decisions, err, decided = soft_slice(x, thr, levels)
    assert np.array_equal(decisions, sym) and np.allclose(err, 0.2) and np.allclose(decided, levels[sym])
    tuned, tuned_thr = fine_tune_levels(x, thr, levels)
    assert np.allclose(tuned, levels + 0.2) and np.allclose(tuned_thr, thr + 0.2)
    # rms of the decided levels is sqrt(5); rms error is 0.1 -> 20 log10(sqrt(5) / 0.1)
    alt = levels[sym] + np.where(np.arange(sym.size) % 2 == 0, 0.1, -0.1)
    d, e, dec = soft_slice(alt, thr, levels)
    assert abs(slicer_snr_db(dec, e) - 20 * np.log10(np.sqrt(5) / 0.1)) < 1e-9
    with pytest.raises(ValueError):
        soft_slice(x, thr[:2], levels)
