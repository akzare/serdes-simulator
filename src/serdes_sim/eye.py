"""Statistical eye estimates from equalized soft samples."""

from __future__ import annotations

import numpy as np

from .signal import LEVELS


def soft_level_stats(soft, tx_symbols):
    """Mean and standard deviation of the soft samples for each transmitted level.

    Returns (means, stds), each an array of 4 values ordered -3, -1, +1, +3.
    """
    soft = np.asarray(soft, dtype=float)
    sym = np.asarray(tx_symbols)
    if soft.shape != sym.shape:
        raise ValueError("soft and tx_symbols must have the same shape")
    means = np.empty(4)
    stds = np.empty(4)
    for i in range(4):
        sel = soft[sym == i]
        if sel.size < 2:
            raise ValueError(f"need at least 2 samples of level {int(LEVELS[i])}")
        means[i] = sel.mean()
        stds[i] = sel.std(ddof=1)
    return means, stds


def eye_heights(means, stds, n_sigma: float = 3.0) -> np.ndarray:
    """Vertical opening of the three PAM4 eyes: gap between adjacent levels minus
    n_sigma standard deviations on each side (negative means the eye is closed)."""
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)
    return (means[1:] - n_sigma * stds[1:]) - (means[:-1] + n_sigma * stds[:-1])


def electrical_eye_snr_db(means, stds) -> np.ndarray:
    """Return the three adjacent-level electrical SNRs in dB."""
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)
    if means.shape != (4,) or stds.shape != (4,):
        raise ValueError("means and stds must each contain four PAM4 levels")
    if not np.isfinite(means).all() or not np.isfinite(stds).all():
        raise ValueError("means and stds must be finite")
    if np.any(stds < 0) or np.any(np.diff(means) <= 0):
        raise ValueError("stds must be non-negative and means strictly increasing")

    variance = stds[:-1] ** 2 + stds[1:] ** 2
    snr = np.divide(
        0.5 * np.diff(means) ** 2,
        variance,
        out=np.full(3, np.inf),
        where=variance > 0,
    )
    return 10.0 * np.log10(snr)


def oversampled_pulse(impulse, samples_per_ui: int) -> np.ndarray:
    """Oversampled pulse response: the impulse convolved with a unit-height one-UI rectangle."""
    sps = int(samples_per_ui)
    if sps < 1:
        raise ValueError("samples_per_ui must be >= 1")
    return np.convolve(np.asarray(impulse, dtype=float), np.ones(sps))


def symbol_spaced_to_oversampled(taps, samples_per_ui: int) -> np.ndarray:
    """Place symbol-spaced taps on an oversampled grid (zeros between), e.g. to apply an
    FFE to an oversampled pulse response with np.convolve."""
    sps = int(samples_per_ui)
    taps = np.asarray(taps, dtype=float)
    up = np.zeros((taps.size - 1) * sps + 1)
    up[::sps] = taps
    return up


def eye_traces(levels, pulse_os, samples_per_ui: int, n_ui: int = 2, skip: int = 64, noise_sigma: float = 0.0, rng=None) -> np.ndarray:
    """Noise-free (optionally noisy) eye traces from symbol levels and an oversampled pulse.

    The waveform is the sum of the pulse response of every symbol (linear channel). Each
    returned row is a window of n_ui * samples_per_ui samples centred on the sampling
    instant of one symbol (the pulse peak), so column n_ui * samples_per_ui // 2 holds
    the decision samples. `skip` symbols at both ends are discarded.
    """
    sps = int(samples_per_ui)
    lv = np.asarray(levels, dtype=float)
    pulse = np.asarray(pulse_os, dtype=float)
    up = np.zeros(lv.size * sps)
    up[::sps] = lv
    wave = np.convolve(up, pulse)[: up.size]
    if noise_sigma > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        wave = wave + rng.normal(0.0, noise_sigma, wave.size)
    peak = int(np.argmax(np.abs(pulse)))
    window = n_ui * sps
    half = window // 2
    m = np.arange(skip, lv.size - skip)
    starts = m * sps + peak - half
    ok = (starts >= 0) & (starts + window <= wave.size)
    return wave[starts[ok][:, None] + np.arange(window)[None, :]]
