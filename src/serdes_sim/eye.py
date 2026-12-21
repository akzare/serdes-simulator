"""Statistical eye estimates from equalized soft samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .signal import LEVELS


@dataclass(frozen=True)
class HistogramLtp:
    per_eye_db: tuple[float, float, float] | None
    minimum_eye_db: float | None
    peak_counts: tuple[int, ...]
    valley_counts: tuple[int, ...]
    censored_eyes: tuple[bool, bool, bool]
    valid: bool
    invalid_reason: str | None = None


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


def histogram_ltp(
    samples,
    num_bins: int = 512,
    value_range: tuple[float, float] = (-32.0, 32.0),
    smooth_bins: int = 5,
    max_ltp_db: float = 60.0,
) -> HistogramLtp:
    """Measure fixed-range per-eye peak/valley occupancy ratios.

    This simulator-specific metric is not a CMIS compliance measurement.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 1:
        raise ValueError("samples must be one-dimensional")
    if (
        isinstance(num_bins, bool)
        or not isinstance(num_bins, (int, np.integer))
        or num_bins < 8
        or isinstance(smooth_bins, bool)
        or not isinstance(smooth_bins, (int, np.integer))
        or smooth_bins < 1
        or smooth_bins % 2 == 0
        or smooth_bins > num_bins
    ):
        raise ValueError("num_bins must be >= 8 and smooth_bins must be positive and odd")
    limits = np.asarray(value_range, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
        raise ValueError("value_range must contain two finite increasing limits")
    if not np.isfinite(max_ltp_db) or max_ltp_db <= 0:
        raise ValueError("max_ltp_db must be finite and positive")

    if samples.size < 4:
        reason = "too few samples to estimate histogram peaks"
    elif not np.isfinite(samples).all():
        reason = "samples are not finite"
    elif np.any((samples < limits[0]) | (samples > limits[1])):
        reason = "samples fall outside the fixed histogram range"
    else:
        reason = ""
    if reason:
        return HistogramLtp(None, None, (), (), (False, False, False), False, reason)

    counts, _ = np.histogram(
        samples,
        bins=int(num_bins),
        range=(float(limits[0]), float(limits[1])),
    )
    smoothed = np.convolve(
        counts.astype(float),
        np.ones(smooth_bins, dtype=float) / smooth_bins,
        mode="same",
    )
    peaks, _ = find_peaks(
        smoothed,
        distance=4,
        prominence=max(float(smoothed.max()) * 0.01, 0.5),
    )
    ordered_peaks = np.sort(peaks)
    observed_peak_counts = tuple(int(counts[index]) for index in ordered_peaks)
    observed_valley_counts = tuple(
        int(np.min(counts[left + 1 : right]))
        for left, right in zip(ordered_peaks[:-1], ordered_peaks[1:])
        if right - left > 1
    )
    if peaks.size < 4:
        return HistogramLtp(
            None,
            None,
            observed_peak_counts,
            observed_valley_counts,
            (False, False, False),
            False,
            "fewer than four distinct histogram peaks",
        )

    ranked = sorted(peaks, key=lambda index: (-smoothed[index], index))
    selected = np.sort(ranked[:4])
    weakest_peak = min(smoothed[index] for index in selected)
    if any(smoothed[index] >= 0.5 * weakest_peak for index in ranked[4:]):
        return HistogramLtp(
            None,
            None,
            observed_peak_counts,
            observed_valley_counts,
            (False, False, False),
            False,
            "additional histogram peaks make the level assignment ambiguous",
        )
    if np.min(np.diff(selected)) < 4:
        return HistogramLtp(
            None,
            None,
            observed_peak_counts,
            observed_valley_counts,
            (False, False, False),
            False,
            "adjacent histogram peaks are too close to distinguish",
        )

    peak_counts = tuple(int(counts[index]) for index in selected)
    if any(count == 0 for count in peak_counts):
        return HistogramLtp(
            None,
            None,
            peak_counts,
            observed_valley_counts,
            (False, False, False),
            False,
            "a selected histogram peak has no raw-bin samples",
        )

    valley_counts = tuple(
        int(np.min(counts[left + 1 : right]))
        for left, right in zip(selected[:-1], selected[1:])
    )
    eye_values = []
    censored = []
    for index, valley_count in enumerate(valley_counts):
        peak_count = min(peak_counts[index], peak_counts[index + 1])
        value = (
            max_ltp_db
            if valley_count == 0
            else 10.0 * np.log10(peak_count / valley_count)
        )
        eye_values.append(min(float(value), max_ltp_db))
        censored.append(valley_count == 0 or value >= max_ltp_db)

    per_eye = (eye_values[0], eye_values[1], eye_values[2])
    return HistogramLtp(
        per_eye,
        min(per_eye),
        peak_counts,
        valley_counts,
        tuple(bool(value) for value in censored),
        True,
    )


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
