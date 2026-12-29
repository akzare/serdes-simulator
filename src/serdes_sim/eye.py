"""Statistical eye estimates from equalized soft samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .signal import LEVELS


@dataclass(frozen=True)
class HistogramLtp:
    per_eye_db: tuple[float, float, float] | None  # LTP of the lower, middle and upper eye (None if invalid)
    minimum_eye_db: float | None  # worst of the three eyes
    peak_counts: tuple[int, ...]  # raw histogram counts at the level peaks
    valley_counts: tuple[int, ...]  # lowest raw count between neighbouring peaks
    censored_eyes: tuple[bool, bool, bool]  # True where the value reached the max_ltp_db cap
    valid: bool  # False when no LTP could be measured
    invalid_reason: str | None = None  # why the measurement is invalid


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
    # Statistics of the soft samples whose transmitted symbol index is i (0..3).
    for i in range(4):
        sel = soft[sym == i]
        # A sample standard deviation (ddof=1) needs at least two samples.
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
    # For each eye: lower edge of the upper level minus upper edge of the lower level.
    return (means[1:] - n_sigma * stds[1:]) - (means[:-1] + n_sigma * stds[:-1])


def electrical_eye_snr_db(means, stds) -> np.ndarray:
    """Return the three adjacent-level electrical SNRs in dB."""
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)
    # Validate: four finite levels, strictly increasing means, non-negative spreads.
    if means.shape != (4,) or stds.shape != (4,):
        raise ValueError("means and stds must each contain four PAM4 levels")
    if not np.isfinite(means).all() or not np.isfinite(stds).all():
        raise ValueError("means and stds must be finite")
    if np.any(stds < 0) or np.any(np.diff(means) <= 0):
        raise ValueError("stds must be non-negative and means strictly increasing")

    # Noise of each eye: the sum of the two neighbouring levels' variances.
    variance = stds[:-1] ** 2 + stds[1:] ** 2
    # SNR = half the squared level gap over that variance (infinite when the noise is zero).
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
    peak_rule: str = "minimum",
) -> HistogramLtp:
    """Measure fixed-range per-eye peak/valley occupancy ratios.

    For each eye i (between PAM4 levels i and i+1) the ratio is P / V_i, where
    V_i is the lowest histogram count between the two level peaks and P is:

    * peak_rule="minimum" (default, the v1 benchmark rule): the smaller of the
      two peak counts;
    * peak_rule="average": their average, (P_i + P_(i+1)) / 2, which is the
      CMIS 5.3 section 7.1.4.2 definition LTP_i = (P_(i+1) + P_i) / (2 V_i).

    This simulator-specific metric is not a CMIS compliance measurement.
    """
    # The v2 benchmark uses "average"; v1 keeps "minimum" so its data stay reproducible.
    if peak_rule not in ("minimum", "average"):
        raise ValueError('peak_rule must be "minimum" or "average"')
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

    # Reject inputs the fixed-range histogram cannot represent; never clip them.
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

    # Raw histogram with fixed bins: counts[k] is the number of samples in bin k.
    counts, _ = np.histogram(
        samples,
        bins=int(num_bins),
        range=(float(limits[0]), float(limits[1])),
    )
    # Moving-average copy, used only to locate peaks (raw counts give the ratios).
    smoothed = np.convolve(
        counts.astype(float),
        np.ones(smooth_bins, dtype=float) / smooth_bins,
        mode="same",
    )
    # Candidate level peaks: at least 4 bins apart and with a minimum prominence.
    peaks, _ = find_peaks(
        smoothed,
        distance=4,
        prominence=max(float(smoothed.max()) * 0.01, 0.5),
    )
    # Peak and valley counts as observed, reported even when LTP is invalid.
    ordered_peaks = np.sort(peaks)
    observed_peak_counts = tuple(int(counts[index]) for index in ordered_peaks)
    observed_valley_counts = tuple(
        int(np.min(counts[left + 1 : right]))
        for left, right in zip(ordered_peaks[:-1], ordered_peaks[1:])
        if right - left > 1
    )
    # PAM4 needs four level peaks.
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

    # Keep the four strongest peaks, in voltage order.
    ranked = sorted(peaks, key=lambda index: (-smoothed[index], index))
    selected = np.sort(ranked[:4])
    # A fifth peak at least half as tall as the weakest kept one makes the
    # level assignment ambiguous.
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
    # Neighboring level peaks closer than 4 bins cannot be told apart.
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

    # Raw counts at the four selected peak bins.
    peak_counts = tuple(int(counts[index]) for index in selected)
    # A smoothed peak over an empty raw bin is not a real level.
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

    # Valley count of each eye: the lowest raw count strictly between two peaks.
    valley_counts = tuple(
        int(np.min(counts[left + 1 : right]))
        for left, right in zip(selected[:-1], selected[1:])
    )
    eye_values = []
    censored = []
    for index, valley_count in enumerate(valley_counts):
        # Peak height of this eye, by the chosen rule.
        if peak_rule == "average":
            # CMIS: (P_i + P_(i+1)) / 2.
            peak_count = 0.5 * (peak_counts[index] + peak_counts[index + 1])
        else:
            # v1 rule: the smaller of the two neighboring peaks.
            peak_count = min(peak_counts[index], peak_counts[index + 1])
        # An empty valley gives an unbounded ratio; report it as the cap.
        value = (
            max_ltp_db
            if valley_count == 0
            else 10.0 * np.log10(peak_count / valley_count)
        )
        # Cap every value, and flag capped or empty-valley eyes as censored.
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
    # Response to one unit-height symbol that lasts one UI (sps samples).
    return np.convolve(np.asarray(impulse, dtype=float), np.ones(sps))


def symbol_spaced_to_oversampled(taps, samples_per_ui: int) -> np.ndarray:
    """Place symbol-spaced taps on an oversampled grid (zeros between), e.g. to apply an
    FFE to an oversampled pulse response with np.convolve."""
    sps = int(samples_per_ui)
    taps = np.asarray(taps, dtype=float)
    # One tap every sps samples, zeros in between.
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
    # Impulse train: each symbol's level at the first sample of its UI.
    up = np.zeros(lv.size * sps)
    up[::sps] = lv
    # Linear channel: the impulse train convolved with the pulse, cut to its length.
    wave = np.convolve(up, pulse)[: up.size]
    # Optional white noise on every sample (a fixed seed if no generator is given).
    if noise_sigma > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        wave = wave + rng.normal(0.0, noise_sigma, wave.size)
    # Offset of the sampling instant inside each symbol's pulse: the pulse peak.
    peak = int(np.argmax(np.abs(pulse)))
    window = n_ui * sps
    half = window // 2
    # Symbols kept (skip at both ends) and the start of the window centred on each one.
    m = np.arange(skip, lv.size - skip)
    starts = m * sps + peak - half
    # Keep only windows that lie completely inside the waveform.
    ok = (starts >= 0) & (starts + window <= wave.size)
    # One row per symbol: wave[start], wave[start + 1], ..., wave[start + window - 1].
    return wave[starts[ok][:, None] + np.arange(window)[None, :]]
