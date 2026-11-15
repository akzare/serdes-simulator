"""Adaptive PAM4 slicing and level estimation.

Three families of tools, all working on symbol-spaced soft samples (a baud-rate waveform,
for example the output of an FFE) whose four nominal levels are -3, -1, +1, +3 up to an
unknown gain and offset:

* ``adaptive_slicer``: decision-directed tracking of the four level means and spreads, with
  thresholds recomputed after every sample. The ``rule`` option selects how a threshold
  is placed between two neighbouring levels (see below).
* ``windowed_thresholds``: thresholds from the local mean and standard deviation of a
  sliding window, smoothed exponentially (a crude blind tracker).
* block level estimation from a batch of samples: ``estimate_levels_top_bins`` (the original
  notebook's method), ``estimate_levels_peaks`` and ``estimate_levels_kmeans`` (robust
  alternatives), followed by ``soft_slice`` and ``slicer_snr_db``.

Threshold rules for two neighbouring levels with means m0 < m1 and spreads s0, s1:

* ``"midpoint"``: (m0 + m1) / 2.
* ``"equal_q"``: (m0 * s1 + m1 * s0) / (s0 + s1). The threshold sits the same number of
  standard deviations from each level, which equalizes the two Gaussian tail probabilities
  and moves the threshold towards the *quieter* level.
* ``"legacy"``: midpoint + (s1 - s0)**2 / (2 * (m1 - m0)), the rule of the original notebooks.
  The correction is always non-negative whichever level is noisier, and it is second order in
  the spread difference, so it is usually negligible; it is kept for reproducing old results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

DEFAULT_LEVELS = (-3.0, -1.0, 1.0, 3.0)
RULES = ("midpoint", "equal_q", "legacy")


@dataclass(frozen=True)
class SlicerResult:
    decisions: np.ndarray  # uint8 symbol indices 0..3
    thresholds: np.ndarray  # shape (n, 3): thresholds in force after processing each sample
    levels: np.ndarray | None  # shape (n, 4) level-mean estimates after each sample (track_estimates=True)
    sigmas: np.ndarray | None  # shape (n, 4) spread estimates after each sample (track_estimates=True)


def _threshold_from_stats(means, sigmas, rule: str):
    out = [0.0, 0.0, 0.0]
    for j in range(3):
        m0, m1, s0, s1 = means[j], means[j + 1], sigmas[j], sigmas[j + 1]
        mid = 0.5 * (m0 + m1)
        if rule == "midpoint":
            out[j] = mid
        elif rule == "equal_q":
            total = s0 + s1
            out[j] = mid if total < 1e-12 else (m0 * s1 + m1 * s0) / total
        else:  # legacy
            gap = m1 - m0
            out[j] = mid + ((s1 - s0) ** 2 / (2.0 * gap) if abs(gap) > 1e-12 else 0.0)
    return out


def adaptive_slicer(
    x,
    initial_thresholds=(-2.0, 0.0, 2.0),
    alpha: float = 0.05,
    rule: str = "equal_q",
    initial_levels=DEFAULT_LEVELS,
    initial_sigma: float | None = None,
    track_estimates: bool = False,
) -> SlicerResult:
    """Decision-directed adaptive slicer.

    Sample n is sliced with the thresholds computed after sample n - 1 (the first sample uses
    initial_thresholds). The chosen level's mean and spread are then updated with an
    exponential average of weight alpha (0 < alpha <= 1), and all three thresholds are
    recomputed from the four (mean, spread) pairs with the chosen rule.

    initial_sigma is the starting spread of every level (default: the standard deviation of x,
    a deliberately wide start). With rule="legacy" and these defaults the decisions and
    thresholds equal those of the original notebook's ``as_adaptive_slicer`` (checked against
    stored outputs in the tests).

    Caveat: decision-directed adaptation can lock onto the wrong levels if the initial
    decisions are mostly wrong (the loop reinforces its own errors); use it to *track*
    a slowly changing gain, offset or noise, not to acquire from scratch.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
    thr0 = np.asarray(initial_thresholds, dtype=float)
    lev0 = np.asarray(initial_levels, dtype=float)
    if thr0.shape != (3,) or lev0.shape != (4,):
        raise ValueError("initial_thresholds needs 3 values and initial_levels 4 values")
    n = x.size
    sigma0 = float(initial_sigma) if initial_sigma is not None else (float(np.std(x)) if n > 1 else 1.0)
    means = [float(v) for v in lev0]
    sigmas = [sigma0] * 4
    thr = [float(v) for v in thr0]
    decisions = np.empty(n, dtype=np.uint8)
    history = np.empty((n, 3))
    lev_hist = np.empty((n, 4)) if track_estimates else None
    sig_hist = np.empty((n, 4)) if track_estimates else None
    beta = 1.0 - alpha
    for i in range(n):
        v = float(x[i])
        k = 0 if v < thr[0] else 1 if v < thr[1] else 2 if v < thr[2] else 3
        decisions[i] = k
        means[k] = alpha * v + beta * means[k]
        residual = v - means[k]
        sigmas[k] = (alpha * residual * residual + beta * sigmas[k] * sigmas[k]) ** 0.5
        thr = _threshold_from_stats(means, sigmas, rule)
        history[i] = thr
        if track_estimates:
            lev_hist[i] = means
            sig_hist[i] = sigmas
    return SlicerResult(decisions, history, lev_hist, sig_hist)


def windowed_thresholds(x, window: int = 20, alpha: float = 0.3) -> np.ndarray:
    """Thresholds (low, mid, high) = (mean - std, mean, mean + std) of a sliding window, smoothed.

    For sample i the window is x[max(0, i - window) : i + 1] (population standard deviation;
    the first sample, whose window has one point, uses the global statistics). The three
    thresholds are then smoothed by an exponential average of weight alpha, started at the
    global statistics. Returns an array of shape (n, 3). This is the original notebook's
    ``nr_adaptive_threshold``: a blind heuristic that places the thresholds one standard
    deviation either side of the local mean, which for equiprobable PAM4 is near but not
    at the ideal +/-2 (in units where the level spacing is 2).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("x must be a non-empty 1-D array")
    if window < 1:
        raise ValueError("window must be >= 1")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
    n = x.size
    mu_g, sigma_g = float(x.mean()), float(x.std())
    centered = x - mu_g
    c1 = np.concatenate([[0.0], np.cumsum(centered)])
    c2 = np.concatenate([[0.0], np.cumsum(centered**2)])
    i = np.arange(n)
    start = np.maximum(0, i - window)
    size = (i - start + 1).astype(float)
    mean = (c1[i + 1] - c1[start]) / size
    var = np.maximum((c2[i + 1] - c2[start]) / size - mean**2, 0.0)
    mu = mean + mu_g
    sigma = np.sqrt(var)
    single = size < 2
    mu[single], sigma[single] = mu_g, sigma_g
    out = np.empty((n, 3))
    for col, (u, y0) in enumerate(((mu - sigma, mu_g - sigma_g), (mu, mu_g), (mu + sigma, mu_g + sigma_g))):
        out[:, col] = lfilter([alpha], [1.0, -(1.0 - alpha)], u, zi=[(1.0 - alpha) * y0])[0]
    return out


# ---------------------------------------------------------------- block level estimation


def _thresholds_from_levels(levels):
    return np.array([(levels[i] + levels[i + 1]) / 2.0 for i in range(3)])


def estimate_levels_top_bins(samples, num_bins: int = 180, min_prob: float = 1e-2, default_levels=DEFAULT_LEVELS):
    """The original notebook's histogram method: the centres of the four tallest bins.

    Returns (levels, thresholds). Falls back to default_levels (and midpoint thresholds) with
    fewer than 100 samples or fewer than four bins holding more than min_prob of the samples.
    Fragile by construction: when noise is small compared with the bin width, or the bins are
    narrow, the four tallest bins can all belong to one or two lobes, giving duplicate levels.
    """
    x = np.asarray(samples, dtype=float)
    default = np.asarray(default_levels, dtype=float)
    if x.size < 100:
        return default.copy(), _thresholds_from_levels(default)
    hist, edges = np.histogram(x, bins=num_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if (hist / float(hist.sum()) > min_prob).sum() < 4:
        return default.copy(), _thresholds_from_levels(default)
    peak = np.argpartition(hist, -4)[-4:]
    levels = centers[peak[np.argsort(centers[peak])]]
    return levels, _thresholds_from_levels(levels)


def estimate_levels_peaks(samples, num_bins: int = 180, smooth: int = 5, default_levels=DEFAULT_LEVELS):
    """Four lobes from a smoothed histogram, suppressing each peak's neighbourhood before the next.

    Robust where estimate_levels_top_bins is not: the four *distinct* lobes are found, and each level
    is refined to the mean of the samples around its peak. Returns (levels, thresholds). Needs the
    four lobes to be distinguishable (noise well below the level spacing); with too few samples it
    falls back to default_levels.
    """
    x = np.asarray(samples, dtype=float)
    default = np.asarray(default_levels, dtype=float)
    if x.size < 100:
        return default.copy(), _thresholds_from_levels(default)
    lo, hi = np.percentile(x, [0.5, 99.5])
    hist, edges = np.histogram(x, bins=num_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    kernel = np.ones(max(int(smooth), 1)) / max(int(smooth), 1)
    work = np.convolve(hist.astype(float), kernel, mode="same")
    guard = max(int(round(num_bins / 10)), 2)  # no two peaks closer than a tenth of the span
    picks = []
    for _ in range(4):
        k = int(np.argmax(work))
        picks.append(k)
        work[max(k - guard, 0) : k + guard + 1] = -1.0
    half = 0.5 * guard * (edges[1] - edges[0])
    levels = []
    for k in sorted(picks):
        near = x[np.abs(x - centers[k]) <= half]
        levels.append(float(near.mean()) if near.size else float(centers[k]))
    levels = np.array(sorted(levels))
    return levels, _thresholds_from_levels(levels)


def estimate_levels_kmeans(samples, iterations: int = 100, default_levels=DEFAULT_LEVELS):
    """One-dimensional k-means with four clusters, started at the 12.5 / 37.5 / 62.5 / 87.5 % quantiles.

    Returns (levels, thresholds). Converges to the four cluster means when the lobes are well
    separated; with heavy overlap the means are pulled towards each other (a bias shared by every
    method that estimates level *positions* from the samples alone).
    """
    x = np.asarray(samples, dtype=float)
    default = np.asarray(default_levels, dtype=float)
    if x.size < 100:
        return default.copy(), _thresholds_from_levels(default)
    levels = np.quantile(x, [0.125, 0.375, 0.625, 0.875])
    for _ in range(iterations):
        assign = np.abs(x[:, None] - levels[None, :]).argmin(axis=1)
        new = np.array([x[assign == k].mean() if np.any(assign == k) else levels[k] for k in range(4)])
        if np.allclose(new, levels, atol=1e-12):
            break
        levels = new
    levels = np.sort(levels)
    return levels, _thresholds_from_levels(levels)


def soft_slice(samples, thresholds, levels):
    """Decisions (uint8 symbol indices), error against the decided level, and the decided level."""
    x = np.asarray(samples, dtype=float)
    thr = np.asarray(thresholds, dtype=float)
    lev = np.asarray(levels, dtype=float)
    if thr.shape != (3,) or lev.shape != (4,):
        raise ValueError("thresholds needs 3 values and levels 4 values")
    decisions = np.digitize(x, thr).astype(np.uint8)
    decided = lev[decisions]
    return decisions, x - decided, decided


def fine_tune_levels(samples, thresholds, levels):
    """Bias correction: move each level by the mean error of the samples decided as that level.

    Returns (levels, thresholds) with the thresholds recomputed as midpoints (the original
    notebook's ``fine_tune`` step).
    """
    decisions, err, _ = soft_slice(samples, thresholds, levels)
    shift = np.array([err[decisions == k].mean() if np.any(decisions == k) else 0.0 for k in range(4)])
    new_levels = np.asarray(levels, dtype=float) + shift
    return new_levels, _thresholds_from_levels(new_levels)


def slicer_snr_db(decided, err) -> float:
    """20 log10 (rms of the decided levels / rms of the slicer error): a decision-based SNR estimate.

    Optimistic when decision errors occur, because errors are measured against the (wrong) decided
    level and are therefore small.
    """
    decided = np.asarray(decided, dtype=float)
    err = np.asarray(err, dtype=float)
    return float(20.0 * np.log10(np.sqrt(np.mean(decided**2)) / (np.sqrt(np.mean(err**2)) + 1e-30)))
