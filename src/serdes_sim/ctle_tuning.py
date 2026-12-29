"""CTLE parameter search with a noise-aware objective.

For each candidate CTLE (zero fz, poles fp1 and fp2, in cycles/UI) the oversampled
channel impulse is filtered, a symbol-spaced pulse response is extracted, and the
score is the minimum mean-square error (MMSE) that an FFE of given length can reach
on that pulse.

Noise model: white noise of standard deviation sigma_in per oversampled input sample
passes through the CTLE and is then sampled once per UI. Its spectrum folds
(aliases) into [0, 0.5] cycles/UI, which gives the colored symbol-spaced
autocovariance used here (see ctle.folded_noise_psd). The FFE sees that colored
noise exactly. This is the same model that simulate_link uses when you pass
noise_taps=ctle.noise_shaping_taps(...), so tuner predictions and simulations agree.
Limits: the front end is idealized (rectangular driver pulse, no sampler bandwidth,
white input noise); a real receiver differs.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.integrate import trapezoid

from .channel import ui_pulse_response
from .ctle import apply_ctle, ctle_peaking_db, folded_noise_psd

SIGNAL_POWER = 5.0  # mean of a**2 for equiprobable PAM4 levels -3, -1, +1, +3


def noise_power_gain(fz: float, fp1: float, fp2: float, samples_per_ui: int = 16) -> float:
    """Variance of the UI-sampled CTLE output noise relative to the input noise variance."""
    psd = folded_noise_psd(fz, fp1, fp2, samples_per_ui, n_fft=2048)
    # Variance = integral of the PSD over -0.5..0.5 = twice the integral over 0..0.5.
    return float(2.0 * trapezoid(psd, np.fft.rfftfreq(2048, d=1.0)))


def noise_autocovariance(fz: float, fp1: float, fp2: float, sigma_in: float, n_lags: int, samples_per_ui: int = 16, n_fft: int = 2048) -> np.ndarray:
    """Symbol-spaced autocovariance r[0..n_lags-1] of the CTLE output noise (see module docstring)."""
    f = np.fft.rfftfreq(n_fft, d=1.0)
    psd = folded_noise_psd(fz, fp1, fp2, samples_per_ui, n_fft)
    lags = np.arange(n_lags)
    # Wiener-Khinchin: r[k] = sigma^2 * integral of PSD(f) * cos(2 pi f k) over -0.5..0.5
    # (the PSD is even, so twice the integral over 0..0.5); one row per lag.
    return 2.0 * sigma_in**2 * trapezoid(psd[None, :] * np.cos(2 * np.pi * np.outer(lags, f)), f, axis=1)


def wiener_mmse(pulse, cursor: int, noise, n_pre: int, n_post: int, signal_power: float = SIGNAL_POWER) -> float:
    """Minimum mean-square error of a symbol-spaced FFE (n_pre + 1 + n_post taps).

    Model: rx[n] = sum_j pulse[j] a[n-j] + v[n], with i.i.d. symbols of power
    signal_power. `noise` is either the variance of white noise (a number) or the
    autocovariance r[0], r[1], ... of colored noise (a 1-D array; missing lags are
    zero). Solves the normal equations exactly (infinite training data).
    """
    p = np.asarray(pulse, dtype=float)
    n_taps = n_pre + 1 + n_post
    r = np.atleast_1d(np.asarray(noise, dtype=float))
    if r.ndim != 1 or r[0] < 0:
        raise ValueError("noise must be a non-negative variance or a 1-D autocovariance array")
    # Autocovariance padded with zeros (or cut) to one value per tap lag.
    r = np.concatenate([r, np.zeros(max(0, n_taps - r.size))])[:n_taps]
    # Toeplitz noise covariance between the FFE taps: entry (i, j) = r[|i - j|].
    noise_cov = r[np.abs(np.subtract.outer(np.arange(n_taps), np.arange(n_taps)))]
    # Output index where the FFE should reproduce the transmitted symbol.
    delay = cursor + n_pre
    # Convolution matrix: conv @ w is the pulse filtered by the FFE taps w.
    conv = np.zeros((p.size + n_taps - 1, n_taps))
    for k in range(n_taps):
        conv[k : k + p.size, k] = p
    # Ideal combined response: a single 1 at the decision delay.
    goal = np.zeros(conv.shape[0])
    if delay >= goal.size:
        raise ValueError("decision delay is beyond the combined response")
    goal[delay] = 1.0
    # Normal equations of the MMSE FFE: (P * C^T C + R) w = P * C^T goal.
    gram = signal_power * conv.T @ conv + noise_cov
    w = np.linalg.solve(gram, signal_power * conv.T @ goal)
    # Residual ISI of the equalized response, and the noise passed by the taps.
    err = conv @ w - goal
    return float(signal_power * err @ err + w @ noise_cov @ w)


def mmse_snr_db(mmse: float, signal_power: float = SIGNAL_POWER) -> float:
    """Signal power over MMSE, in dB (higher is better)."""
    return float(10.0 * np.log10(signal_power / mmse))


@dataclass(frozen=True)
class CtleTuning:
    best: tuple  # (fz, fp1, fp2) in cycles/UI
    best_snr_db: float
    baseline_snr_db: float  # no CTLE
    peaking_db: float  # best CTLE gain at Nyquist relative to DC
    table: list  # [(fz, fp1, fp2, snr_db, peaking_db), ...] sorted from best to worst

    @property
    def improvement_db(self) -> float:
        # Gain of the best CTLE over no CTLE.
        return self.best_snr_db - self.baseline_snr_db


def tune_ctle(
    impulse,
    samples_per_ui: int,
    sigma_in: float,
    n_pre: int = 3,
    n_post: int = 12,
    fz_grid=(0.05, 0.1, 0.15, 0.2, 0.3),
    fp1_grid=(0.2, 0.3, 0.4, 0.5),
    fp2_grid=(0.6, 0.9, 1.3),
    pulse_pre: int = 4,
    pulse_post: int = 40,
    min_peaking_db: float | None = None,
) -> CtleTuning:
    """Grid search for the CTLE that maximizes the FFE's MMSE-SNR. Deterministic (no randomness).

    With wideband input noise, a CTLE that rolls off early can score well simply by
    averaging noise before the sampler, even on an easy channel. Pass min_peaking_db=0
    to search only CTLEs that boost the Nyquist frequency relative to DC (equalizing
    CTLEs); None allows every candidate.
    """
    if sigma_in < 0:
        raise ValueError("sigma_in must be non-negative")
    sps = int(samples_per_ui)
    n_taps = n_pre + 1 + n_post

    def score(imp, noise):
        # Symbol-spaced pulse of the (filtered) channel, then its MMSE-SNR with this noise.
        p, c = ui_pulse_response(imp, sps, pulse_pre, pulse_post, normalize=False)
        return mmse_snr_db(wiener_mmse(p, c, noise, n_pre, n_post))

    impulse = np.asarray(impulse, dtype=float)
    # Without a CTLE the sampled input noise is white with variance sigma_in**2.
    baseline = score(impulse, sigma_in**2)
    rows = []
    # Every (zero, pole, pole) combination of the grids.
    for fz, fp1, fp2 in product(fz_grid, fp1_grid, fp2_grid):
        # Only zero-below-poles shapes are CTLEs.
        if not fz < fp1 < fp2:
            continue
        # Optionally skip CTLEs that do not boost Nyquist enough.
        peaking = ctle_peaking_db(fz, fp1, fp2)
        if min_peaking_db is not None and peaking < min_peaking_db:
            continue
        # Score with the CTLE applied to both the signal and the noise.
        filtered = apply_ctle(impulse, fz, fp1, fp2, sps)
        rows.append((fz, fp1, fp2, score(filtered, noise_autocovariance(fz, fp1, fp2, sigma_in, n_taps, sps)), peaking))
    if not rows:
        raise ValueError("no valid (fz < fp1 < fp2) combination in the grids that meets min_peaking_db")
    # Best SNR first.
    rows.sort(key=lambda r: -r[3])
    best = rows[0]
    return CtleTuning(best=best[:3], best_snr_db=best[3], baseline_snr_db=baseline, peaking_db=best[4], table=rows)
