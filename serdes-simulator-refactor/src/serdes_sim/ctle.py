"""Continuous-time linear equalizer (one zero, two poles).

H(s) = dc_gain * (1 + s/wz) / ((1 + s/wp1) * (1 + s/wp2)), with frequencies in cycles
per UI. The digital version uses the bilinear transform (no pre-warping), which is
accurate when the oversampling ratio is high relative to the zero and pole
frequencies.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def ctle_analog(fz: float, fp1: float, fp2: float, dc_gain: float = 1.0):
    """Analog numerator and denominator (descending powers of s, s in rad/UI)."""
    if min(fz, fp1, fp2) <= 0:
        raise ValueError("fz, fp1 and fp2 must be positive")
    wz, wp1, wp2 = (2 * np.pi * f for f in (fz, fp1, fp2))
    b = dc_gain * np.array([1.0 / wz, 1.0])
    a = np.polymul([1.0 / wp1, 1.0], [1.0 / wp2, 1.0])
    return b, a


def ctle_digital(fz: float, fp1: float, fp2: float, samples_per_ui: int, dc_gain: float = 1.0):
    """Digital (b, a) at samples_per_ui samples per UI."""
    b, a = ctle_analog(fz, fp1, fp2, dc_gain)
    return signal.bilinear(b, a, fs=float(samples_per_ui))


def ctle_peaking_db(fz: float, fp1: float, fp2: float, f: float = 0.5) -> float:
    """Gain at frequency f (default: symbol-rate Nyquist) relative to DC, in dB."""
    b, a = ctle_analog(fz, fp1, fp2)
    _, h = signal.freqs(b, a, worN=[2 * np.pi * f])
    return float(20 * np.log10(abs(h[0])))


def apply_ctle(impulse, fz: float, fp1: float, fp2: float, samples_per_ui: int, dc_gain: float = 1.0) -> np.ndarray:
    """Filter an oversampled impulse response with the digital CTLE."""
    bz, az = ctle_digital(fz, fp1, fp2, samples_per_ui, dc_gain)
    return signal.lfilter(bz, az, np.asarray(impulse, dtype=float))


def folded_noise_psd(fz: float, fp1: float, fp2: float, samples_per_ui: int, n_fft: int = 1024) -> np.ndarray:
    """Power spectral density of the CTLE's output noise after sampling once per UI.

    Input noise is white with variance sigma^2 per oversampled sample (flat over
    +/- samples_per_ui / 2 cycles/UI). After the analog CTLE and UI-rate sampling, the
    spectrum folds (aliases) into [0, 0.5]; with unit sigma it is
    (1 / sps) * sum_m |H(|f + m|)|^2 over the images with -sps/2 <= f + m < sps/2.
    Returned on np.fft.rfftfreq(n_fft, d=1) (0 .. 0.5 cycles/UI). A transparent CTLE gives 1.
    """
    sps = int(samples_per_ui)
    b, a = ctle_analog(fz, fp1, fp2)
    f = np.fft.rfftfreq(n_fft, d=1.0)
    psd = np.zeros(f.size)
    for m in range(-(sps // 2 + 1), sps // 2 + 2):
        shifted = f + m
        inside = (shifted >= -sps / 2) & (shifted < sps / 2)  # half-open input band: no double count of +/- sps/2
        _, h = signal.freqs(b, a, worN=2 * np.pi * np.abs(shifted))
        psd += np.where(inside, np.abs(h) ** 2, 0.0)
    return psd / sps


def noise_shaping_taps(fz: float, fp1: float, fp2: float, samples_per_ui: int, n_taps: int = 64, n_fft: int = 1024) -> np.ndarray:
    """Symbol-spaced minimum-phase FIR that turns white noise of standard deviation sigma into
    UI-sampled noise after the CTLE (see folded_noise_psd): conv(white(sigma), taps).

    sigma is the standard deviation per oversampled input sample, so with no CTLE the
    output is plain white noise of the same sigma. Truncation to n_taps limits the
    accuracy of the autocovariance at long lags.
    """
    from .channel import minimum_phase_impulse

    return minimum_phase_impulse(np.sqrt(folded_noise_psd(fz, fp1, fp2, samples_per_ui, n_fft)), n_fft)[:n_taps]
