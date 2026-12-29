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
    # Zero and pole frequencies must be positive.
    if min(fz, fp1, fp2) <= 0:
        raise ValueError("fz, fp1 and fp2 must be positive")
    # Convert cycles/UI to angular frequency (rad/UI).
    wz, wp1, wp2 = (2 * np.pi * f for f in (fz, fp1, fp2))
    # Numerator dc_gain * (s/wz + 1) as polynomial coefficients.
    b = dc_gain * np.array([1.0 / wz, 1.0])
    # Denominator (s/wp1 + 1) * (s/wp2 + 1), multiplied out.
    a = np.polymul([1.0 / wp1, 1.0], [1.0 / wp2, 1.0])
    return b, a


def ctle_digital(fz: float, fp1: float, fp2: float, samples_per_ui: int, dc_gain: float = 1.0):
    """Digital (b, a) at samples_per_ui samples per UI."""
    b, a = ctle_analog(fz, fp1, fp2, dc_gain)
    # Bilinear transform with the sample rate in samples per UI.
    return signal.bilinear(b, a, fs=float(samples_per_ui))


def ctle_peaking_db(fz: float, fp1: float, fp2: float, f: float = 0.5) -> float:
    """Gain at frequency f (default: symbol-rate Nyquist) relative to DC, in dB."""
    # Unity DC gain, so the gain at f is directly the peaking.
    b, a = ctle_analog(fz, fp1, fp2)
    # Evaluate the analog response at angular frequency 2*pi*f.
    _, h = signal.freqs(b, a, worN=[2 * np.pi * f])
    return float(20 * np.log10(abs(h[0])))


def apply_ctle(impulse, fz: float, fp1: float, fp2: float, samples_per_ui: int, dc_gain: float = 1.0) -> np.ndarray:
    """Filter an oversampled impulse response with the digital CTLE."""
    bz, az = ctle_digital(fz, fp1, fp2, samples_per_ui, dc_gain)
    # Run the IIR filter over the impulse response (same length as the input).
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
    # Output frequency grid 0 .. 0.5 cycles/UI.
    f = np.fft.rfftfreq(n_fft, d=1.0)
    psd = np.zeros(f.size)
    # Every alias band f + m that can fall inside the input noise band.
    for m in range(-(sps // 2 + 1), sps // 2 + 2):
        shifted = f + m
        inside = (shifted >= -sps / 2) & (shifted < sps / 2)  # half-open input band: no double count of +/- sps/2
        # |H| is even in frequency, so the response is evaluated at |f + m|.
        _, h = signal.freqs(b, a, worN=2 * np.pi * np.abs(shifted))
        # Add this alias's noise power.
        psd += np.where(inside, np.abs(h) ** 2, 0.0)
    # Unit variance per oversampled sample is spread over sps cycles/UI.
    return psd / sps


def noise_shaping_taps(fz: float, fp1: float, fp2: float, samples_per_ui: int, n_taps: int = 64, n_fft: int = 1024) -> np.ndarray:
    """Symbol-spaced minimum-phase FIR that turns white noise of standard deviation sigma into
    UI-sampled noise after the CTLE (see folded_noise_psd): conv(white(sigma), taps).

    sigma is the standard deviation per oversampled input sample, so with no CTLE the
    output is plain white noise of the same sigma. Truncation to n_taps limits the
    accuracy of the autocovariance at long lags.
    """
    from .channel import minimum_phase_impulse

    # A filter with magnitude sqrt(PSD) gives white noise that PSD; keep the first n_taps.
    return minimum_phase_impulse(np.sqrt(folded_noise_psd(fz, fp1, fp2, samples_per_ui, n_fft)), n_fft)[:n_taps]
