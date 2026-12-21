"""Channel models and symbol-spaced pulse responses.

Units: time is measured in unit intervals (UI) and frequency in cycles per UI, so the
symbol-rate Nyquist frequency is 0.5 and no absolute baud rate is needed.

The lossy channel here is a simple, documented model (skin-effect ~ sqrt(f) plus
dielectric-like ~ f loss, made minimum-phase). It is a stand-in for measured
S-parameters, not a replacement for them.
"""

from __future__ import annotations

import numpy as np

_NEPER_PER_DB = 1.0 / 8.685889638065035  # 1 dB = 0.1151 Np (20*log10(e) dB per Np)


def lossy_channel_magnitude(freqs, loss_db: float, skin_fraction: float = 0.5, f_ref: float = 0.5) -> np.ndarray:
    """|H(f)| = exp(-(a*sqrt(f) + b*f)) with total loss `loss_db` at `f_ref`.

    skin_fraction (0..1) is the share of the loss at f_ref that comes from the
    sqrt(f) term; the rest comes from the linear-in-f term. DC gain is 1.
    """
    if loss_db < 0:
        raise ValueError("loss_db must be non-negative")
    if not 0.0 <= skin_fraction <= 1.0:
        raise ValueError("skin_fraction must be between 0 and 1")
    if f_ref <= 0:
        raise ValueError("f_ref must be positive")
    f = np.asarray(freqs, dtype=float)
    alpha = loss_db * _NEPER_PER_DB
    a = skin_fraction * alpha / np.sqrt(f_ref)
    b = (1.0 - skin_fraction) * alpha / f_ref
    return np.exp(-(a * np.sqrt(f) + b * f))


def minimum_phase_impulse(magnitude, n_fft: int) -> np.ndarray:
    """Minimum-phase impulse response with the given one-sided magnitude response.

    `magnitude` must be positive and sampled on np.fft.rfftfreq(n_fft). Uses the
    folded real cepstrum (homomorphic) method. Choose n_fft large enough that the
    response has decayed within n_fft samples, otherwise it wraps around in time.
    """
    mag = np.asarray(magnitude, dtype=float)
    if n_fft < 4 or n_fft % 2:
        raise ValueError("n_fft must be an even integer >= 4")
    if mag.shape != (n_fft // 2 + 1,):
        raise ValueError("magnitude must have n_fft//2 + 1 points")
    if np.any(mag <= 0):
        raise ValueError("magnitude must be strictly positive")
    cepstrum = np.fft.irfft(np.log(mag), n=n_fft)
    folded = np.zeros(n_fft)
    folded[0] = cepstrum[0]
    folded[1 : n_fft // 2] = 2.0 * cepstrum[1 : n_fft // 2]
    folded[n_fft // 2] = cepstrum[n_fft // 2]
    return np.fft.ifft(np.exp(np.fft.fft(folded))).real


def lossy_channel_impulse(loss_db: float, samples_per_ui: int = 16, n_fft: int = 4096, skin_fraction: float = 0.5) -> np.ndarray:
    """Oversampled impulse response of the lossy channel (sample rate = samples_per_ui per UI)."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / samples_per_ui)  # cycles per UI
    return minimum_phase_impulse(lossy_channel_magnitude(freqs, loss_db, skin_fraction), n_fft)


def add_delayed_echo(
    impulse,
    rho: float,
    delay_ui: int,
    samples_per_ui: int,
) -> np.ndarray:
    """Add a scaled, integer-UI delayed copy of a channel impulse response."""
    h = np.asarray(impulse, dtype=float)
    if h.ndim != 1 or h.size == 0 or not np.isfinite(h).all():
        raise ValueError("impulse must be a non-empty finite 1-D array")
    if not np.isfinite(rho) or abs(rho) >= 1:
        raise ValueError("rho must be finite and satisfy abs(rho) < 1")
    if isinstance(delay_ui, bool) or not isinstance(delay_ui, (int, np.integer)) or delay_ui < 1:
        raise ValueError("delay_ui must be a positive integer")
    if (
        isinstance(samples_per_ui, bool)
        or not isinstance(samples_per_ui, (int, np.integer))
        or samples_per_ui < 1
    ):
        raise ValueError("samples_per_ui must be a positive integer")

    delay_samples = int(delay_ui) * int(samples_per_ui)
    result = np.zeros(h.size + delay_samples)
    result[: h.size] += h
    result[delay_samples:] += rho * h
    return result


def isi_ratio_vs_phase(impulse, samples_per_ui: int, n_pre: int = 2, n_post: int = 30) -> np.ndarray:
    """ISI-to-main-cursor ratio for every sampling phase (0 .. samples_per_ui - 1).

    For each phase the symbol-spaced pulse is formed, its largest sample is taken as
    the main cursor, and the ratio sum(|other taps|) / |main| is computed over the
    window [-n_pre, +n_post]. Lower is better; the worst-case PAM4 eye is open only
    when this ratio is below 1/3 (see pda.worst_case_eye_height).
    """
    sps = int(samples_per_ui)
    pulse = np.convolve(np.asarray(impulse, dtype=float), np.ones(sps))
    ratios = np.full(sps, np.inf)
    for phase in range(sps):
        samples = pulse[phase::sps]
        main = int(np.argmax(np.abs(samples)))
        lo, hi = max(main - n_pre, 0), min(main + n_post + 1, samples.size)
        window = np.abs(samples[lo:hi])
        if window[main - lo] > 0:
            ratios[phase] = (window.sum() - window[main - lo]) / window[main - lo]
    return ratios


def ui_pulse_response(impulse, samples_per_ui: int, n_pre: int = 2, n_post: int = 30, normalize: bool = True, phase="peak"):
    """Symbol-spaced pulse response of an oversampled impulse response.

    The impulse (whose samples sum to the DC gain) is convolved with a one-UI
    rectangular pulse of unit height, so an unnormalized main cursor is the
    response amplitude to a unit-amplitude symbol. The result is sampled once per UI.

    phase selects the sampling phase: "peak" (default) uses the phase of the largest
    sample, "min_isi" uses the phase with the lowest ISI-to-main ratio
    (see isi_ratio_vs_phase), or pass an integer phase.

    Returns (taps, cursor) where taps[cursor] is the main cursor and taps has n_pre
    precursors and n_post postcursors (zero-padded if the response is shorter). With
    normalize=True the main cursor is scaled to 1.
    """
    sps = int(samples_per_ui)
    if sps < 1:
        raise ValueError("samples_per_ui must be >= 1")
    if n_pre < 0 or n_post < 0:
        raise ValueError("n_pre and n_post must be non-negative")
    h = np.asarray(impulse, dtype=float)
    pulse = np.convolve(h, np.ones(sps))
    if isinstance(phase, str) and phase == "peak":
        ph = int(np.argmax(pulse)) % sps
    elif isinstance(phase, str) and phase == "min_isi":
        ph = int(np.argmin(isi_ratio_vs_phase(h, sps, n_pre, n_post)))
    elif isinstance(phase, (int, np.integer)) and not isinstance(phase, bool) and 0 <= phase < sps:
        ph = int(phase)
    else:
        raise ValueError('phase must be "peak", "min_isi", or an integer in [0, samples_per_ui)')
    samples = pulse[ph::sps]
    peak_ui = int(np.argmax(np.abs(samples)))
    first = peak_ui - n_pre
    last = peak_ui + n_post + 1
    taps = np.zeros(n_pre + n_post + 1)
    lo = max(first, 0)
    hi = min(last, samples.size)
    taps[lo - first : hi - first] = samples[lo:hi]
    if normalize:
        taps = taps / taps[n_pre]
    return taps, n_pre


def cascade(pulse_a, cursor_a: int, pulse_b, cursor_b: int):
    """Combine two linear stages (for example TX FIR and channel): (taps, cursor)."""
    return np.convolve(pulse_a, pulse_b), int(cursor_a) + int(cursor_b)
