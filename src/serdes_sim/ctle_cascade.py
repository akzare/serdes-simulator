"""Three-stage CTLE catalog and cascade helpers for the Phase 1A benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import signal

from .channel import minimum_phase_impulse
from .ctle import apply_ctle, ctle_analog

# The five zero frequencies (cycles/UI) of each stage. Index 0 is the lowest
# zero, which gives the strongest peaking.
LOW_FZ = (0.070, 0.078, 0.085, 0.093, 0.100)
MID_FZ = (0.140, 0.158, 0.175, 0.193, 0.210)
HIGH_FZ = (0.280, 0.315, 0.350, 0.385, 0.420)


@dataclass(frozen=True)
class CtleStageSetting:
    # Code 0..4, the zero frequency and the two pole frequencies (cycles/UI).
    index: int
    fz: float
    fp1: float
    fp2: float

    def __post_init__(self) -> None:
        # Codes run 0..4.
        if self.index not in range(5):
            raise ValueError("stage setting index must be in 0..4")
        if not np.isfinite((self.fz, self.fp1, self.fp2)).all():
            raise ValueError("CTLE frequencies must be finite")
        # The zero comes first, then the two poles: that shape gives peaking.
        if not 0 < self.fz < self.fp1 < self.fp2:
            raise ValueError("CTLE frequencies must satisfy 0 < fz < fp1 < fp2")


@dataclass(frozen=True)
class ThreeStageCtle:
    # One setting for each of the low-, mid- and high-frequency stages.
    low: CtleStageSetting
    mid: CtleStageSetting
    high: CtleStageSetting

    @property
    def candidate_id(self) -> str:
        # Stable ID such as ctle-L2-M2-H2.
        return f"ctle-L{self.low.index}-M{self.mid.index}-H{self.high.index}"

    @property
    def normalized_controls(self) -> tuple[float, float, float]:
        # Each stage's zero frequency scaled to 0..1 over its five settings (model inputs).
        return (
            (self.low.fz - LOW_FZ[0]) / (LOW_FZ[-1] - LOW_FZ[0]),
            (self.mid.fz - MID_FZ[0]) / (MID_FZ[-1] - MID_FZ[0]),
            (self.high.fz - HIGH_FZ[0]) / (HIGH_FZ[-1] - HIGH_FZ[0]),
        )


def three_stage_ctle_catalog() -> tuple[ThreeStageCtle, ...]:
    """Return all 125 benchmark tuples in stable ID order."""
    # Each stage has fixed poles; only the zero changes between its settings.
    low = tuple(CtleStageSetting(i, fz, 0.15, 0.60) for i, fz in enumerate(LOW_FZ))
    mid = tuple(CtleStageSetting(i, fz, 0.35, 1.00) for i, fz in enumerate(MID_FZ))
    high = tuple(CtleStageSetting(i, fz, 0.70, 1.50) for i, fz in enumerate(HIGH_FZ))
    # Every combination, low code changing slowest: 5 x 5 x 5 = 125.
    return tuple(ThreeStageCtle(l, m, h) for l, m, h in product(low, mid, high))


def center_ctle_candidate() -> ThreeStageCtle:
    """Return the catalog's fixed reference CTLE candidate."""
    # Position 62 is ctle-L2-M2-H2, the middle code of every stage.
    return three_stage_ctle_catalog()[62]


def apply_ctle_cascade(
    impulse: np.ndarray,
    candidate: ThreeStageCtle,
    samples_per_ui: int,
) -> np.ndarray:
    """Apply low, mid, and high CTLE stages without gain normalization."""
    if samples_per_ui < 1:
        raise ValueError("samples_per_ui must be positive")
    response = np.asarray(impulse, dtype=float)
    if response.ndim != 1 or response.size == 0:
        raise ValueError("impulse must be a non-empty 1-D array")
    # Filter through the three digital stages one after the other.
    for stage in (candidate.low, candidate.mid, candidate.high):
        response = apply_ctle(response, stage.fz, stage.fp1, stage.fp2, samples_per_ui)
    return response


def cascade_folded_noise_psd(
    candidate: ThreeStageCtle,
    samples_per_ui: int,
    n_fft: int = 2048,
) -> np.ndarray:
    """Return the UI-rate PSD of white oversampled noise after the CTLE cascade."""
    if samples_per_ui < 1:
        raise ValueError("samples_per_ui must be positive")
    if n_fft < 4 or n_fft % 2:
        raise ValueError("n_fft must be an even integer >= 4")

    # Multiply the three stages' polynomials into one analog transfer function.
    numerator = np.array([1.0])
    denominator = np.array([1.0])
    for stage in (candidate.low, candidate.mid, candidate.high):
        b, a = ctle_analog(stage.fz, stage.fp1, stage.fp2)
        numerator = np.polymul(numerator, b)
        denominator = np.polymul(denominator, a)

    # Output grid 0 .. 0.5 cycles/UI.
    frequencies = np.fft.rfftfreq(n_fft, d=1.0)
    psd = np.zeros(frequencies.size)
    # The input noise is white over -sps/2 <= f < sps/2.
    half_rate = samples_per_ui / 2
    # Sampling once per UI folds every band f + image onto f.
    for image in range(-(samples_per_ui // 2 + 1), samples_per_ui // 2 + 2):
        shifted = frequencies + image
        # Half-open band, so the band edge is not counted twice.
        inside = (shifted >= -half_rate) & (shifted < half_rate)
        _, response = signal.freqs(numerator, denominator, worN=2 * np.pi * np.abs(shifted))
        psd += np.where(inside, np.abs(response) ** 2, 0.0)
    # Unit variance per oversampled sample is spread over sps cycles/UI.
    return psd / samples_per_ui


def cascade_noise_shaping_taps(
    candidate: ThreeStageCtle,
    samples_per_ui: int,
    n_taps: int = 96,
    n_fft: int = 2048,
) -> np.ndarray:
    """Return a finite minimum-phase FIR for the cascade's folded noise PSD."""
    if n_taps < 1 or n_taps > n_fft:
        raise ValueError("n_taps must be between 1 and n_fft")
    psd = cascade_folded_noise_psd(candidate, samples_per_ui, n_fft)
    # Magnitude sqrt(PSD) turns white noise into noise with that PSD; keep n_taps taps.
    return minimum_phase_impulse(np.sqrt(psd), n_fft)[:n_taps]
