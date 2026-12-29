"""Slicer, feed-forward equalizer (FFE) application and decision feedback (DFE)."""

from __future__ import annotations

import numpy as np

from .signal import LEVELS


def slice_pam4(y, scale: float = 1.0) -> np.ndarray:
    """Hard decision to PAM4 symbol indices (0..3) with thresholds at -2, 0, +2 times scale."""
    # Thresholds halfway between the scaled levels -3, -1, +1, +3.
    thresholds = scale * np.array([-2.0, 0.0, 2.0])
    # digitize counts how many thresholds each value exceeds: 0..3 = the symbol index.
    return np.digitize(np.asarray(y, dtype=float), thresholds).astype(np.uint8)


def ffe_output(rx, taps) -> np.ndarray:
    """Causal FIR: y[n] = sum_k taps[k] * rx[n - k], same length as rx."""
    rx = np.asarray(rx, dtype=float)
    # Full convolution, cut to the input length (the causal part).
    return np.convolve(rx, np.asarray(taps, dtype=float))[: rx.size]


def decision_feedback(y_ffe, fb_taps, scale: float = 1.0):
    """Run decision feedback after the FFE.

    y[n] = y_ffe[n] + sum_j fb_taps[j] * d[n - 1 - j], where d are past decided
    nominal levels (-3, -1, +1, +3). fb_taps are therefore normally negative
    post-cursor estimates. `scale` only moves the slicer thresholds (it is the
    gain of the equalized signal, see adapt.estimate_scale).
    Returns (decided symbol indices, soft outputs).
    """
    y_ffe = np.asarray(y_ffe, dtype=float)
    fb = np.asarray(fb_taps, dtype=float)
    # Without feedback taps this is just the slicer.
    if fb.size == 0:
        return slice_pam4(y_ffe, scale), y_ffe.copy()

    n_fb = fb.size
    # hist[j] is the decided level j + 1 symbols ago (zero before the start).
    hist = np.zeros(n_fb)
    soft = np.empty(y_ffe.size)
    decided = np.empty(y_ffe.size, dtype=np.uint8)
    # Sequential by nature: each decision feeds the next sample.
    for n in range(y_ffe.size):
        # Add the feedback of the past decisions, then slice.
        y = y_ffe[n] + fb @ hist
        idx = int(slice_pam4(y, scale))
        soft[n] = y
        decided[n] = idx
        # Shift the history by one symbol and put the new decision first.
        hist[1:] = hist[:-1]
        hist[0] = LEVELS[idx]  # feedback uses nominal levels (the taps were trained against them)
    return decided, soft
