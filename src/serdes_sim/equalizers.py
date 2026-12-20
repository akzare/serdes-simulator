"""Slicer, feed-forward equalizer (FFE) application and decision feedback (DFE)."""

from __future__ import annotations

import numpy as np

from .signal import LEVELS


def slice_pam4(y, scale: float = 1.0) -> np.ndarray:
    """Hard decision to PAM4 symbol indices (0..3) with thresholds at -2, 0, +2 times scale."""
    thresholds = scale * np.array([-2.0, 0.0, 2.0])
    return np.digitize(np.asarray(y, dtype=float), thresholds).astype(np.uint8)


def ffe_output(rx, taps) -> np.ndarray:
    """Causal FIR: y[n] = sum_k taps[k] * rx[n - k], same length as rx."""
    rx = np.asarray(rx, dtype=float)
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
    if fb.size == 0:
        return slice_pam4(y_ffe, scale), y_ffe.copy()

    n_fb = fb.size
    hist = np.zeros(n_fb)
    soft = np.empty(y_ffe.size)
    decided = np.empty(y_ffe.size, dtype=np.uint8)
    for n in range(y_ffe.size):
        y = y_ffe[n] + fb @ hist
        idx = int(slice_pam4(y, scale))
        soft[n] = y
        decided[n] = idx
        hist[1:] = hist[:-1]
        hist[0] = LEVELS[idx]  # feedback uses nominal levels (the taps were trained against them)
    return decided, soft
