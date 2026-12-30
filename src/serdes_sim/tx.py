"""Transmitter FIR helpers (symbol-spaced)."""

from __future__ import annotations

import numpy as np


def three_tap_tx(pre: float = 0.0, post: float = 0.0):
    """3-tap TX FIR [pre, main, post] with sum(|taps|) = 1.

    Pass pre and post as signed values (pre-emphasis normally uses negative values).
    Returns (taps, cursor) where cursor = 1 is the main tap index.
    """
    # The transmitter's peak swing is fixed, so the main tap gets what the two
    # side taps leave of the unit budget: |pre| + main + |post| = 1.
    main = 1.0 - abs(pre) - abs(post)
    # The side taps cannot use the whole budget; the main tap must stay positive.
    if main <= 0:
        raise ValueError("|pre| + |post| must be below 1")
    # Taps in time order, and the index of the main tap (the cursor).
    return np.array([pre, main, post], dtype=float), 1


def apply_symbol_spaced_fir(impulse, taps, samples_per_ui: int) -> np.ndarray:
    """An oversampled impulse response seen through a symbol-spaced (one tap per UI) FIR.

    With taps [c0, c1, c2, ...] the result is c0 * h(t) + c1 * h(t - T) +
    c2 * h(t - 2T) + ..., T being one UI (samples_per_ui samples). For a TX FFE
    from three_tap_tx ([pre, main, post]) this is the channel response with
    the FFE, delayed by one UI: the pre-cursor tap multiplies the next symbol,
    so a causal FFE must wait one UI for it. The result is longer than the
    input by (number of taps - 1) UI.
    """
    h = np.asarray(impulse, dtype=float)
    taps = np.asarray(taps, dtype=float)
    # Validate: a finite 1-D impulse, at least one finite tap, a positive integer oversampling.
    if h.ndim != 1 or h.size == 0 or not np.isfinite(h).all():
        raise ValueError("impulse must be a non-empty finite 1-D array")
    if taps.ndim != 1 or taps.size == 0 or not np.isfinite(taps).all():
        raise ValueError("taps must be a non-empty finite 1-D array")
    if isinstance(samples_per_ui, bool) or not isinstance(samples_per_ui, (int, np.integer)) or samples_per_ui < 1:
        raise ValueError("samples_per_ui must be a positive integer")
    # Room for the last tap's copy, (taps - 1) UI after the first.
    result = np.zeros(h.size + (taps.size - 1) * samples_per_ui)
    for k, tap in enumerate(taps):
        # Tap k: the response scaled by the tap and delayed by k UI.
        start = k * samples_per_ui
        result[start : start + h.size] += tap * h
    return result
