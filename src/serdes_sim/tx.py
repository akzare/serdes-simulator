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
