"""Fixed-point quantization helpers for equalizer coefficients."""

from __future__ import annotations

import numpy as np


def quantize(x, bits: int, full_scale: float = 1.0) -> np.ndarray:
    """Round to a signed uniform grid with `bits` bits and saturate at the ends.

    The grid has step lsb = full_scale / 2**(bits - 1); representable values run from
    -full_scale to full_scale - lsb (two's complement style). Rounds to nearest, ties
    to even (numpy rint).
    """
    # A signed grid needs at least 2 bits (sign plus one magnitude bit); booleans are rejected.
    if not isinstance(bits, (int, np.integer)) or isinstance(bits, bool) or bits < 2:
        raise ValueError("bits must be an integer >= 2")
    # The grid must span a positive range.
    if full_scale <= 0:
        raise ValueError("full_scale must be positive")
    # Step size: one bit is the sign, the other bits - 1 bits cover 0..full_scale.
    lsb = full_scale / 2 ** (bits - 1)
    # Round every value to the nearest multiple of the step.
    q = np.rint(np.asarray(x, dtype=float) / lsb) * lsb
    # Saturate: the largest positive code is one step below full scale.
    return np.clip(q, -full_scale, full_scale - lsb)


def lsb(bits: int, full_scale: float = 1.0) -> float:
    """Step size of the quantizer defined by quantize()."""
    # Same limits as quantize().
    if bits < 2 or full_scale <= 0:
        raise ValueError("require bits >= 2 and full_scale > 0")
    # Same formula as the step inside quantize().
    return full_scale / 2 ** (bits - 1)
