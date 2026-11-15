"""Fixed-point quantization helpers for equalizer coefficients."""

from __future__ import annotations

import numpy as np


def quantize(x, bits: int, full_scale: float = 1.0) -> np.ndarray:
    """Round to a signed uniform grid with `bits` bits and saturate at the ends.

    The grid has step lsb = full_scale / 2**(bits - 1); representable values run from
    -full_scale to full_scale - lsb (two's complement style). Rounds to nearest, ties
    to even (numpy rint).
    """
    if not isinstance(bits, (int, np.integer)) or isinstance(bits, bool) or bits < 2:
        raise ValueError("bits must be an integer >= 2")
    if full_scale <= 0:
        raise ValueError("full_scale must be positive")
    lsb = full_scale / 2 ** (bits - 1)
    q = np.rint(np.asarray(x, dtype=float) / lsb) * lsb
    return np.clip(q, -full_scale, full_scale - lsb)


def lsb(bits: int, full_scale: float = 1.0) -> float:
    """Step size of the quantizer defined by quantize()."""
    if bits < 2 or full_scale <= 0:
        raise ValueError("require bits >= 2 and full_scale > 0")
    return full_scale / 2 ** (bits - 1)
