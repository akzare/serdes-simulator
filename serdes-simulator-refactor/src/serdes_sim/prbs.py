"""Pseudo-random binary sequence (PRBS) generation.

Maximal-length sequences from a Fibonacci LFSR. Generator polynomials follow the
commonly used ITU-T O.150 / IEEE 802.3 choices (see PRBS_TAPS).

Note: the sequences are maximal-length and deterministic, but bit-for-bit
alignment with a specific hardware pattern generator (bit order, seed, or
time-reversed convention) is not guaranteed. Check against the relevant standard
or instrument reference before using them for cross-device comparisons.
"""

from __future__ import annotations

import numpy as np

# Exponents of the feedback taps (generator polynomial x^n + ... + 1).
PRBS_TAPS: dict[int, tuple[int, ...]] = {
    7: (7, 6),
    9: (9, 5),
    11: (11, 9),
    13: (13, 12, 2, 1),
    15: (15, 14),
    23: (23, 18),
    31: (31, 28),
}

# Orders up to this value may omit n_bits (one full period is returned).
_MAX_DEFAULT_ORDER = 15


def prbs_period(order: int) -> int:
    """Period of a maximal-length PRBS of the given order: 2**order - 1."""
    _check_order(order)
    return (1 << order) - 1


def prbs_bits(order: int, n_bits: int | None = None, seed: int = 1) -> np.ndarray:
    """Generate PRBS bits as a uint8 array of 0/1 values.

    Parameters
    ----------
    order : int
        One of the keys of PRBS_TAPS (for example 7, 9, 13, 15, 31).
    n_bits : int, optional
        Number of bits. If omitted, one full period is returned (only allowed for
        order <= 15, because larger periods are impractical in pure Python).
    seed : int
        Initial LFSR state, 1 <= seed <= 2**order - 1. A different seed gives a
        cyclic shift of the same sequence.
    """
    _check_order(order)
    mask = (1 << order) - 1

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    seed = int(seed)
    if not 1 <= seed <= mask:
        raise ValueError(f"seed must satisfy 1 <= seed <= {mask}")

    if n_bits is None:
        if order > _MAX_DEFAULT_ORDER:
            raise ValueError(f"n_bits is required for order > {_MAX_DEFAULT_ORDER}")
        n_bits = mask
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)) or n_bits < 0:
        raise ValueError("n_bits must be a non-negative integer")
    n_bits = int(n_bits)

    taps = tuple(t - 1 for t in PRBS_TAPS[order])
    state = seed
    out = np.empty(n_bits, dtype=np.uint8)
    for i in range(n_bits):
        feedback = 0
        for t in taps:
            feedback ^= (state >> t) & 1
        state = ((state << 1) | feedback) & mask
        out[i] = feedback
    return out


def _check_order(order: int) -> None:
    if order not in PRBS_TAPS:
        raise ValueError(f"unsupported PRBS order {order}; choose from {sorted(PRBS_TAPS)}")
