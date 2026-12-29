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
    # 2**order - 1: every non-zero state of the register appears once per period.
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
    # Bit mask of an order-bit register.
    mask = (1 << order) - 1

    # The seed is the starting register content; all-zero would stay zero forever.
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    seed = int(seed)
    if not 1 <= seed <= mask:
        raise ValueError(f"seed must satisfy 1 <= seed <= {mask}")

    # Default length: one full period (only for small orders).
    if n_bits is None:
        if order > _MAX_DEFAULT_ORDER:
            raise ValueError(f"n_bits is required for order > {_MAX_DEFAULT_ORDER}")
        n_bits = mask
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)) or n_bits < 0:
        raise ValueError("n_bits must be a non-negative integer")
    n_bits = int(n_bits)

    # Polynomial exponent t corresponds to register bit t - 1.
    taps = tuple(t - 1 for t in PRBS_TAPS[order])
    state = seed
    out = np.empty(n_bits, dtype=np.uint8)
    for i in range(n_bits):
        # Feedback bit: XOR of the tapped register bits.
        feedback = 0
        for t in taps:
            feedback ^= (state >> t) & 1
        # Shift the register left and insert the feedback bit at the bottom.
        state = ((state << 1) | feedback) & mask
        # The feedback bit is also the output bit.
        out[i] = feedback
    return out


def _check_order(order: int) -> None:
    # Only orders with a known maximal-length polynomial are supported.
    if order not in PRBS_TAPS:
        raise ValueError(f"unsupported PRBS order {order}; choose from {sorted(PRBS_TAPS)}")
