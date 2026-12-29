"""PAM4 symbol mapping with Gray coding.

Symbol index -> bits (MSB, LSB) -> nominal level:

    0 -> 00 -> -3
    1 -> 01 -> -1
    2 -> 11 -> +1
    3 -> 10 -> +3

Adjacent levels differ by exactly one bit, so a single-level slicing error costs one
bit error. Symbols are carried as small unsigned integers (0..3); convert to int
before doing arithmetic on differences (see metrics.count_bit_errors).
"""

from __future__ import annotations

import numpy as np

# Nominal level of each symbol index 0..3.
LEVELS = np.array([-3, -1, 1, 3], dtype=np.int8)

# index = (msb << 1) | lsb  ->  symbol index
_BITS_TO_SYMBOL = np.array([0, 1, 3, 2], dtype=np.uint8)
# symbol index -> [msb, lsb]
SYMBOL_TO_BITS = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)


def bits_to_symbols(bits) -> np.ndarray:
    """Map a flat bit array (MSB first within each pair) to PAM4 symbol indices."""
    arr = np.asarray(bits)
    # Only a flat array with an even number of 0/1 values can be split into bit pairs.
    if arr.ndim != 1:
        raise ValueError("bits must be a 1-D array")
    if arr.size % 2:
        raise ValueError("number of bits must be even")
    if arr.size and not np.isin(arr, (0, 1)).all():
        raise ValueError("bits must contain only 0 and 1")
    # One row per symbol: [msb, lsb].
    pairs = arr.astype(np.uint8).reshape(-1, 2)
    # Read each pair as a 2-bit number 0..3.
    index = (pairs[:, 0] << 1) | pairs[:, 1]
    # Gray mapping from that number to the symbol index.
    return _BITS_TO_SYMBOL[index]


def symbols_to_bits(symbols) -> np.ndarray:
    """Map PAM4 symbol indices (0..3) back to a flat bit array."""
    sym = _validate_symbols(symbols)
    # Look up [msb, lsb] for every symbol, then flatten the pairs.
    return SYMBOL_TO_BITS[sym].reshape(-1)


def symbols_to_levels(symbols) -> np.ndarray:
    """Map symbol indices (0..3) to nominal levels (-3, -1, +1, +3)."""
    return LEVELS[_validate_symbols(symbols)]


def levels_to_symbols(levels) -> np.ndarray:
    """Map nominal levels (-3, -1, +1, +3) to symbol indices (0..3)."""
    arr = np.asarray(levels)
    # Only the four nominal levels are accepted.
    if arr.size and not np.isin(arr, LEVELS).all():
        raise ValueError("levels must be one of -3, -1, 1, 3")
    # (-3, -1, 1, 3) + 3 = (0, 2, 4, 6); halving gives 0..3. int16 avoids int8 overflow.
    return ((arr.astype(np.int16) + 3) // 2).astype(np.uint8)


def _validate_symbols(symbols) -> np.ndarray:
    sym = np.asarray(symbols)
    # Symbol indices must be integers 0..3 (an empty array is allowed).
    if sym.size and (not np.issubdtype(sym.dtype, np.integer) or sym.min() < 0 or sym.max() > 3):
        raise ValueError("symbols must be integers in 0..3")
    # intp is the integer type numpy uses for indexing.
    return sym.astype(np.intp)
