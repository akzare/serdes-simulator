import numpy as np
import pytest

from serdes_sim.prbs import prbs_bits
from serdes_sim.signal import (
    LEVELS,
    SYMBOL_TO_BITS,
    bits_to_symbols,
    levels_to_symbols,
    symbols_to_bits,
    symbols_to_levels,
)


def test_gray_mapping_table():
    bits = [0, 0, 0, 1, 1, 1, 1, 0]
    symbols = bits_to_symbols(bits)
    assert symbols.tolist() == [0, 1, 2, 3]
    assert symbols_to_levels(symbols).tolist() == [-3, -1, 1, 3]


def test_bits_roundtrip_through_symbols():
    bits = prbs_bits(7, 126)
    assert np.array_equal(symbols_to_bits(bits_to_symbols(bits)), bits)


def test_adjacent_levels_differ_by_exactly_one_bit():
    for i in range(3):
        diff = int(np.count_nonzero(SYMBOL_TO_BITS[i] != SYMBOL_TO_BITS[i + 1]))
        assert diff == 1, i


def test_levels_roundtrip():
    symbols = np.array([0, 1, 2, 3, 3, 0], dtype=np.uint8)
    assert np.array_equal(levels_to_symbols(symbols_to_levels(symbols)), symbols)
    assert np.array_equal(symbols_to_levels(np.array([], dtype=np.uint8)), np.array([], dtype=LEVELS.dtype))


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        bits_to_symbols([0, 1, 1])  # odd length
    with pytest.raises(ValueError):
        bits_to_symbols([0, 2])  # not binary
    with pytest.raises(ValueError):
        symbols_to_bits([0, 4])  # out of range
    with pytest.raises(ValueError):
        symbols_to_levels([-1])
    with pytest.raises(ValueError):
        levels_to_symbols([0])  # not a PAM4 level
