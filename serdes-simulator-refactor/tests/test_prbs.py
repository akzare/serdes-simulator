import numpy as np
import pytest

from serdes_sim.prbs import PRBS_TAPS, prbs_bits, prbs_period

CHECKED_ORDERS = (7, 9, 11, 13, 15)


def test_sequence_repeats_with_period_2n_minus_1():
    for order in CHECKED_ORDERS:
        period = prbs_period(order)
        seq = prbs_bits(order, 2 * period)
        assert seq.size == 2 * period
        assert np.array_equal(seq[:period], seq[period:]), order


def test_period_is_exactly_maximal_via_autocorrelation():
    # An m-sequence mapped to +/-1 has periodic autocorrelation N at lag 0 and -1
    # at every other lag. A shorter true period would break this.
    for order in CHECKED_ORDERS:
        period = prbs_period(order)
        x = 1.0 - 2.0 * prbs_bits(order).astype(float)
        spectrum = np.fft.rfft(x)
        autocorr = np.fft.irfft(spectrum * np.conj(spectrum), n=period)
        assert abs(autocorr[0] - period) < 1e-6, order
        assert np.allclose(autocorr[1:], -1.0, atol=1e-6), order


def test_balance_property_ones_exceed_zeros_by_one():
    for order in CHECKED_ORDERS:
        seq = prbs_bits(order)
        assert int(seq.sum()) == 2 ** (order - 1), order


def test_different_seed_is_cyclic_shift_of_same_sequence():
    base = prbs_bits(7)
    shifted = prbs_bits(7, seed=5)
    doubled = np.concatenate([base, base])
    assert bytes(shifted) in bytes(doubled)


def test_output_is_deterministic_and_binary():
    a = prbs_bits(9, 1000, seed=3)
    b = prbs_bits(9, 1000, seed=3)
    assert np.array_equal(a, b)
    assert a.dtype == np.uint8
    assert set(np.unique(a)) <= {0, 1}


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        prbs_bits(8)  # unsupported order
    with pytest.raises(ValueError):
        prbs_bits(7, seed=0)  # all-zero state locks up
    with pytest.raises(ValueError):
        prbs_bits(7, seed=2**7)  # seed too large
    with pytest.raises(ValueError):
        prbs_bits(7, n_bits=-1)
    with pytest.raises(ValueError):
        prbs_bits(31)  # n_bits required for large orders


def test_supported_orders_listed():
    assert {7, 9, 11, 13, 15, 23, 31} <= set(PRBS_TAPS)


# Independent reference: the PRBS satisfies b[t] = XOR of b[t - e] over the polynomial
# exponents e, with the initial history taken from the seed (state bit j holds the
# output from j + 1 steps ago). Polynomials are written out here on purpose, so a
# wrong tap in the module cannot also corrupt the reference.
REFERENCE_POLYNOMIALS = {
    7: (7, 6),
    9: (9, 5),
    11: (11, 9),
    13: (13, 12, 2, 1),
    15: (15, 14),
}


def _reference_prbs(exponents, seed, n_bits):
    out = []

    def get(i):
        return out[i] if i >= 0 else (seed >> (-i - 1)) & 1

    for t in range(n_bits):
        bit = 0
        for e in exponents:
            bit ^= get(t - e)
        out.append(bit)
    return np.array(out, dtype=np.uint8)


def test_matches_independent_recurrence_for_standard_polynomials():
    for order, exponents in REFERENCE_POLYNOMIALS.items():
        for seed in (1, 5, 0x55 & ((1 << order) - 1)):
            expected = _reference_prbs(exponents, seed, 300)
            got = prbs_bits(order, 300, seed=seed)
            assert np.array_equal(got, expected), (order, seed)
