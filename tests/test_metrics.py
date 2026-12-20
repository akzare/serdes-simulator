import numpy as np
import pytest

from serdes_sim.metrics import ber_confidence_interval, count_bit_errors

# Independent reference: bit strings per symbol index (Gray: 00, 01, 11, 10).
REFERENCE_BITS = ["00", "01", "11", "10"]


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def test_no_errors():
    sym = np.array([0, 1, 2, 3, 2, 1], dtype=np.uint8)
    assert count_bit_errors(sym, sym) == 0


def test_all_symbol_pairs_match_independent_reference():
    for tx in range(4):
        for rx in range(4):
            expected = _hamming(REFERENCE_BITS[tx], REFERENCE_BITS[rx])
            got = count_bit_errors(np.array([tx], dtype=np.uint8), np.array([rx], dtype=np.uint8))
            assert got == expected, (tx, rx)


def test_adjacent_symbol_error_costs_one_bit():
    for tx in range(3):
        assert count_bit_errors([tx], [tx + 1]) == 1
        assert count_bit_errors([tx + 1], [tx]) == 1


def test_two_level_error_costs_two_bits_in_both_directions():
    # Regression for the unsigned-subtraction wraparound: the received symbol being
    # two levels LOW must count the same as two levels HIGH.
    assert count_bit_errors(np.array([2], dtype=np.uint8), np.array([0], dtype=np.uint8)) == 2
    assert count_bit_errors(np.array([0], dtype=np.uint8), np.array([2], dtype=np.uint8)) == 2
    assert count_bit_errors(np.array([3], dtype=np.uint8), np.array([1], dtype=np.uint8)) == 2
    assert count_bit_errors(np.array([1], dtype=np.uint8), np.array([3], dtype=np.uint8)) == 2


def test_outermost_levels_differ_by_one_bit():
    assert count_bit_errors([0], [3]) == 1


def test_documents_why_unsigned_difference_is_unsafe():
    tx = np.array([0], dtype=np.uint8)
    rx = np.array([2], dtype=np.uint8)
    naive = int(np.abs(tx - rx)[0])
    assert naive == 254  # wrapped; a check like "== 2" would miss this error
    assert count_bit_errors(tx, rx) == 2


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        count_bit_errors([0, 1], [0])


def test_confidence_interval_for_125_errors_in_2_million_bits():
    errors, n_bits = 125, 2_097_112
    lower, upper = ber_confidence_interval(errors, n_bits)
    point = errors / n_bits
    assert lower < point < upper
    half_width_rel = (upper - lower) / 2 / point
    assert 0.15 < half_width_rel < 0.22  # roughly +/-18%


def test_zero_errors_gives_rule_of_three_upper_bound():
    lower, upper = ber_confidence_interval(0, 1_000_000)
    assert lower == 0.0
    assert 3.5e-6 < upper < 3.9e-6


def test_confidence_interval_invalid_inputs():
    with pytest.raises(ValueError):
        ber_confidence_interval(5, 3)
    with pytest.raises(ValueError):
        ber_confidence_interval(-1, 10)
    with pytest.raises(ValueError):
        ber_confidence_interval(1, 0)
    with pytest.raises(ValueError):
        ber_confidence_interval(1, 10, confidence=1.5)


def test_confidence_interval_is_correct_for_very_large_bit_counts():
    # Regression: scipy.stats.beta.ppf returned a lower bound ABOVE the estimate for k=1000, n=1e9.
    from scipy.stats import chi2

    n = 10**9
    for k in (1, 10, 300, 1000, 3000, 10_000):
        lo, hi = ber_confidence_interval(k, n)
        assert lo < k / n < hi, k
        # for small p the interval equals the Poisson (chi-square) one to high accuracy
        assert abs(lo - chi2.ppf(0.025, 2 * k) / (2 * n)) / lo < 1e-4, k
        assert abs(hi - chi2.ppf(0.975, 2 * (k + 1)) / (2 * n)) / hi < 1e-4, k


def test_confidence_interval_brackets_the_estimate_everywhere_and_widens_with_confidence():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(10 ** rng.uniform(1, 9))
        k = int(rng.integers(0, min(n, 5000) + 1))
        lo, hi = ber_confidence_interval(k, n)
        assert 0.0 <= lo <= k / n <= hi <= 1.0
        lo99, hi99 = ber_confidence_interval(k, n, confidence=0.99)
        assert lo99 <= lo and hi99 >= hi
    assert ber_confidence_interval(10, 10)[1] == 1.0 and ber_confidence_interval(0, 10)[0] == 0.0


def test_error_run_lengths_counts_consecutive_wrong_symbols():
    from serdes_sim.metrics import error_run_lengths

    tx = np.zeros(12, dtype=np.uint8)
    rx = tx.copy()
    rx[[0, 1, 2, 5, 8, 9, 11]] = 1  # runs: 3, 1, 2, 1 (the last one touches the end)
    assert error_run_lengths(tx, rx).tolist() == [3, 1, 2, 1]
    assert error_run_lengths(tx, tx).tolist() == []
    with pytest.raises(ValueError):
        error_run_lengths(tx, rx[:-1])
