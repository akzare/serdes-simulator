"""Link metrics: bit-error counting and BER confidence intervals."""

from __future__ import annotations

import numpy as np

from .signal import SYMBOL_TO_BITS, _validate_symbols


def count_bit_errors(tx_symbols, rx_symbols) -> int:
    """Count bit errors between two PAM4 symbol-index arrays.

    Compares the Gray-coded bits directly, so the result does not depend on the
    integer dtype of the inputs. (Subtracting unsigned 8-bit symbols wraps around:
    for example uint8 0 - 2 gives 254, which silently breaks checks written as
    "abs(difference) == 2".)
    """
    tx = _validate_symbols(tx_symbols)
    rx = _validate_symbols(rx_symbols)
    if tx.shape != rx.shape:
        raise ValueError("tx and rx must have the same shape")
    return int(np.count_nonzero(SYMBOL_TO_BITS[tx] != SYMBOL_TO_BITS[rx]))


def _clopper_pearson_bound(k: int, n: int, tail: float, lower: bool) -> float:
    """One Clopper-Pearson bound by root finding on the regularized incomplete beta function.

    scipy.stats.beta.ppf (and betaincinv) return wrong values for some large-n, moderate-k
    combinations (for example k = 1000, n = 1e9), so the inverse is found by bracketing
    root search on betainc, which stays accurate there.
    """
    from scipy.optimize import brentq
    from scipy.special import betainc

    if lower:
        if k == 0:
            return 0.0
        target = lambda log_p: betainc(k, n - k + 1, np.exp(log_p)) - tail  # noqa: E731
    else:
        if k == n:
            return 1.0
        target = lambda log_p: betainc(k + 1, n - k, np.exp(log_p)) - (1.0 - tail)  # noqa: E731
    return float(np.exp(brentq(target, np.log(1e-300), 0.0, xtol=1e-14, rtol=1e-14, maxiter=500)))


def ber_confidence_interval(errors: int, n_bits: int, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided exact (Clopper-Pearson) confidence interval for a bit error ratio.

    Returns (lower, upper) as ratios. Treats bit errors as independent, which is
    not true for burst errors (for example after DFE error propagation); in that
    case the interval is optimistic.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if n_bits <= 0 or errors < 0 or errors > n_bits:
        raise ValueError("require n_bits > 0 and 0 <= errors <= n_bits")
    errors, n_bits = int(errors), int(n_bits)
    tail = (1.0 - confidence) / 2.0
    return (
        _clopper_pearson_bound(errors, n_bits, tail, lower=True),
        _clopper_pearson_bound(errors, n_bits, tail, lower=False),
    )


def error_run_lengths(tx_symbols, decided_symbols) -> np.ndarray:
    """Lengths of runs of consecutive wrong symbols (a burst is a run longer than one)."""
    tx = np.asarray(tx_symbols)
    rx = np.asarray(decided_symbols)
    if tx.shape != rx.shape or tx.ndim != 1:
        raise ValueError("tx and decided symbols must be 1-D arrays of the same length")
    wrong = np.concatenate([[0], (tx != rx).astype(np.int8), [0]])
    edges = np.diff(wrong)
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
