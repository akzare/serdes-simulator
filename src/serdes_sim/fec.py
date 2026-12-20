"""Reed-Solomon forward error correction over GF(2^m) and a KP4-style code.

A general systematic RS(n, k) codec (Berlekamp-Massey, Chien search, Forney) written
from the algorithm description, plus a semi-analytic model of how the code turns a
pre-FEC symbol error probability into a codeword failure probability.

KP4 here means RS(544, 514) over GF(2^10) (t = 15) with primitive polynomial
x^10 + x^3 + 1 and generator roots alpha^0 .. alpha^(2t-1). Check these parameters
against the relevant IEEE 802.3 clause before making any compliance claim; this is a
study model, not a verified implementation of the standard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom


class GF:
    """GF(2^m) arithmetic with log/antilog tables."""

    def __init__(self, m: int, primitive_poly: int):
        if m < 2 or m > 16:
            raise ValueError("m must be between 2 and 16")
        self.m, self.size = m, 1 << m
        self.order = self.size - 1
        self.exp = np.zeros(2 * self.order, dtype=np.int64)
        self.log = np.zeros(self.size, dtype=np.int64)
        x = 1
        for i in range(self.order):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x & self.size:
                x ^= primitive_poly
        if x != 1:
            raise ValueError("polynomial is not primitive for this field size")
        self.exp[self.order :] = self.exp[: self.order]

    def mul(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        out = self.exp[(self.log[a] + self.log[b]) % self.order]
        return np.where((a == 0) | (b == 0), 0, out)

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("inverse of zero")
        return int(self.exp[(self.order - self.log[a]) % self.order])

    def pow_alpha(self, e):
        return self.exp[np.asarray(e) % self.order]


@dataclass(frozen=True)
class RSCode:
    n: int
    k: int
    m: int
    primitive_poly: int
    fcr: int = 0  # first consecutive root of the generator polynomial

    @property
    def t(self) -> int:
        return (self.n - self.k) // 2


KP4 = RSCode(n=544, k=514, m=10, primitive_poly=0x409, fcr=0)

_FIELDS: dict = {}


def _field(code: RSCode) -> GF:
    key = (code.m, code.primitive_poly)
    if key not in _FIELDS:
        _FIELDS[key] = GF(code.m, code.primitive_poly)
    return _FIELDS[key]


def _validate(code: RSCode) -> None:
    if code.n > (1 << code.m) - 1:
        raise ValueError("n exceeds the field's maximum codeword length")
    if (code.n - code.k) % 2 or code.n <= code.k:
        raise ValueError("n - k must be positive and even")


def generator_polynomial(code: RSCode) -> np.ndarray:
    """Coefficients of g(x), highest degree first (monic)."""
    gf = _field(code)
    g = np.array([1], dtype=np.int64)
    for i in range(2 * code.t):
        root = int(gf.pow_alpha(code.fcr + i))
        shifted = np.concatenate([g, [0]])
        scaled = np.concatenate([[0], gf.mul(g, root)])
        g = shifted ^ scaled
    return g


def encode(code: RSCode, message) -> np.ndarray:
    """Systematic encoding: returns n symbols, the k message symbols followed by parity."""
    _validate(code)
    gf = _field(code)
    msg = np.asarray(message, dtype=np.int64)
    if msg.shape != (code.k,) or msg.min() < 0 or msg.max() >= gf.size:
        raise ValueError(f"message must be {code.k} symbols in 0..{gf.size - 1}")
    g = generator_polynomial(code)[1:]
    parity = np.zeros(2 * code.t, dtype=np.int64)
    for symbol in msg:
        feedback = int(symbol) ^ int(parity[0])
        parity = np.concatenate([parity[1:], [0]])
        if feedback:
            parity ^= gf.mul(feedback, g)
    return np.concatenate([msg, parity])


def _syndromes(code: RSCode, word: np.ndarray, gf: GF) -> np.ndarray:
    degrees = np.arange(code.n - 1, -1, -1)  # degree of each array position
    nz = word != 0
    syn = np.zeros(2 * code.t, dtype=np.int64)
    for j in range(2 * code.t):
        terms = gf.exp[(gf.log[word[nz]] + (code.fcr + j) * degrees[nz]) % gf.order]
        syn[j] = np.bitwise_xor.reduce(terms) if terms.size else 0
    return syn


def decode(code: RSCode, received):
    """Correct up to t symbol errors. Returns the corrected codeword, or None on failure.

    Failure means more errors than the code can fix were detected (or the result
    would not be a valid codeword). A pattern beyond t errors can occasionally be
    miscorrected to a different valid codeword; this is returned as if it were
    correct, exactly as a real decoder would.
    """
    _validate(code)
    gf = _field(code)
    word = np.asarray(received, dtype=np.int64).copy()
    if word.shape != (code.n,) or word.min() < 0 or word.max() >= gf.size:
        raise ValueError(f"received word must be {code.n} symbols in 0..{gf.size - 1}")
    syn = _syndromes(code, word, gf)
    if not syn.any():
        return word

    # Berlekamp-Massey: error locator polynomial, coefficients lowest degree first
    two_t = 2 * code.t
    C, B = [1], [1]
    L, m, b = 0, 1, 1
    for i in range(two_t):
        d = int(syn[i])
        for j in range(1, L + 1):
            if j < len(C) and i - j >= 0:
                d ^= int(gf.mul(C[j], syn[i - j]))
        if d == 0:
            m += 1
            continue
        coef = int(gf.mul(d, gf.inv(b)))
        update = [0] * m + [int(gf.mul(coef, x)) for x in B]
        size = max(len(C), len(update))
        new_C = [(C[j] if j < len(C) else 0) ^ (update[j] if j < len(update) else 0) for j in range(size)]
        if 2 * L <= i:
            B, b, L, m = C, d, i + 1 - L, 1
        else:
            m += 1
        C = new_C
    lam = np.array(C[: L + 1] + [0] * max(0, L + 1 - len(C)), dtype=np.int64)
    if L == 0 or L > code.t:
        return None

    # Chien search: Lambda(alpha^-i) = 0 marks an error at degree i
    degrees = np.arange(code.n)
    values = np.zeros(code.n, dtype=np.int64)
    for j, coef in enumerate(lam):
        if coef:
            values ^= gf.exp[(gf.log[coef] - j * degrees) % gf.order]
    err_degrees = degrees[values == 0]
    if err_degrees.size != L:
        return None

    # Forney: error magnitudes
    omega = np.zeros(two_t, dtype=np.int64)
    for i in range(two_t):
        acc = 0
        for j in range(min(i, L) + 1):
            acc ^= int(gf.mul(lam[j], syn[i - j]))
        omega[i] = acc
    for deg in err_degrees:
        num = 0
        for i, coef in enumerate(omega):
            if coef:
                num ^= int(gf.mul(coef, gf.pow_alpha(i * -int(deg))))
        den = 0
        for j in range(1, L + 1, 2):
            if lam[j]:
                den ^= int(gf.mul(lam[j], gf.pow_alpha((j - 1) * -int(deg))))
        if den == 0:
            return None
        magnitude = int(gf.mul(num, gf.inv(den)))
        magnitude = int(gf.mul(magnitude, gf.pow_alpha((1 - code.fcr) * int(deg))))
        word[code.n - 1 - int(deg)] ^= magnitude
    if _syndromes(code, word, gf).any():
        return None
    return word


def codeword_failure_probability(code: RSCode, symbol_error_probability) -> np.ndarray:
    """P(more than t symbol errors in one codeword) for independent symbol errors."""
    p = np.asarray(symbol_error_probability, dtype=float)
    return binom.sf(code.t, code.n, p)


def symbol_error_probability_from_ber(ber, bits_per_symbol: int = 10):
    """RS symbol error probability from a pre-FEC BER, assuming independent bit errors.

    Real links violate this: bit errors cluster (Gray-coded PAM4 puts a bit error in
    most symbol errors, and a DFE produces bursts). Clustering inside an RS symbol makes
    fewer RS symbols wrong than independence predicts, while bursts across symbols
    concentrate errors in some codewords. Compare with rs_symbol_errors_per_codeword on
    simulated link output before trusting this mapping.
    """
    return 1.0 - (1.0 - np.asarray(ber, dtype=float)) ** bits_per_symbol


def simulate_rs(code: RSCode, symbol_error_probability: float, n_codewords: int, seed: int = 0) -> dict:
    """Monte Carlo: random messages, i.i.d. symbol errors, real decoder.

    Returns counts of codeword failures (decoder failure or miscorrection) and of
    symbol errors before and after decoding.
    """
    if not 0.0 <= symbol_error_probability <= 1.0:
        raise ValueError("symbol_error_probability must be within [0, 1]")
    rng = np.random.default_rng(seed)
    gf = _field(code)
    pre = post = failures = miscorrected = 0
    for _ in range(n_codewords):
        msg = rng.integers(0, gf.size, code.k)
        cw = encode(code, msg)
        flips = rng.random(code.n) < symbol_error_probability
        noise = np.where(flips, rng.integers(1, gf.size, code.n), 0)
        received = cw ^ noise
        pre += int(flips.sum())
        out = decode(code, received)
        if out is None:
            failures += 1
            post += int(flips.sum())
        elif not np.array_equal(out, cw):
            failures += 1
            miscorrected += 1
            post += int(np.count_nonzero(out != cw))
    return {
        "n_codewords": n_codewords,
        "failures": failures,
        "miscorrected": miscorrected,
        "pre_fec_symbol_errors": pre,
        "post_fec_symbol_errors": post,
    }


def rs_symbol_errors_per_codeword(tx_symbols, decided_symbols, code: RSCode = KP4) -> np.ndarray:
    """Count Reed-Solomon symbol errors in each codeword of a simulated PAM4 link.

    The transmitted and decided PAM4 symbol streams are converted to Gray-coded bits, the
    bits are grouped into m-bit RS symbols, and consecutive groups of n RS symbols form
    codewords (a trailing partial codeword is dropped). A codeword fails when its count
    exceeds code.t. Unlike the independent-error formula this uses the real error
    pattern, so error bursts from a DFE show up.
    """
    from .signal import symbols_to_bits

    tx_bits = symbols_to_bits(tx_symbols)
    rx_bits = symbols_to_bits(decided_symbols)
    if tx_bits.shape != rx_bits.shape:
        raise ValueError("tx and decided symbol streams must have the same length")
    n_rs = tx_bits.size // code.m
    wrong = (tx_bits[: n_rs * code.m] != rx_bits[: n_rs * code.m]).reshape(n_rs, code.m).any(axis=1)
    n_cw = n_rs // code.n
    return wrong[: n_cw * code.n].reshape(n_cw, code.n).sum(axis=1)
