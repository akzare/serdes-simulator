import numpy as np
import pytest

from serdes_sim.fec import (
    GF,
    KP4,
    RSCode,
    codeword_failure_probability,
    decode,
    encode,
    generator_polynomial,
    rs_symbol_errors_per_codeword,
    simulate_rs,
    symbol_error_probability_from_ber,
)
from serdes_sim.metrics import ber_confidence_interval

SMALL = RSCode(n=15, k=9, m=4, primitive_poly=0b10011, fcr=1)  # t = 3, tiny field for exhaustive-style tests


def _corrupt(cw, n_errors, rng, q):
    r = cw.copy()
    pos = rng.choice(cw.size, n_errors, replace=False)
    r[pos] ^= rng.integers(1, q, n_errors)
    return r


def test_field_tables_are_consistent():
    gf = GF(4, 0b10011)
    assert sorted(gf.exp[:15].tolist()) == list(range(1, 16))  # alpha generates every non-zero element
    for a in range(1, 16):
        assert int(gf.mul(a, gf.inv(a))) == 1
    assert int(gf.mul(0, 7)) == 0
    with pytest.raises(ValueError):
        GF(4, 0b10001)  # x^4 + 1 is not primitive


def test_generator_polynomial_has_the_required_roots():
    gf = GF(SMALL.m, SMALL.primitive_poly)
    g = generator_polynomial(SMALL)
    assert g.size == 2 * SMALL.t + 1 and g[0] == 1
    for i in range(2 * SMALL.t):
        x = int(gf.pow_alpha(SMALL.fcr + i))
        acc = 0
        for coef in g:  # Horner evaluation
            acc = int(gf.mul(acc, x)) ^ int(coef)
        assert acc == 0, i


def test_encode_is_systematic_and_codewords_have_zero_syndromes():
    rng = np.random.default_rng(0)
    msg = rng.integers(0, 16, SMALL.k)
    cw = encode(SMALL, msg)
    assert np.array_equal(cw[: SMALL.k], msg)
    assert np.array_equal(decode(SMALL, cw), cw)


def test_corrects_every_pattern_up_to_t_errors():
    rng = np.random.default_rng(1)
    for n_errors in range(1, SMALL.t + 1):
        for _ in range(200):
            cw = encode(SMALL, rng.integers(0, 16, SMALL.k))
            out = decode(SMALL, _corrupt(cw, n_errors, rng, 16))
            assert out is not None and np.array_equal(out, cw), n_errors


def test_beyond_t_errors_never_returns_the_original_and_is_mostly_flagged():
    rng = np.random.default_rng(2)
    flagged = wrong = 0
    for _ in range(300):
        cw = encode(SMALL, rng.integers(0, 16, SMALL.k))
        out = decode(SMALL, _corrupt(cw, SMALL.t + 1, rng, 16))
        if out is None:
            flagged += 1
        else:
            assert not np.array_equal(out, cw)  # miscorrection lands on a different codeword
            wrong += 1
    assert flagged > 200 and flagged + wrong == 300


def test_kp4_parameters_and_correction_capability():
    assert (KP4.n, KP4.k, KP4.m, KP4.t) == (544, 514, 10, 15)
    rng = np.random.default_rng(3)
    cw = encode(KP4, rng.integers(0, 1024, KP4.k))
    assert np.array_equal(decode(KP4, _corrupt(cw, 15, rng, 1024)), cw)
    assert decode(KP4, _corrupt(cw, 16, rng, 1024)) is None
    assert decode(KP4, _corrupt(cw, 25, rng, 1024)) is None


def test_failure_probability_formula_matches_a_real_decoder_monte_carlo():
    p = 0.02  # ~10.9 symbol errors per 544-symbol codeword
    sim = simulate_rs(KP4, p, n_codewords=300, seed=5)
    lo, hi = ber_confidence_interval(sim["failures"], sim["n_codewords"], confidence=0.99)
    predicted = float(codeword_failure_probability(KP4, p))
    assert lo <= predicted <= hi, (predicted, lo, hi)
    assert sim["pre_fec_symbol_errors"] > 0


def test_fec_removes_all_errors_when_the_channel_is_good_enough():
    sim = simulate_rs(KP4, 0.005, n_codewords=60, seed=6)  # ~2.7 errors per codeword on average
    assert sim["failures"] == 0 and sim["post_fec_symbol_errors"] == 0
    assert sim["pre_fec_symbol_errors"] > 100


def test_failure_probability_is_monotone_and_ber_mapping():
    p = np.array([0.001, 0.01, 0.02, 0.03])
    f = codeword_failure_probability(KP4, p)
    assert np.all(np.diff(f) > 0) and f[0] < 1e-12 and f[-1] > 0.4
    assert abs(float(symbol_error_probability_from_ber(1e-3)) - (1 - (1 - 1e-3) ** 10)) < 1e-15


def test_symbol_error_counts_per_codeword_follow_the_error_pattern():
    code = RSCode(n=4, k=2, m=4, primitive_poly=0b10011)  # 4 RS symbols of 4 bits = 8 PAM4 symbols per codeword
    tx = np.zeros(8 * 3 + 3, dtype=np.uint8)  # three codewords plus a partial one that is dropped
    rx = tx.copy()
    rx[0] = 1  # codeword 0: one wrong bit in RS symbol 0
    rx[2] = 3  # codeword 0: another RS symbol (PAM4 symbols 0-1 hold bits 0-3, 2-3 hold bits 4-7)
    rx[9] = 2  # codeword 1: one RS symbol
    rx[8 * 2 + 7] = 1  # codeword 2: last PAM4 symbol
    rx[-1] = 3  # partial codeword: ignored
    assert rs_symbol_errors_per_codeword(tx, rx, code).tolist() == [2, 1, 1]
    with pytest.raises(ValueError):
        rs_symbol_errors_per_codeword(tx, rx[:-1], code)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        encode(SMALL, [0] * 5)
    with pytest.raises(ValueError):
        decode(SMALL, [0] * 10)
    with pytest.raises(ValueError):
        encode(RSCode(n=20, k=10, m=4, primitive_poly=0b10011), [0] * 10)  # n too long
    with pytest.raises(ValueError):
        simulate_rs(SMALL, 1.5, 1)
