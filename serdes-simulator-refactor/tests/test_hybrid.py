import numpy as np
import pytest

from serdes_sim.hybrid import lms_mlse_hybrid
from serdes_sim.link import received_samples
from serdes_sim.signal import bits_to_symbols, symbols_to_levels

CHANNEL = np.array([0.1, 1.0, 0.35, -0.15])  # the channel of the original notebook's hybrid experiment
CURSOR = 1


def _data(sigma, n=60_000, seed=1, channel=CHANNEL):
    rng = np.random.default_rng(seed)
    lv = symbols_to_levels(bits_to_symbols(rng.integers(0, 2, 2 * n))).astype(float)
    return lv, received_samples(lv, channel, sigma, rng)


def test_every_receiver_is_exact_on_a_noise_free_isi_channel():
    lv, rx = _data(0.0, n=8000)
    for kwargs in (
        dict(n_pre=2, n_post=6, memory=2, response="estimate"),
        dict(n_pre=2, n_post=6, memory=2, response="cascade", channel=CHANNEL),
        dict(use_ffe=False, memory=3, response="channel", channel=CHANNEL),
        dict(use_ffe=False, memory=3, response="estimate"),
    ):
        r = lms_mlse_hybrid(rx, lv, CURSOR, train_symbols=2000, **kwargs)
        assert r.ber_mlse == 0.0, kwargs
    r = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=6, memory=2, train_symbols=2000)
    assert r.ber_slicer == 0.0  # the slicer after the FFE is also exact here


def test_scoring_is_out_of_sample_and_aligned():
    lv, rx = _data(0.3, n=20_000)
    r = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=4, memory=2, train_symbols=5000)
    assert r.train_end == 5000
    assert r.soft.size == r.tx_symbols.size == r.slicer_decisions.size == r.mlse_decisions.size
    assert r.delay == CURSOR + 2
    assert r.tx_symbols.size <= 20_000 - 5000
    # decisions follow the data: with moderate noise most scored symbols are right
    assert np.mean(r.mlse_decisions == r.tx_symbols) > 0.95


def test_cascade_response_is_the_channel_convolved_with_the_trained_ffe():
    lv, rx = _data(0.1, n=20_000)
    r = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=4, memory=2, train_symbols=6000, response="cascade", channel=CHANNEL)
    main = CURSOR + 2
    assert np.allclose(r.response, np.convolve(CHANNEL, r.ffe)[main : main + 3])
    assert abs(r.response[0] - 1.0) < 0.2  # an FFE aims at a unit main cursor


def test_applying_the_raw_channel_after_an_ffe_is_a_mismatch_and_costs_errors():
    lv, rx = _data(0.3)
    good = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=4, memory=3, train_symbols=10_000, response="cascade", channel=CHANNEL)
    mismatch = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=4, memory=3, train_symbols=10_000, response="channel", channel=CHANNEL)
    assert mismatch.ber_mlse > 10 * good.ber_mlse
    assert mismatch.ber_mlse > 0.05


def test_detector_on_the_raw_samples_with_the_true_channel_is_the_maximum_likelihood_receiver():
    lv, rx = _data(0.3, n=100_000, seed=2)
    ml = lms_mlse_hybrid(rx, lv, CURSOR, train_symbols=10_000, use_ffe=False, memory=3, response="channel", channel=CHANNEL)
    ffe = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=4, memory=2, train_symbols=10_000)
    assert ml.ber_mlse < ffe.ber_slicer / 5  # noise enhancement of the equalizer is avoided
    assert ml.ber_mlse < ffe.ber_mlse / 5
    # the same detector with an *estimated* response comes close to the known-channel optimum
    est = lms_mlse_hybrid(rx, lv, CURSOR, train_symbols=10_000, use_ffe=False, memory=3, response="estimate")
    assert est.ber_mlse < 2.0 * ml.ber_mlse + 1e-4
    assert np.allclose(est.response, CHANNEL, atol=0.02)
    assert ml.ber_slicer > 20 * ml.ber_mlse  # a plain slicer on the raw samples is far worse still


def test_target_mode_trains_the_ffe_towards_the_partial_response_and_uses_it():
    lv, rx = _data(0.0, n=8000)
    r = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=6, memory=1, train_symbols=2000, response="target", target=(1.0, 0.5))
    assert np.allclose(r.response, [1.0, 0.5])
    assert r.ber_mlse == 0.0
    cascade = np.convolve(CHANNEL, r.ffe)
    assert np.allclose(cascade[CURSOR + 2 : CURSOR + 4], [1.0, 0.5], atol=0.05)


def test_nlms_adaptation_reaches_a_comparable_result():
    lv, rx = _data(0.2, n=40_000)
    ls = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=4, memory=2, train_symbols=12_000, adaptation="ls")
    nl = lms_mlse_hybrid(rx, lv, CURSOR, n_pre=2, n_post=4, memory=2, train_symbols=12_000, adaptation="nlms", mu=0.02)
    assert nl.ber_mlse < 5 * ls.ber_mlse + 2e-3


def test_invalid_arguments_raise():
    lv, rx = _data(0.1, n=3000)
    base = dict(cursor=CURSOR, train_symbols=800)
    for kwargs in (
        dict(response="best"),
        dict(response="cascade"),  # needs the channel
        dict(response="channel"),
        dict(response="target"),  # needs a target
        dict(response="estimate", target=(1.0, 0.5)),  # target with another mode
        dict(adaptation="rls"),
        dict(memory=-1),
        dict(train_symbols=10),  # too few training symbols
        dict(train_symbols=2995),  # nothing left to score
    ):
        merged = {**base, **kwargs}
        with pytest.raises(ValueError):
            lms_mlse_hybrid(rx, lv, merged.pop("cursor"), **merged)
