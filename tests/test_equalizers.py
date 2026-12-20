import numpy as np

from serdes_sim.equalizers import decision_feedback, ffe_output, slice_pam4
from serdes_sim.signal import LEVELS, bits_to_symbols, symbols_to_levels
from serdes_sim.prbs import prbs_bits


def test_slicer_thresholds_and_scale():
    y = [-5, -2.01, -1.99, -0.01, 0.01, 1.99, 2.01, 9]
    assert slice_pam4(y).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    # With scale 0.5 the thresholds move to -1, 0, +1.
    assert slice_pam4([-1.2, -0.9, 0.9, 1.2], scale=0.5).tolist() == [0, 1, 2, 3]


def test_ffe_output_is_causal_convolution_with_same_length():
    rx = np.array([1.0, 2.0, 3.0, 4.0])
    y = ffe_output(rx, [0.5, 0.25])
    assert y.tolist() == [0.5, 1.25, 2.0, 2.75]


def test_dfe_without_taps_equals_plain_slicer():
    y = np.array([-3.2, -0.4, 0.7, 2.9])
    decided, soft = decision_feedback(y, [])
    assert decided.tolist() == slice_pam4(y).tolist()
    assert np.array_equal(soft, y)


def test_dfe_cancels_known_postcursor_exactly():
    # rx[n] = a[n] + 0.5 * a[n-1]; feedback tap -0.5 removes the ISI given correct decisions.
    sym = bits_to_symbols(prbs_bits(7, 252))
    a = symbols_to_levels(sym).astype(float)
    rx = np.convolve(a, [1.0, 0.5])[: a.size]
    decided, soft = decision_feedback(rx, [-0.5])
    assert np.array_equal(decided, sym)
    assert np.allclose(soft, a)


def test_dfe_with_wrong_sign_makes_errors():
    sym = bits_to_symbols(prbs_bits(7, 252))
    a = symbols_to_levels(sym).astype(float)
    rx = np.convolve(a, [1.0, 0.5])[: a.size]
    decided, _ = decision_feedback(rx, [+0.5])
    assert not np.array_equal(decided, sym)


def test_dfe_uses_nominal_levels_for_feedback_even_with_scaled_slicer():
    sym = bits_to_symbols(prbs_bits(7, 252))
    a = symbols_to_levels(sym).astype(float)
    scale = 0.9
    rx = scale * np.convolve(a, [1.0, 0.5])[: a.size]
    # Signal is scaled by 0.9, so the post-cursor in rx is 0.45 per nominal level.
    decided, _ = decision_feedback(rx, [-0.45], scale=scale)
    assert np.array_equal(decided, sym)
    assert LEVELS.tolist() == [-3, -1, 1, 3]
