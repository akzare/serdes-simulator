import numpy as np
import pytest

from serdes_sim.fixed_point import lsb, quantize


def test_values_land_on_the_grid_and_error_is_at_most_half_an_lsb():
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.7, 0.7, 1000)  # inside the representable range of every width tested
    for bits in (3, 5, 8):
        q = quantize(x, bits, full_scale=1.0)
        step = lsb(bits, 1.0)
        assert np.allclose(q / step, np.rint(q / step))
        assert np.max(np.abs(q - x)) <= step / 2 + 1e-12


def test_saturates_at_the_two_ends():
    q = quantize([-5.0, 5.0], bits=4, full_scale=2.0)
    assert q[0] == -2.0
    assert abs(q[1] - (2.0 - lsb(4, 2.0))) < 1e-12


def test_error_shrinks_as_bits_increase():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, 5000)
    errors = [np.max(np.abs(quantize(x, b, 2.0) - x)) for b in (3, 4, 6, 8, 12)]
    assert errors == sorted(errors, reverse=True)


def test_known_values():
    # 3 bits, full scale 1: lsb = 0.25, range [-1, 0.75]
    assert quantize([0.3, 0.9, -0.62], 3, 1.0).tolist() == [0.25, 0.75, -0.5]


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        quantize([0.1], 1)
    with pytest.raises(ValueError):
        quantize([0.1], 4, full_scale=0.0)
    with pytest.raises(ValueError):
        lsb(1, 1.0)
