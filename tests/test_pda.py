import numpy as np
import pytest

from serdes_sim.eye import eye_traces, symbol_spaced_to_oversampled
from serdes_sim.pda import exhaustive_eye_heights, isi_summary, worst_case_eye_height


def test_closed_form_value():
    # opening = 2*1 - 6*(0.1 + 0.05) = 1.1
    assert abs(worst_case_eye_height([1.0, 0.1, 0.05], 0) - 1.1) < 1e-12


def test_matches_exhaustive_enumeration_for_random_pulses():
    rng = np.random.default_rng(0)
    for _ in range(25):
        n = int(rng.integers(2, 6))
        cursor = int(rng.integers(0, n))
        p = rng.normal(0, 0.25, n)
        p[cursor] = 1.0
        exact = exhaustive_eye_heights(p, cursor)
        assert np.allclose(exact, exact[0]), "all three PAM4 eyes share the same worst-case opening"
        assert abs(exact[0] - worst_case_eye_height(p, cursor)) < 1e-9


def test_open_only_when_isi_below_one_third_of_main_cursor():
    assert worst_case_eye_height([1.0, 0.33], 0) > 0
    assert worst_case_eye_height([1.0, 0.34], 0) < 0


def test_isi_summary():
    s = isi_summary([0.1, 1.0, 0.3, -0.1], 1)
    assert s["main"] == 1.0
    assert abs(s["pre_sum"] - 0.1) < 1e-12
    assert abs(s["post_sum"] - 0.4) < 1e-12
    assert abs(s["isi_ratio"] - 0.5) < 1e-12


def test_oversampled_eye_decision_samples_reproduce_peak_distortion_bound():
    # Build the waveform on an oversampled grid and read the decision sample of every symbol;
    # with every 4-symbol pattern present, the worst-case opening equals the PDA value.
    taps = np.array([0.1, 1.0, 0.3, 0.1])
    sps = 8
    rng = np.random.default_rng(1)
    levels = rng.choice([-3.0, -1.0, 1.0, 3.0], size=200_000)
    traces = eye_traces(levels, symbol_spaced_to_oversampled(taps, sps), sps, n_ui=2, skip=16)
    center = traces[:, sps]  # column n_ui*sps//2
    m = np.arange(16, 16 + center.size)
    lo_hi = [(center[levels[m] == lv].min(), center[levels[m] == lv].max()) for lv in (-3.0, -1.0, 1.0, 3.0)]
    heights = [lo_hi[i + 1][0] - lo_hi[i][1] for i in range(3)]
    assert np.allclose(heights, worst_case_eye_height(taps, 1), atol=1e-9)
    assert np.allclose(heights, exhaustive_eye_heights(taps, 1), atol=1e-9)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        worst_case_eye_height([1.0], 3)
    with pytest.raises(ValueError):
        isi_summary([0.0, 0.0], 0)
    with pytest.raises(ValueError):
        exhaustive_eye_heights(np.ones(12), 0)
