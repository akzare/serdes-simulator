import numpy as np
import pytest

from serdes_sim.eye import electrical_eye_snr_db, eye_heights, soft_level_stats


def test_stats_recover_known_gaussian_clusters():
    rng = np.random.default_rng(0)
    sym = rng.integers(0, 4, 200_000)
    levels = np.array([-3.0, -1.0, 1.0, 3.0])
    soft = levels[sym] + rng.normal(0, 0.2, sym.size)
    means, stds = soft_level_stats(soft, sym)
    assert np.allclose(means, levels, atol=0.01)
    assert np.allclose(stds, 0.2, atol=0.005)


def test_eye_heights_match_closed_form():
    heights = eye_heights([-3, -1, 1, 3], [0.2, 0.2, 0.2, 0.2], n_sigma=3.0)
    assert np.allclose(heights, 2.0 - 6 * 0.2)


def test_electrical_eye_snr_matches_the_declared_formula():
    snr = electrical_eye_snr_db([-3, -1, 1, 3], [0.1, 0.2, 0.3, 0.4])
    expected = 10 * np.log10(0.5 * np.diff([-3, -1, 1, 3]) ** 2 / np.array([0.05, 0.13, 0.25]))
    assert np.allclose(snr, expected)


def test_electrical_eye_snr_rejects_invalid_level_statistics():
    with pytest.raises(ValueError):
        electrical_eye_snr_db([-3, -1, 1, 1], [0.1] * 4)
    with pytest.raises(ValueError):
        electrical_eye_snr_db([-3, -1, 1, 3], [0.1, -0.1, 0.1, 0.1])


def test_closed_eye_is_negative():
    assert eye_heights([-3, -1, 1, 3], [0.5] * 4, n_sigma=3.0).max() < 0


def test_needs_samples_of_every_level():
    with pytest.raises(ValueError):
        soft_level_stats(np.zeros(4), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError):
        soft_level_stats(np.zeros(3), np.zeros(4, dtype=int))


def test_eye_heights_with_unequal_spreads_match_hand_calculation():
    # eye0 = (-1 - 0.2) - (-3 + 0.1) = 1.7, eye1 = (1 - 0.3) - (-1 + 0.2) = 1.5,
    # eye2 = (3 - 0.4) - (1 + 0.3) = 1.3 (n_sigma = 1)
    heights = eye_heights([-3, -1, 1, 3], [0.1, 0.2, 0.3, 0.4], n_sigma=1.0)
    assert np.allclose(heights, [1.7, 1.5, 1.3])


def test_oversampled_pulse_is_the_response_to_a_one_ui_rectangle():
    from serdes_sim.eye import oversampled_pulse

    p = oversampled_pulse([0.5, 0.25], 4)
    assert np.allclose(p, np.convolve([0.5, 0.25], np.ones(4)))
    with pytest.raises(ValueError):
        oversampled_pulse([1.0], 0)


def test_symbol_spaced_taps_are_placed_on_the_oversampled_grid():
    from serdes_sim.eye import symbol_spaced_to_oversampled

    up = symbol_spaced_to_oversampled([1.0, 0.5, 0.25], 3)
    assert up.tolist() == [1.0, 0, 0, 0.5, 0, 0, 0.25]


def test_clean_flat_channel_eye_has_exactly_the_four_levels_at_the_decision_instant():
    from serdes_sim.eye import eye_traces, oversampled_pulse

    rng = np.random.default_rng(0)
    levels = rng.choice([-3.0, -1.0, 1.0, 3.0], size=5000)
    traces = eye_traces(levels, oversampled_pulse([1.0], 8), 8, n_ui=2, skip=8)
    assert traces.shape[1] == 16
    assert set(np.unique(traces[:, 8])) == {-3.0, -1.0, 1.0, 3.0}


def test_eye_traces_noise_is_seeded_and_changes_the_samples():
    from serdes_sim.eye import eye_traces, oversampled_pulse

    levels = np.tile([-3.0, 1.0, 3.0, -1.0], 500)
    clean = eye_traces(levels, oversampled_pulse([1.0], 4), 4)
    a = eye_traces(levels, oversampled_pulse([1.0], 4), 4, noise_sigma=0.1, rng=np.random.default_rng(1))
    b = eye_traces(levels, oversampled_pulse([1.0], 4), 4, noise_sigma=0.1, rng=np.random.default_rng(1))
    assert np.array_equal(a, b) and not np.allclose(a, clean)


def test_eye_heights_with_unequal_spreads_match_hand_calculation():
    # eye0 = (-1 - 0.2) - (-3 + 0.1) = 1.7, eye1 = (1 - 0.3) - (-1 + 0.2) = 1.5,
    # eye2 = (3 - 0.4) - (1 + 0.3) = 1.3 (n_sigma = 1)
    heights = eye_heights([-3, -1, 1, 3], [0.1, 0.2, 0.3, 0.4], n_sigma=1.0)
    assert np.allclose(heights, [1.7, 1.5, 1.3])
