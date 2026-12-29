import numpy as np
import pytest

from serdes_sim.eye import (
    electrical_eye_snr_db,
    eye_heights,
    histogram_ltp,
    soft_level_stats,
)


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


def test_histogram_ltp_reports_separated_unequal_levels_and_censors_empty_valleys():
    rng = np.random.default_rng(12)
    samples = np.concatenate(
        [
            rng.normal(center, 0.12, count)
            for center, count in zip((-9.0, -3.0, 3.0, 9.0), (2000, 3000, 4000, 5000))
        ]
    )

    result = histogram_ltp(samples)

    assert result.valid
    assert result.per_eye_db is not None
    assert result.minimum_eye_db is not None
    assert len(result.peak_counts) == 4
    assert len(result.valley_counts) == 3
    assert all(result.censored_eyes)
    assert result.minimum_eye_db == 60.0
    assert result.valley_counts == (0, 0, 0)


@pytest.mark.parametrize(
    "samples,reason",
    [
        (np.zeros(1000), "fewer than four distinct histogram peaks"),
        (
            np.concatenate(
                [
                    np.random.default_rng(20 + i).normal(center, 0.12, 2000)
                    for i, center in enumerate((-12.0, -6.0, 0.0, 6.0, 12.0))
                ]
            ),
            "additional histogram peaks make the level assignment ambiguous",
        ),
        (np.array([-33.0, -1.0, 1.0, 33.0]), "samples fall outside the fixed histogram range"),
    ],
)
def test_histogram_ltp_marks_missing_ambiguous_and_out_of_range_data_invalid(samples, reason):
    result = histogram_ltp(samples)

    assert not result.valid
    assert result.invalid_reason == reason
    assert result.per_eye_db is None
    if "ambiguous" in reason:
        assert len(result.peak_counts) == 5
        assert len(result.valley_counts) == 4


def test_histogram_ltp_rejects_overlapping_levels():
    rng = np.random.default_rng(7)
    samples = np.concatenate(
        [rng.normal(center, 2.5, 4000) for center in (-1.5, -0.5, 0.5, 1.5)]
    )

    result = histogram_ltp(samples)

    assert not result.valid
    assert result.invalid_reason in (
        "fewer than four distinct histogram peaks",
        "additional histogram peaks make the level assignment ambiguous",
    )


def test_histogram_ltp_uses_raw_peak_and_valley_counts():
    rng = np.random.default_rng(42)
    samples = np.concatenate(
        [rng.normal(center, 0.7, 30_000) for center in (-6.0, -2.0, 2.0, 6.0)]
    )

    result = histogram_ltp(samples)

    assert result.valid
    assert result.per_eye_db is not None
    expected = [
        10 * np.log10(min(result.peak_counts[i : i + 2]) / result.valley_counts[i])
        for i in range(3)
    ]
    assert all(count > 0 for count in result.valley_counts)
    assert np.allclose(result.per_eye_db, expected)
    assert not any(result.censored_eyes)


def test_histogram_ltp_average_rule_uses_the_mean_of_neighboring_peaks():
    rng = np.random.default_rng(7)
    # Unequal level populations, so the "minimum" and "average" rules differ.
    samples = np.concatenate(
        [
            rng.normal(center, 0.7, count)
            for center, count in ((-6.0, 20_000), (-2.0, 40_000), (2.0, 30_000), (6.0, 30_000))
        ]
    )
    minimum = histogram_ltp(samples)
    average = histogram_ltp(samples, peak_rule="average")
    assert minimum.valid and average.valid
    # Same histogram, so the same peaks and valleys under both rules.
    assert average.peak_counts == minimum.peak_counts
    assert average.valley_counts == minimum.valley_counts
    # CMIS: LTP_i = (P_i + P_(i+1)) / (2 V_i).
    expected = [
        10 * np.log10(0.5 * (average.peak_counts[i] + average.peak_counts[i + 1]) / average.valley_counts[i])
        for i in range(3)
    ]
    assert np.allclose(average.per_eye_db, expected)
    # The mean of two peaks is never below the smaller one.
    assert all(a >= m for a, m in zip(average.per_eye_db, minimum.per_eye_db))
    # Only the two documented rules are accepted.
    with pytest.raises(ValueError):
        histogram_ltp(samples, peak_rule="median")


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
