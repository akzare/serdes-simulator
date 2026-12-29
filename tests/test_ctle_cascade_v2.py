"""Tests for the v2 CTLE catalog and receiver responses (ctle_cascade_v2.py)."""

import numpy as np
import pytest

from serdes_sim.ctle import ctle_analog
from serdes_sim.ctle_cascade import cascade_folded_noise_psd, three_stage_ctle_catalog
from serdes_sim.ctle_cascade_v2 import (
    CATALOG_VERSION_V2,
    SHELF_DEPTH_DB,
    V1_REFERENCE_INDEX,
    ShelfSetting,
    afe_analog,
    analog_response,
    candidate_response,
    center_candidate,
    ctle_v2_catalog,
    filtered_impulse,
    folded_noise_psd_v2,
    noise_shaping_taps_v2,
    rectangle_pulse,
    v1_reference_candidate,
)


def _db(value):
    # Magnitude of a complex response in dB.
    return 20 * np.log10(np.abs(value))


def _flat(frequencies):
    # An all-pass response of 1 at every frequency.
    return np.ones_like(frequencies, dtype=complex)


def test_catalog_has_625_unique_candidates_and_its_first_125_are_v1():
    catalog = ctle_v2_catalog()
    ids = [candidate.candidate_id for candidate in catalog]
    # 5 shelf codes x 125 v1 tuples, every ID different.
    assert len(catalog) == 625
    assert len(set(ids)) == 625
    assert ids[0] == "ctle-S0-L0-M0-H0"
    assert ids[-1] == "ctle-S4-L4-M4-H4"
    # Shelf-major order: the first 125 entries are the v1 catalog with the shelf off.
    v1_catalog = three_stage_ctle_catalog()
    assert all(c.shelf.index == 0 and c.ctle == v1 for c, v1 in zip(catalog[:125], v1_catalog))
    # include_shelf=False returns exactly those 125 entries.
    assert ctle_v2_catalog(include_shelf=False) == catalog[:125]
    assert CATALOG_VERSION_V2 == "ml-equalizer-3stage-sim-v2"


def test_reference_and_center_candidates_sit_where_expected():
    catalog = ctle_v2_catalog()
    # The v1 reference is L2-M2-H2 with the shelf off, at v1's position 62.
    assert v1_reference_candidate().candidate_id == "ctle-S0-L2-M2-H2"
    assert catalog[V1_REFERENCE_INDEX] == v1_reference_candidate()
    # The 625 catalog's center also uses the middle shelf code (S2).
    assert center_candidate().candidate_id == "ctle-S2-L2-M2-H2"
    assert catalog[2 * 125 + V1_REFERENCE_INDEX] == center_candidate()


def test_shelf_gain_is_minus_its_depth_at_dc_and_about_zero_db_at_nyquist():
    for index, depth in enumerate(SHELF_DEPTH_DB):
        shelf = ShelfSetting(index, depth, 0.008)
        # Response at DC and at 0.5 cycles/UI (Nyquist), far above the pole.
        dc, nyquist = analog_response(*shelf.analog(), [0.0, 0.5])
        assert _db(dc) == pytest.approx(-depth, abs=1e-9)
        assert _db(nyquist) == pytest.approx(0.0, abs=0.01)
        # The pole sits `depth` dB above the zero.
        assert shelf.fp == pytest.approx(0.008 * 10 ** (depth / 20))
    # Depth 0 is exactly H(s) = 1, so shelf-0 candidates reproduce v1.
    numerator, denominator = ShelfSetting(0, 0.0, 0.008).analog()
    assert numerator.tolist() == [1.0]
    assert denominator.tolist() == [1.0]


@pytest.mark.parametrize(
    "values",
    [
        dict(index=5, depth_db=1.0, fz=0.01),  # code outside 0..4
        dict(index=True, depth_db=1.0, fz=0.01),  # a boolean is not a code
        dict(index=1, depth_db=-1.0, fz=0.01),  # negative depth would boost DC
        dict(index=1, depth_db=1.0, fz=0.0),  # the zero must be above 0 Hz
        dict(index=1, depth_db=np.nan, fz=0.01),  # NaN is rejected
    ],
)
def test_shelf_setting_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        ShelfSetting(**values)


def test_normalized_controls_put_the_shelf_depth_first():
    # Shelf code 3 (4.5 dB) combined with v1 tuple number 7.
    candidate = ctle_v2_catalog()[3 * 125 + 7]
    controls = candidate.normalized_controls
    # Shelf depth as a fraction of the deepest setting, then the unchanged v1 controls.
    assert controls[0] == pytest.approx(4.5 / 6.0)
    assert controls[1:] == candidate.ctle.normalized_controls
    assert all(0.0 <= value <= 1.0 for value in controls)


def test_afe_is_a_unit_gain_low_pass_with_its_3db_point_at_the_bandwidth():
    dc, corner = analog_response(*afe_analog(0.75), [0.0, 0.75])
    # Unit gain at DC, -3.01 dB at the bandwidth (norm="mag").
    assert abs(dc) == pytest.approx(1.0)
    assert _db(corner) == pytest.approx(-3.0103, abs=1e-3)
    # A bandwidth must be finite and positive.
    for bad in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError):
            afe_analog(bad)


def test_negative_frequencies_give_the_complex_conjugate():
    frequencies = np.array([0.1, 0.3, 0.7])
    candidate = ctle_v2_catalog()[400]
    # A real filter: H(-f) = conj(H(f)), needed on a full FFT grid.
    positive = candidate_response(candidate, frequencies)
    negative = candidate_response(candidate, -frequencies)
    assert np.allclose(negative, np.conj(positive))


def test_candidate_response_is_the_product_of_shelf_stages_and_afe():
    candidate = ctle_v2_catalog()[2 * 125 + 31]
    frequencies = np.linspace(-2.0, 2.0, 41)
    # Build the expected product by hand: shelf, then the three v1 stages.
    expected = analog_response(*candidate.shelf.analog(), frequencies)
    for stage in (candidate.ctle.low, candidate.ctle.mid, candidate.ctle.high):
        expected = expected * analog_response(*ctle_analog(stage.fz, stage.fp1, stage.fp2), frequencies)
    # Without the AFE the response is just that product ...
    assert np.allclose(candidate_response(candidate, frequencies, afe_bandwidth=None), expected)
    # ... and the AFE multiplies in on top.
    afe = analog_response(*afe_analog(0.75), frequencies)
    assert np.allclose(candidate_response(candidate, frequencies, afe_bandwidth=0.75), expected * afe)


def test_folded_noise_psd_equals_v1_when_shelf_and_afe_are_off():
    catalog = ctle_v2_catalog()
    # Strongest, reference and weakest v1 tuples, all with the shelf off.
    for index in (0, V1_REFERENCE_INDEX, 124):
        candidate = catalog[index]
        v2 = folded_noise_psd_v2(candidate, samples_per_ui=16, n_fft=512, afe_bandwidth=None)
        v1 = cascade_folded_noise_psd(candidate.ctle, samples_per_ui=16, n_fft=512)
        assert np.allclose(v2, v1, rtol=1e-10, atol=1e-14)


def test_afe_removes_noise_that_would_alias_from_far_above_nyquist():
    candidate = ctle_v2_catalog()[V1_REFERENCE_INDEX]
    without_afe = folded_noise_psd_v2(candidate, 16, 512, afe_bandwidth=None)
    with_afe = folded_noise_psd_v2(candidate, 16, 512, afe_bandwidth=0.75)
    # A low-pass can only remove noise, at every frequency ...
    assert np.all(with_afe <= without_afe + 1e-15)
    # ... and here it removes about 40% of the folded noise power.
    assert with_afe.mean() < 0.7 * without_afe.mean()


def test_noise_taps_are_read_only_and_carry_the_folded_noise_power():
    candidate = ctle_v2_catalog()[V1_REFERENCE_INDEX]
    taps = noise_shaping_taps_v2(candidate, 16, 256, 4096, 0.75)
    assert taps.shape == (256,)
    # The cached array is shared between calls, so it must not be writable.
    assert not taps.flags.writeable
    with pytest.raises(ValueError):
        taps[0] = 1.0
    # Parseval: unit white noise through the taps has the variance of the PSD,
    # i.e. the PSD's mean over the full frequency circle.
    psd = folded_noise_psd_v2(candidate, 16, 4096, 0.75)
    full_circle_mean = (psd[0] + 2 * psd[1:-1].sum() + psd[-1]) / 4096
    assert np.sum(taps**2) == pytest.approx(full_circle_mean, rel=1e-6)


def test_filtered_impulse_delays_by_lead_ui():
    # A smooth Gaussian pulse: no energy near the (zeroed) Nyquist bin.
    impulse = np.exp(-0.5 * ((np.arange(256) - 40) / 6.0) ** 2)
    shifted = filtered_impulse(impulse, _flat, samples_per_ui=16, n_fft=1024, lead_ui=2)
    # 2 UI = 32 samples at 16 samples per UI.
    assert np.allclose(shifted[32 : 32 + 256], impulse, atol=1e-9)
    assert np.allclose(shifted[:32], 0.0, atol=1e-9)


def test_filtered_impulse_upsampling_keeps_the_dc_gain_and_the_original_samples():
    rng = np.random.default_rng(0)
    impulse = np.convolve(rng.normal(size=64), np.hanning(16))
    coarse = filtered_impulse(impulse, _flat, 16, 512, lead_ui=0)
    fine = filtered_impulse(impulse, _flat, 16, 512, lead_ui=0, upsample=4)
    # 4x more samples that still sum to the DC gain ...
    assert fine.size == 4 * coarse.size
    assert fine.sum() == pytest.approx(coarse.sum())
    # ... and every 4th fine sample, times 4, is the original-grid sample.
    assert np.allclose(4 * fine[::4], coarse, atol=1e-12)


def test_rectangle_pulse_equals_convolution_with_ones():
    rng = np.random.default_rng(1)
    impulse = rng.normal(size=300)
    for samples in (1, 16, 64):
        assert np.allclose(rectangle_pulse(impulse, samples), np.convolve(impulse, np.ones(samples)))
