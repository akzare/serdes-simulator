import numpy as np
import pytest
from scipy.signal import freqz

from serdes_sim.ctle_cascade import (
    CtleStageSetting,
    apply_ctle_cascade,
    cascade_folded_noise_psd,
    cascade_noise_shaping_taps,
    center_ctle_candidate,
    three_stage_ctle_catalog,
)


def test_catalog_has_all_stable_tuples_and_physical_descriptors():
    catalog = three_stage_ctle_catalog()
    ids = [candidate.candidate_id for candidate in catalog]

    assert len(catalog) == 125
    assert ids == sorted(ids)
    assert len(set(ids)) == 125
    assert center_ctle_candidate().candidate_id == "ctle-L2-M2-H2"
    assert np.allclose(center_ctle_candidate().normalized_controls, (0.5, 0.5, 0.5))
    assert all(
        stage.fz < stage.fp1 < stage.fp2
        for candidate in catalog
        for stage in (candidate.low, candidate.mid, candidate.high)
    )


def test_stage_setting_rejects_invalid_pole_zero_order():
    with pytest.raises(ValueError):
        CtleStageSetting(0, 0.2, 0.1, 0.5)


def test_cascade_preserves_dc_gain_without_normalizing_the_impulse():
    impulse = np.zeros(4096)
    impulse[0] = 1.0
    response = apply_ctle_cascade(impulse, center_ctle_candidate(), 16)

    assert abs(response.sum() - 1.0) < 1e-3


def test_cascade_noise_model_returns_finite_psd_and_spectral_factor():
    candidate = center_ctle_candidate()
    psd = cascade_folded_noise_psd(candidate, samples_per_ui=16, n_fft=512)
    taps = cascade_noise_shaping_taps(candidate, samples_per_ui=16, n_taps=32, n_fft=512)
    frequencies = np.fft.rfftfreq(512, d=1.0)
    _, response = freqz(taps, worN=2 * np.pi * frequencies)

    assert psd.shape == (257,)
    assert np.all(np.isfinite(psd)) and np.all(psd > 0)
    assert taps.shape == (32,)
    assert np.all(np.isfinite(taps))
    assert np.allclose(np.abs(response) ** 2, psd, rtol=1e-5, atol=1e-8)
