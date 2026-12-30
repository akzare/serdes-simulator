"""Tests for the Stage 1b model terms (benchmark ml-equalizer-3stage-sim-v2b).

Covered here: the 1715-candidate catalog and its coarse grid, PVT corners,
the sigma_HF entry point, fractional reflections, the TX FFE, RLM and TX
noise, the drifting aggressor clock, random jitter, and the rule that every
term switched off reproduces Stage 1a exactly. The Stage 1b diagnostic itself
is tested in test_ctle_v2b_diagnostic.py.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import oaconvolve

from serdes_sim.channel import add_delayed_echo, add_fractional_echoes, lossy_channel_impulse
from serdes_sim.ctle import ctle_analog
from serdes_sim.ctle_benchmark import EchoImpairment
from serdes_sim.ctle_benchmark_v2 import (
    CandidateEvaluationV2,
    CrosstalkImpairment,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    FractionalEcho,
    TransmitterImpairment,
    coarse_codes,
    coarse_to_fine_search_v2,
    drifting_crosstalk,
    pulse_slope,
)
from serdes_sim.ctle_cascade_v2 import (
    ExtendedStageSetting,
    CtleCorner,
    afe_analog,
    analog_response,
    candidate_response,
    center_candidate,
    ctle_v2_catalog,
    extended_stage_settings,
    folded_noise_psd_v2,
    noise_shaping_taps_v2,
    v1_reference_candidate,
    v1_stage_settings,
)
from serdes_sim.tx import apply_symbol_spaced_fir


def _small_config(**changes):
    # Short streams and FFTs, so one evaluation takes a few milliseconds.
    config = CtleBenchmarkV2Config(
        channel_fft_size=2048,
        filter_fft_size=4096,
        adaptation_symbols=3000,
        measurement_symbols=3000,
        pulse_post=60,
        noise_taps=64,
        noise_fft_size=1024,
        trainer="ls",
    )
    return replace(config, **changes)


def _scenario(**changes):
    # A moderate channel with crosstalk: 16 dB loss, input noise, a little post-CTLE noise.
    scenario = CtleScenarioV2(
        loss_db=16.0,
        skin_fraction=0.5,
        sigma_in=0.05,
        sigma_post=0.005,
        seed=3,
        crosstalk=CrosstalkImpairment(next_rms=0.01, fext_rms=0.03),
    )
    return replace(scenario, **changes)


def _candidate(candidate_id):
    # One candidate of the 1715 catalog, by ID.
    return next(c for c in ctle_v2_catalog(extra_codes=2) if c.candidate_id == candidate_id)


# ------------------------------------------------------------------- catalog


def test_stage1b_catalog_has_1715_candidates_and_holds_the_625_catalog_in_order():
    """The 1715 catalog's codes-0..4 part is the Stage 1a catalog in its order, so results stay comparable."""
    catalog = ctle_v2_catalog(extra_codes=2)
    ids = [c.candidate_id for c in catalog]
    # 5 shelf codes x 7 codes in each of the three stages, all distinct.
    assert len(catalog) == 5 * 7**3 == 1715
    assert len(set(ids)) == 1715
    # Shelf codes 0..4; every stage runs from -2 to 4.
    assert {c.indices[0] for c in catalog} == set(range(5))
    for d in (1, 2, 3):
        assert {c.indices[d] for c in catalog} == set(range(-2, 5))
    # The candidates with every stage code >= 0 are the Stage 1a catalog, in its own order.
    inner = [c for c in catalog if min(c.indices[1:]) >= 0]
    assert inner == list(ctle_v2_catalog())


def test_extended_codes_continue_each_zero_ladder_with_its_average_step():
    # Expected zeros of codes -2 and -1 (cycles/UI): the v1 step continued downward.
    expected = {"low": (0.055, 0.0625), "mid": (0.105, 0.1225), "high": (0.210, 0.245)}
    for name, settings in v1_stage_settings().items():
        ladder = extended_stage_settings(settings, 2)
        # Codes from the strongest (-2) to the weakest (4).
        assert [s.index for s in ladder] == list(range(-2, 5))
        # The new zeros, and code 0's poles kept.
        assert (ladder[0].fz, ladder[1].fz) == pytest.approx(expected[name])
        assert all((s.fp1, s.fp2) == (settings[0].fp1, settings[0].fp2) for s in ladder[:2])
        # Codes 0..4 are the exact v1 objects.
        assert ladder[2:] == settings


def test_center_and_reference_of_the_stage1b_catalog():
    # The middle code of -2..4 is 1; the v1 reference is unchanged.
    assert center_candidate(extra_codes=2).candidate_id == "ctle-S2-L1-M1-H1"
    assert center_candidate().candidate_id == "ctle-S2-L2-M2-H2"
    assert v1_reference_candidate().candidate_id == "ctle-S0-L2-M2-H2"


@pytest.mark.parametrize("extra", [-1, True, 1.5])
def test_extended_stage_settings_rejects_a_bad_number_of_extra_codes(extra):
    """Negative, boolean or fractional extra-code counts are rejected (a bool would count as 0 or 1)."""
    with pytest.raises(ValueError):
        extended_stage_settings(v1_stage_settings()["low"], extra)


@pytest.mark.parametrize("values", [(0, 0.05, 0.15, 0.6), (-1, 0.0, 0.15, 0.6), (-1, 0.2, 0.15, 0.6)])
def test_extended_stage_setting_needs_a_negative_code_and_a_peaking_shape(values):
    # Code 0 is a v1 code; a zero at 0 Hz or above the first pole gives no peaking.
    with pytest.raises(ValueError):
        ExtendedStageSetting(*values)


# --------------------------------------------------------------- coarse grid


@pytest.mark.parametrize(
    "codes, expected",
    [(range(5), [0, 2, 4]), (range(-2, 5), [-2, 1, 4]), ([3], [3]), ([0, 1], [0, 1]), (range(10), [0, 3, 6, 9])],
)
def test_coarse_codes_keep_both_ends_and_reach_every_code_in_one_step(codes, expected):
    """The coarse grid keeps both ends and puts every code within one step of a coarse code."""
    grid = coarse_codes(codes)
    assert grid == expected
    # The refinement measures codes within one step of the coarse winner, so every
    # code must be at most one step from a coarse code.
    assert all(min(abs(code - g) for g in grid) <= 1 for code in codes)


def _evaluation(candidate_id, snr):
    # A minimal synthetic measurement of one candidate.
    return CandidateEvaluationV2(candidate_id, (snr, snr, snr), snr, 0.0, 0.0, True, 0, 1000)


@pytest.mark.parametrize("target", [(4, -1, 2, 0), (0, -2, -2, -2), (3, 4, 0, 1)])
def test_coarse_to_fine_on_1715_candidates_uses_81_coarse_points_and_finds_a_smooth_optimum(target):
    """On 1715 candidates the search measures 81 coarse points and finds a smooth optimum, code -2 included."""
    catalog = ctle_v2_catalog(extra_codes=2)
    # A smooth score surface with its maximum at `target`.
    scores = {
        c.candidate_id: 20.0 - sum((code - goal) ** 2 for code, goal in zip(c.indices, target)) for c in catalog
    }
    search = coarse_to_fine_search_v2(lambda c: _evaluation(c.candidate_id, scores[c.candidate_id]), catalog)
    # Coarse grid {0, 2, 4} for the shelf and {-2, 1, 4} for each stage: 3**4 points.
    assert search.coarse_evaluations == 81
    # The one-step refinement reaches the optimum of a smooth, separable surface.
    assert search.best.minimum_eye_snr_db == 20.0
    # At most 81 coarse points plus a 3**4 neighborhood.
    assert len(search.evaluations) <= 81 + 81


# ---------------------------------------------------------------- PVT corner


def test_nominal_corner_gives_exactly_the_nominal_response():
    """A nominal corner (all scales 1.0) changes no bit, so it reproduces Stage 1a."""
    frequencies = np.linspace(-4.0, 4.0, 257)
    for candidate in (_candidate("ctle-S3-L-2-M1-H4"), v1_reference_candidate()):
        nominal = candidate_response(candidate, frequencies, 0.75)
        # All scales 1.0: not a single bit changes.
        assert np.array_equal(candidate_response(candidate, frequencies, 0.75, CtleCorner()), nominal)


def test_equal_scales_move_the_whole_response_along_the_frequency_axis():
    # Multiplying every zero, pole and the AFE bandwidth by a gives H(f / a).
    frequencies = np.linspace(-3.0, 3.0, 241)
    candidate = _candidate("ctle-S4-L-1-M2-H0")
    scale = 1.1
    corner = CtleCorner(zero_scale=scale, pole_scale=scale, parasitic_scale=scale, afe_scale=scale)
    scaled = candidate_response(candidate, frequencies, 0.75, corner)
    assert np.allclose(scaled, candidate_response(candidate, frequencies / scale, 0.75), rtol=1e-9, atol=1e-12)


def test_unequal_scales_change_the_peaking():
    # Lower zeros and higher poles: more gain at Nyquist than nominal.
    candidate = v1_reference_candidate()
    nyquist = np.array([0.5])
    nominal = abs(candidate_response(candidate, nyquist, 0.75)[0])
    peaking = abs(candidate_response(candidate, nyquist, 0.75, CtleCorner(zero_scale=0.94, pole_scale=1.06))[0])
    assert peaking > nominal


@pytest.mark.parametrize("scales", [(0.4, 1.0, 1.0, 1.0), (1.0, 2.5, 1.0, 1.0), (np.nan, 1.0, 1.0, 1.0)])
def test_corner_rejects_scales_out_of_range(scales):
    """Scales outside 0.5-2.0, or NaN, are rejected: a corner is a modest deviation, not another design."""
    with pytest.raises(ValueError):
        CtleCorner(*scales)


def test_corner_that_moves_a_zero_above_its_pole_is_rejected():
    # Zeros x2 and first poles x0.5 put the low stage's zero (0.14) above its pole (0.075).
    with pytest.raises(ValueError):
        candidate_response(v1_reference_candidate(), np.array([0.1]), 0.75, CtleCorner(2.0, 0.5, 1.0, 1.0))


# ------------------------------------------------------------- sigma_HF path


def test_hf_output_response_is_the_full_response_without_the_high_stage():
    """Noise entering at the HF stage's output passes every stage but the high one."""
    frequencies = np.linspace(-2.0, 2.0, 161)
    candidate = _candidate("ctle-S2-L0-M-1-H-2")
    full = candidate_response(candidate, frequencies, 0.75)
    after_hf = candidate_response(candidate, frequencies, 0.75, start="hf_output")
    # Multiplying back the high stage alone gives the full chain.
    high = analog_response(*ctle_analog(candidate.ctle.high.fz, candidate.ctle.high.fp1, candidate.ctle.high.fp2), frequencies)
    assert np.allclose(after_hf * high, full, rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError):
        candidate_response(candidate, frequencies, 0.75, start="output")


def test_hf_noise_psd_folds_the_power_of_shelf_low_mid_and_afe():
    """The sigma_HF PSD is the folded power of shelf x low x mid x AFE, built here from the separate stages."""
    candidate = _candidate("ctle-S1-L-2-M3-H1")
    sps, n_fft = 16, 256
    psd = folded_noise_psd_v2(candidate, sps, n_fft, 0.75, start="hf_output")
    # Built here from the separate stages: shelf x low x mid x AFE, without the high stage.
    frequencies = np.fft.rfftfreq(n_fft, d=1.0)
    expected = np.zeros(frequencies.size)
    for image in range(-sps // 2 - 1, sps // 2 + 2):
        shifted = frequencies + image
        inside = (shifted >= -sps / 2) & (shifted < sps / 2)
        chain = analog_response(*candidate.shelf.analog(), shifted)
        for stage in (candidate.ctle.low, candidate.ctle.mid):
            chain = chain * analog_response(*ctle_analog(stage.fz, stage.fp1, stage.fp2), shifted)
        chain = chain * analog_response(*afe_analog(0.75), shifted)
        expected += np.where(inside, np.abs(chain) ** 2, 0.0)
    assert np.allclose(psd, expected / sps, rtol=1e-12)


def test_hf_noise_does_not_depend_on_the_high_stage_code():
    # Two candidates that differ only in the high stage shape HF-stage noise identically.
    first = noise_shaping_taps_v2(_candidate("ctle-S2-L1-M1-H-2"), 16, 64, 1024, 0.75, None, "hf_output")
    second = noise_shaping_taps_v2(_candidate("ctle-S2-L1-M1-H4"), 16, 64, 1024, 0.75, None, "hf_output")
    assert np.array_equal(first, second)


# --------------------------------------------------- reflections and TX FFE


def test_fractional_echo_at_a_whole_number_of_ui_equals_the_v1_echo():
    """At a whole number of UI the frequency-domain echo equals the v1 time-domain echo."""
    impulse = lossy_channel_impulse(10.0, 16, 1024, 0.5)
    fractional = add_fractional_echoes(impulse, [(0.1, 3.0)], 16)
    integer = add_delayed_echo(impulse, 0.1, 3, 16)
    assert fractional.size == integer.size
    assert np.allclose(fractional, integer, atol=1e-12)


def test_two_echoes_in_antiphase_make_the_designed_notch():
    # rho 0.1 at 10/3 and 50/9 UI: at 0.45 cycles/UI both arrive in antiphase,
    # so the channel response there is multiplied by 1 - 0.1 - 0.1 = 0.8.
    impulse = lossy_channel_impulse(10.0, 16, 4096, 0.5)
    echoed = add_fractional_echoes(impulse, [(0.1, 10 / 3), (0.1, 50 / 9)], 16)
    # A 16000-point FFT puts 0.45 cycles/UI exactly on bin 450.
    ratio = np.fft.rfft(echoed, 16000)[450] / np.fft.rfft(impulse, 16000)[450]
    assert ratio == pytest.approx(0.8, abs=2e-3)


def test_no_echo_returns_an_unchanged_copy_and_bad_echoes_are_rejected():
    """No echo leaves the channel unchanged; impossible echoes are rejected."""
    impulse = np.array([0.0, 1.0, 0.5, 0.25])
    copy = add_fractional_echoes(impulse, [], 4)
    assert np.array_equal(copy, impulse) and copy is not impulse
    for echoes in ([(1.0, 2.0)], [(0.1, 0.0)], [(np.nan, 2.0)]):
        with pytest.raises(ValueError):
            add_fractional_echoes(impulse, echoes, 4)


def test_symbol_spaced_fir_adds_copies_one_ui_apart():
    """The TX FFE adds tap-scaled copies of the impulse one UI apart."""
    impulse = np.array([1.0, 2.0, 3.0])
    # 2 samples per UI, taps [pre, main, post] = [-0.1, 0.7, -0.2].
    out = apply_symbol_spaced_fir(impulse, [-0.1, 0.7, -0.2], 2)
    expected = np.zeros(3 + 2 * 2)
    expected[0:3] += -0.1 * impulse
    expected[2:5] += 0.7 * impulse
    expected[4:7] += -0.2 * impulse
    assert np.allclose(out, expected)
    with pytest.raises(ValueError):
        apply_symbol_spaced_fir(impulse, [], 2)


def test_transmitter_levels_taps_and_noise():
    """The transmitter's taps, RLM levels and TX noise sigma follow their definitions; the default is ideal."""
    tx = TransmitterImpairment(ffe_pre=-0.1, ffe_post=-0.2, rlm=0.92, snr_db=29.0)
    # Main tap 1 - 0.1 - 0.2; inner levels at -rlm and +rlm.
    assert np.allclose(tx.ffe_taps, [-0.1, 0.7, -0.2])
    assert np.allclose(tx.levels, [-3.0, -0.92, 0.92, 3.0])
    assert tx.has_ffe
    # sigma = sqrt(mean power of the four levels) * 10**(-SNR/20).
    assert tx.noise_sigma == pytest.approx(np.sqrt(np.mean(tx.levels**2)) * 10 ** (-29.0 / 20))
    # The ideal transmitter: no FFE, nominal levels, no noise.
    ideal = TransmitterImpairment()
    assert not ideal.has_ffe and ideal.noise_sigma == 0.0
    assert np.array_equal(ideal.levels, [-3.0, -1.0, 1.0, 3.0])


@pytest.mark.parametrize(
    "values",
    [dict(rlm=0.0), dict(rlm=1.1), dict(ffe_pre=-0.5, ffe_post=-0.5), dict(ffe_post=np.nan), dict(snr_db=True), dict(snr_db=np.inf)],
)
def test_transmitter_rejects_invalid_values(values):
    """Impossible transmitter settings are rejected at construction."""
    with pytest.raises(ValueError):
        TransmitterImpairment(**values)


# -------------------------------------------------------- scenario and prepare


@pytest.mark.parametrize(
    "build",
    [
        lambda: _scenario(sigma_hf=-0.1),
        lambda: _scenario(jitter_rms_ui=0.2),
        lambda: _scenario(jitter_rms_ui=np.nan),
        lambda: _scenario(reflections=[FractionalEcho(0.1, 3.0)]),
        lambda: _scenario(reflections=(0.1, 3.0)),
        lambda: _scenario(transmitter="ideal"),
        lambda: _scenario(corner=(1.0, 1.0, 1.0, 1.0)),
        lambda: FractionalEcho(1.0, 2.0),
        lambda: FractionalEcho(0.1, 0.0),
        lambda: CrosstalkImpairment(next_rms=0.01, frequency_offset_ppm=2000.0),
        lambda: CrosstalkImpairment(next_rms=0.01, frequency_offset_ppm=np.nan),
    ],
)
def test_invalid_stage1b_values_are_rejected(build):
    """Every new scenario field is validated, so a bad scenario fails at once, not inside a long run."""
    with pytest.raises(ValueError):
        build()


def test_echo_and_reflections_cannot_be_combined():
    # Two reflection models at once would be ambiguous.
    with pytest.raises(ValueError):
        _scenario(echo=EchoImpairment(0.1, 3), reflections=(FractionalEcho(0.1, 3.5),))


def test_reflections_must_arrive_inside_the_channel_window():
    # The small config's channel window is 2048 / 16 = 128 UI.
    evaluator = CtleV2Evaluator(config=_small_config())
    with pytest.raises(ValueError):
        evaluator.prepare(_scenario(reflections=(FractionalEcho(0.05, 130.0),)))


def test_new_terms_leave_every_stage1a_stream_unchanged():
    """New terms change no Stage 1a stream (common random numbers); new streams exist only when used."""
    evaluator = CtleV2Evaluator(config=_small_config())
    base = evaluator.prepare(_scenario())
    extended = evaluator.prepare(
        _scenario(
            transmitter=TransmitterImpairment(rlm=0.9, snr_db=30.0),
            sigma_hf=0.02,
            jitter_rms_ui=0.01,
            corner=CtleCorner(0.9, 0.9, 0.9, 0.9),
        )
    )
    # Same victim symbols and the same ten Stage 1a streams (common random numbers).
    assert np.array_equal(base.adaptation_symbols, extended.adaptation_symbols)
    assert np.array_equal(base.measurement_symbols, extended.measurement_symbols)
    for name, stream in base.streams.items():
        assert np.array_equal(stream, extended.streams[name])
    # The new streams exist only where their term is on.
    assert {"measurement_noise_hf", "measurement_jitter"} <= set(extended.streams)
    assert not {"measurement_noise_hf", "measurement_jitter"} & set(base.streams)


def test_tx_noise_and_rlm_change_only_the_transmitted_levels():
    """What is sent is the RLM levels plus TX noise of the requested standard deviation."""
    tx = TransmitterImpairment(rlm=0.9, snr_db=30.0)
    prepared = CtleV2Evaluator(config=_small_config(measurement_symbols=20_000)).prepare(_scenario(transmitter=tx))
    symbols = prepared.measurement_symbols
    # What was sent minus the RLM levels is the TX noise: zero mean, std noise_sigma.
    noise = prepared.transmitted["measurement"] - tx.levels[symbols]
    assert abs(noise.mean()) < 4 * tx.noise_sigma / np.sqrt(noise.size)
    assert noise.std() == pytest.approx(tx.noise_sigma, rel=0.03)


def test_tx_ffe_shapes_the_channel_with_a_one_ui_delay():
    """The TX FFE is applied to the channel response, which keeps its configured length."""
    config = _small_config()
    evaluator = CtleV2Evaluator(config=config)
    tx = TransmitterImpairment(ffe_pre=-0.1, ffe_post=-0.15)
    base = evaluator.prepare(_scenario())
    with_ffe = evaluator.prepare(_scenario(transmitter=tx))
    expected = apply_symbol_spaced_fir(base.channel_impulse, tx.ffe_taps, config.samples_per_ui)
    # The FFE'd channel is cut back to the configured length.
    assert np.array_equal(with_ffe.channel_impulse, expected[: config.channel_fft_size])


def test_switched_off_terms_reproduce_stage1a_exactly():
    # Explicitly "off" values must give the very same numbers as the defaults.
    evaluator = CtleV2Evaluator(config=_small_config())
    off = _scenario(
        crosstalk=CrosstalkImpairment(next_rms=0.01, fext_rms=0.03, frequency_offset_ppm=0.0),
        reflections=(),
        transmitter=TransmitterImpairment(),
        sigma_hf=0.0,
        jitter_rms_ui=0.0,
        corner=CtleCorner(),
    )
    for candidate in (v1_reference_candidate(), _candidate("ctle-S3-L-2-M0-H-1")):
        default = evaluator.evaluate(evaluator.prepare(_scenario()), candidate)
        explicit = evaluator.evaluate(evaluator.prepare(off), candidate)
        assert explicit.per_eye_snr_db == default.per_eye_snr_db
        assert explicit.training_mse == default.training_mse
        assert explicit.sampling_offset_ui == default.sampling_offset_ui


@pytest.mark.parametrize(
    "change",
    [
        dict(reflections=(FractionalEcho(0.1, 7.4),)),
        dict(transmitter=TransmitterImpairment(snr_db=25.0)),
        dict(sigma_hf=0.05),
        dict(jitter_rms_ui=0.03),
        dict(crosstalk=CrosstalkImpairment(next_rms=0.01, fext_rms=0.03, frequency_offset_ppm=100.0)),
        dict(corner=CtleCorner(0.88, 0.88, 0.8, 0.9)),
    ],
)
def test_every_new_term_gives_a_valid_and_different_result(change):
    """Each new term changes a real evaluation's score and keeps it valid and locked."""
    evaluator = CtleV2Evaluator(config=_small_config())
    candidate = v1_reference_candidate()
    base = evaluator.evaluate(evaluator.prepare(_scenario()), candidate)
    changed = evaluator.evaluate(evaluator.prepare(_scenario(**change)), candidate)
    assert changed.valid and changed.timing_locked
    assert changed.minimum_eye_snr_db != base.minimum_eye_snr_db


# ------------------------------------------------------------ clock drift


def _direct_drift(levels, table, n, offset):
    # x[m] = sum_i b[m + s_m - i] * table[p_m, i], symbol by symbol (b = 0 outside the stream).
    resolution, width = table.shape
    out = np.zeros(n)
    for m in range(n):
        step = int(np.rint(resolution * offset * m))
        slip = step // resolution
        phase = step - resolution * slip
        for i in range(width):
            j = m + slip - i
            if 0 <= j < levels.size:
                out[m] += levels[j] * table[phase, i]
    return out


def test_drifting_crosstalk_without_offset_is_a_plain_convolution():
    """Without a clock offset, drifting_crosstalk is the fixed-phase convolution of Stage 1a."""
    rng = np.random.default_rng(0)
    levels = rng.choice([-3.0, -1.0, 1.0, 3.0], 300)
    table = rng.normal(size=(4, 7))
    assert np.allclose(drifting_crosstalk(levels, table, 300, 0.0), np.convolve(levels, table[0])[:300])


@pytest.mark.parametrize("offset", [0.01, -0.01])
def test_drifting_crosstalk_matches_a_direct_sum_with_symbol_slips(offset):
    # An exaggerated offset (1%) makes several phase steps and symbol slips in 400 symbols.
    rng = np.random.default_rng(1)
    levels = rng.choice([-3.0, -1.0, 1.0, 3.0], 410)
    table = rng.normal(size=(4, 6))
    fast = drifting_crosstalk(levels, table, 400, offset)
    assert np.allclose(fast, _direct_drift(levels, table, 400, offset))


def test_drift_table_row_zero_is_the_fixed_phase_pulse_and_extra_symbols_are_drawn():
    """The drift table starts at the fixed-phase pulse, and a faster aggressor gets the extra symbols it needs."""
    config = _small_config()
    evaluator = CtleV2Evaluator(config=config)
    fixed = evaluator.prepare(_scenario())
    drift = evaluator.prepare(
        _scenario(crosstalk=CrosstalkImpairment(next_rms=0.01, fext_rms=0.03, frequency_offset_ppm=500.0))
    )
    candidate = v1_reference_candidate()
    response = candidate_response(candidate, evaluator._frequencies, config.afe_bandwidth)
    # Any sampling instant on the fine grid; both scenarios use the same one.
    instant = 9 * config.timing_resolution + 5
    pulses = evaluator._crosstalk_pulses(fixed, response, instant)
    tables = evaluator._crosstalk_pulses(drift, response, instant)
    for name in ("next", "fext"):
        # One row per fine phase step; row 0 is the fixed-phase pulse.
        assert tables[name].shape == (config.timing_resolution, pulses[name].size)
        assert np.array_equal(tables[name][0], pulses[name])
    # A faster aggressor clock sends more symbols: ceil(offset * n) + 2 extra.
    n = config.measurement_symbols
    assert fixed.streams["measurement_next"].size == n
    assert drift.streams["measurement_next"].size == n + int(np.ceil(500e-6 * n)) + 2


# ------------------------------------------------------------------- jitter


def test_pulse_slope_matches_the_derivative_of_a_smooth_pulse():
    # A Gaussian pulse on a 64-per-UI grid, peak at 10 UI, width 0.8 UI.
    resolution = 64
    t = np.arange(20 * resolution) / resolution
    pulse = np.exp(-0.5 * ((t - 10.0) / 0.8) ** 2)
    derivative = -(t - 10.0) / 0.8**2 * pulse
    instant = 10 * resolution + 7
    slope = pulse_slope(pulse, instant, resolution, 3, 5)
    # The central difference over 1/64 UI is accurate to about 1e-4 of the peak slope.
    expected = derivative[instant + resolution * np.arange(-3, 6)]
    assert np.allclose(slope, expected, atol=2e-4)


def test_jitter_adds_tau_times_the_signal_slope():
    """Jitter adds tau[n] times the sent levels convolved with the slope, with tau of the requested rms."""
    config = _small_config()
    evaluator = CtleV2Evaluator(config=config)
    prepared = evaluator.prepare(_scenario(crosstalk=None, jitter_rms_ui=0.02))
    rng = np.random.default_rng(2)
    pulse = rng.normal(size=12)
    slope = rng.normal(size=12)
    taps = np.zeros(config.noise_taps)
    taps[0] = 1.0
    with_jitter = evaluator._received(prepared, "measurement", pulse, taps, {}, None, slope)
    without = evaluator._received(prepared, "measurement", pulse, taps, {}, None, None)
    n = config.measurement_symbols
    expected = prepared.streams["measurement_jitter"] * oaconvolve(prepared.transmitted["measurement"], slope)[:n]
    assert np.allclose(with_jitter - without, expected)
    # The jitter stream has the requested rms (in UI).
    assert prepared.streams["measurement_jitter"].std() == pytest.approx(0.02, rel=0.05)


def test_hf_noise_adds_its_shaped_variance():
    """sigma_HF adds noise of variance sigma_hf**2 * sum(hf_taps**2), white noise through its FIR."""
    config = _small_config(measurement_symbols=20_000)
    evaluator = CtleV2Evaluator(config=config)
    sigma_hf = 0.03
    prepared = evaluator.prepare(_scenario(crosstalk=None, sigma_hf=sigma_hf))
    candidate = v1_reference_candidate()
    taps = noise_shaping_taps_v2(candidate, 16, config.noise_taps, config.noise_fft_size, config.afe_bandwidth)
    hf_taps = noise_shaping_taps_v2(
        candidate, 16, config.noise_taps, config.noise_fft_size, config.afe_bandwidth, None, "hf_output"
    )
    pulse = np.array([0.0, 1.0, 0.2])
    with_hf = evaluator._received(prepared, "measurement", pulse, taps, {}, hf_taps, None)
    without = evaluator._received(prepared, "measurement", pulse, taps, {}, None, None)
    # The added noise has variance sigma_hf**2 * sum(hf_taps**2) (white noise through an FIR).
    added = with_hf - without
    assert added.var() == pytest.approx(sigma_hf**2 * np.sum(hf_taps**2), rel=0.1)
