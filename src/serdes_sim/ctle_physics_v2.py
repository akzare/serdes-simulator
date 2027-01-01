"""Stage 2 physics selector (V2.0): pick a CTLE from a short reference acquisition.

The V2 plan (sections 5.2 and 5.3) proposes to choose the CTLE without
measuring every candidate. The receiver records a short, known pattern at a few
reference CTLE settings, fits the pulse and the noise from those records, and
predicts the eye SNR of every catalog candidate with a closed-form figure of
merit (as COM does). This module holds that selector and its oracle.

Steps (each has its own function below):

1. **Reference acquisition** (simulated hardware, ``simulate_acquisition``).
   The transmitter sends a known PRBS13 pattern. The receiver switches between
   four reference settings in short, interleaved segments:

   * A: the reference CTLE ``ctle-S0-L2-M2-H2`` at its clock-recovery lock;
   * A/2: the same CTLE sampled half a UI later (gives a T/2-spaced pulse);
   * B: A with the high stage at its strongest code (``ctle-S0-L2-M2-H-2``);
   * C: A with the low and mid stages at their strongest codes
     (``ctle-S0-L-2-M-2-H2``).

   Interleaving makes every setting see the same slowly drifting crosstalk
   phases, so their noise records can be compared. With
   ``half_ui_reference=False`` the A/2 setting is left out: that is the
   baud-rate physics of the Stage 5 ML gate (``ctle_physics_baud_v2``).
2. **Pulse fit** (``fit_pulse``): least squares on the known pattern; explicit
   taps from -4 to +40 UI around the cursor, plus a sum of exponentials for the
   tail out to +200 UI.
3. **Level mismatch** (``estimate_rlm``): the inner PAM4 levels are fitted as one
   extra regressor.
4. **Transfer** (``transfer_spectra``): the T/2 pulse of A is moved to every
   candidate by the ratio of the nominal CTLE responses, H_c(f) / H_A(f).
5. **Timing** (``lock_candidates``): each candidate's clock-recovery lock is
   found on its reconstructed pulse with the evaluator's own lock rule.
6. **Noise split** (``split_noise``): non-negative least squares on the residual
   autocorrelation (lags 0..3) of settings A, B and C, with one shape per noise
   source: input noise, crosstalk, HF-stage noise, post-CTLE noise, TX noise.
7. **Figure of merit** (``predicted_eye_snr_db``): Wiener FFE (with an
   ideal-feedback DFE for P4) solved per candidate; the eye SNR of the three
   PAM4 eyes from the RLM levels.

The selector sees only what a receiver could see: the known pattern, its own
samples, the nominal catalog and the receiver profile. It does not see the
channel, the noise levels, the crosstalk, the jitter or the PVT corner. The
oracle (``oracle_inputs``) uses the true pulses and noise of the scenario, to
separate the figure of merit's model error from the estimation error.

Units: time in UI, frequency in cycles/UI (Nyquist 0.5), signals in PAM4 level
units (levels -3, -1, +1, +3), noise variances in level units squared.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import nnls

from .ctle_benchmark_v2 import (
    CtleBenchmarkV2Config,
    CtleV2Evaluator,
    PreparedScenarioV2,
    ReceiverProfile,
    lock_sampling_phase,
    pulse_slope,
    sample_symbol_spaced,
)
from .ctle_cascade_v2 import (
    CtleV2Candidate,
    candidate_response,
    filtered_impulse,
    noise_shaping_taps_v2,
    rectangle_pulse,
)
from .prbs import PRBS_TAPS, prbs_bits
from .signal import LEVELS, bits_to_symbols

# Version of the selector's definition. Change it whenever the reference
# settings, the models or a default changes, so results cannot be mixed.
SELECTOR_VERSION = "v2-physics-selector-v1"

# The reference CTLE A: the v1 reference, shelf off.
REFERENCE_A_ID = "ctle-S0-L2-M2-H2"
# B: A with the high stage at its strongest code. B and A share the low and mid
# stages, so noise made inside the HF stage looks the same in both, while the
# input noise changes. That contrast identifies the HF-stage noise.
REFERENCE_B_ID = "ctle-S0-L2-M2-H-2"
# C: A with the low and mid stages at their strongest codes. It changes the
# shaping of the HF-stage noise too, which the input noise alone cannot mimic.
REFERENCE_C_ID = "ctle-S0-L-2-M-2-H2"

# Names of the reference settings, in their order inside every acquisition round.
SETTING_A = "A"
SETTING_A_HALF = "A/2"
SETTING_B = "B"
SETTING_C = "C"

# The noise sources the selector can fit, in a fixed order.
NOISE_SOURCES = ("input", "crosstalk", "hf", "post", "tx")

# Noise autocorrelation lags kept per candidate: enough for the longest FFE
# (P3 has 3 + 1 + 12 = 16 taps).
MODEL_LAGS = 16

# Mean square of the nominal PAM4 levels -3, -1, +1, +3 (= 5): the power of
# the training reference, and of every aggressor's symbols.
NOMINAL_POWER = float(np.mean(LEVELS.astype(float) ** 2))

# Marker appended to the scenario's seed entropy for the acquisition's random
# streams, so they never coincide with the evaluator's own streams.
ACQUISITION_STREAM_MARKER = 22

# Names of the acquisition's random streams. Append new names at the end only,
# so the existing streams stay identical.
ACQUISITION_STREAMS = ("noise_in", "noise_post", "next", "fext", "noise_hf", "noise_tx", "jitter", "aggressor_phase")

# The part name under which the acquisition's streams are handed to the evaluator.
ACQUISITION_PART = "reference"

# Half-width of the window in which each candidate's lock is searched, in UI.
# The lock rule looks up to half a UI from the peak and compares samples up to
# one UI away, so 2 UI around the coarse peak always holds what it needs.
LOCK_WINDOW_UI = 2


# ----------------------------------------------------------------- settings
@dataclass(frozen=True)
class SelectorSettings:
    """Everything that defines the selector, with the Stage 2 defaults.

    Acquisition: every round visits A, A/2, B and C (the noise references in
    their given order) once; each visit discards settle_symbols samples, then
    records segment_symbols samples. segments_per_setting rounds are made.
    With half_ui_reference=False the rounds visit A and the noise references
    only (baud-rate physics, see ctle_physics_baud_v2); run_selector then
    refuses the acquisition, because it needs A/2.
    """

    reference_id: str = REFERENCE_A_ID  # the reference CTLE A
    noise_reference_ids: tuple[str, ...] = (REFERENCE_B_ID, REFERENCE_C_ID)  # B (and C) for the noise split
    segments_per_setting: int = 4  # interleaved segments recorded per setting
    segment_symbols: int = 1000  # recorded symbols per segment
    settle_symbols: int = 100  # symbols discarded after every switch (analog settling, clock relock)
    pattern_order: int = 13  # PRBS order of the known pattern
    pattern_seed: int = 1  # PRBS start state (a cyclic shift of the pattern)
    explicit_post_ui: int = 40  # explicit pulse taps after the cursor, in UI
    tail_time_constants_ui: tuple[float, ...] = (5.0, 20.0, 80.0)  # exponential tail basis, in UI
    noise_lags: int = 4  # residual autocorrelation lags used by the noise split (0 .. noise_lags-1)
    noise_sources: tuple[str, ...] = NOISE_SOURCES  # noise shapes in the split
    transfer_fft_size: int = 1024  # FFT length of the T/2 transfer (T/2 samples, 512 UI)
    half_ui_reference: bool = True  # record A/2 (half a UI after A's lock); False: A and the noise references only

    def __post_init__(self) -> None:
        # The A/2 switch must be a real bool (1 or "yes" would hide a typo).
        if not isinstance(self.half_ui_reference, (bool, np.bool_)):
            raise ValueError("half_ui_reference must be True or False")
        # Integers must be real integers: True and False are rejected.
        integers = {
            "segments_per_setting": self.segments_per_setting,
            "segment_symbols": self.segment_symbols,
            "settle_symbols": self.settle_symbols,
            "pattern_order": self.pattern_order,
            "pattern_seed": self.pattern_seed,
            "explicit_post_ui": self.explicit_post_ui,
            "noise_lags": self.noise_lags,
            "transfer_fft_size": self.transfer_fft_size,
        }
        for name, value in integers.items():
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        # Counts and lengths that must be at least one.
        for name in ("segments_per_setting", "segment_symbols", "explicit_post_ui", "noise_lags"):
            if integers[name] < 1:
                raise ValueError(f"{name} must be at least 1")
        # A settle of zero is allowed (an ideal instant switch).
        if self.settle_symbols < 0:
            raise ValueError("settle_symbols must be non-negative")
        # The pattern must be one the PRBS generator knows.
        if self.pattern_order not in PRBS_TAPS:
            raise ValueError(f"pattern_order must be one of {sorted(PRBS_TAPS)}")
        # A PRBS state is a non-zero number below 2**order.
        if not 1 <= self.pattern_seed < 2**self.pattern_order:
            raise ValueError("pattern_seed must be between 1 and 2**pattern_order - 1")
        # The noise model keeps MODEL_LAGS lags per candidate; the split cannot use more.
        if self.noise_lags > MODEL_LAGS:
            raise ValueError(f"noise_lags must be at most {MODEL_LAGS}")
        # The transfer FFT must be even (real FFT with a Nyquist bin).
        if self.transfer_fft_size < 4 or self.transfer_fft_size % 2:
            raise ValueError("transfer_fft_size must be an even integer of at least 4")
        # Tail time constants: positive, finite and distinct (equal ones are collinear).
        constants = tuple(self.tail_time_constants_ui)
        if any(isinstance(value, bool) for value in constants):
            raise ValueError("tail_time_constants_ui must hold numbers")
        if not all(np.isfinite(value) and value > 0 for value in constants):
            raise ValueError("tail_time_constants_ui must be positive and finite")
        if len(set(constants)) != len(constants):
            raise ValueError("tail_time_constants_ui must be distinct")
        # One to three noise references, all different, and none equal to A.
        references = tuple(self.noise_reference_ids)
        if not 1 <= len(references) <= 3:
            raise ValueError("noise_reference_ids must hold one to three candidate IDs")
        if len(set(references)) != len(references) or self.reference_id in references:
            raise ValueError("noise_reference_ids must be distinct and differ from reference_id")
        # Noise sources: a non-empty, duplicate-free subset of NOISE_SOURCES.
        sources = tuple(self.noise_sources)
        if not sources or len(set(sources)) != len(sources) or not set(sources) <= set(NOISE_SOURCES):
            raise ValueError(f"noise_sources must be distinct names from {NOISE_SOURCES}")
        # Store tuples, so the settings stay hashable (they key a cache).
        object.__setattr__(self, "tail_time_constants_ui", tuple(float(value) for value in constants))
        object.__setattr__(self, "noise_reference_ids", references)
        object.__setattr__(self, "noise_sources", sources)
        # A plain bool (numpy's bool_ would also be accepted above).
        object.__setattr__(self, "half_ui_reference", bool(self.half_ui_reference))


@dataclass(frozen=True)
class ReferenceSetting:
    """One reference setting of the acquisition: a CTLE and a sampling-phase offset."""

    name: str  # "A", "A/2", "B" or "C"
    candidate_id: str  # the CTLE used
    phase_steps: int  # sampling-phase offset from the clock-recovery lock, in fine steps (1/64 UI)


def reference_settings(settings: SelectorSettings, resolution: int) -> tuple[ReferenceSetting, ...]:
    """The settings visited in every acquisition round, in order: A, A/2, then the noise references.

    resolution is the fine timing grid in steps per UI (64), so half a UI is
    resolution // 2 steps. Without the half-UI reference the order is A, then
    the noise references.
    """
    # A at its lock.
    items = [ReferenceSetting(SETTING_A, settings.reference_id, 0)]
    # A half a UI later (the T/2 sample), unless this is baud-rate physics.
    if settings.half_ui_reference:
        items.append(ReferenceSetting(SETTING_A_HALF, settings.reference_id, resolution // 2))
    # The noise references B and C at their own locks.
    for name, candidate_id in zip((SETTING_B, SETTING_C, "D"), settings.noise_reference_ids):
        items.append(ReferenceSetting(name, candidate_id, 0))
    return tuple(items)


def acquisition_symbols(settings: SelectorSettings) -> int:
    """Length of one reference acquisition in symbols (settles included): its acquisition cost."""
    # Settings visited per round: A, A/2 (if recorded) and every noise reference.
    n_settings = (2 if settings.half_ui_reference else 1) + len(settings.noise_reference_ids)
    # Every visit settles, then records one segment.
    return settings.segments_per_setting * n_settings * (settings.settle_symbols + settings.segment_symbols)


def pulse_taps(config: CtleBenchmarkV2Config) -> int:
    """Taps of the symbol-spaced pulse window: pre-cursors, the cursor and post-cursors (205)."""
    return config.pulse_pre + 1 + config.pulse_post


def acquisition_rows(settings: SelectorSettings, config: CtleBenchmarkV2Config) -> dict[str, np.ndarray]:
    """Stream indices of the recorded samples of every setting.

    The stream starts with pulse_taps - 1 symbols of pattern history (the
    transmitter sends the pattern before the receiver starts recording), so
    even the first recorded sample has its full pulse window of known symbols.
    The history is not part of the acquisition cost.
    """
    history = pulse_taps(config) - 1
    # Settings of one round, in their order.
    names = [item.name for item in reference_settings(settings, config.timing_resolution)]
    # Symbols per visit: the settle, then the recorded segment.
    period = settings.settle_symbols + settings.segment_symbols
    rows = {name: [] for name in names}
    for round_index in range(settings.segments_per_setting):
        for position, name in enumerate(names):
            # Visits follow each other without gaps: visit number k starts at k * period.
            visit = round_index * len(names) + position
            # The recorded part begins after the settle.
            start = history + visit * period + settings.settle_symbols
            rows[name].append(np.arange(start, start + settings.segment_symbols))
    # One sorted index array per setting.
    return {name: np.concatenate(parts) for name, parts in rows.items()}


def reference_pattern(settings: SelectorSettings, config: CtleBenchmarkV2Config) -> np.ndarray:
    """Symbol indices (0..3) of the known pattern over history plus acquisition.

    PRBS bits of the chosen order, two per symbol, Gray-coded to PAM4 (a
    QPRBS13-like pattern).
    """
    # History in front of the acquisition, then the acquisition itself.
    n_symbols = pulse_taps(config) - 1 + acquisition_symbols(settings)
    # Two bits per PAM4 symbol; the pattern repeats if it is longer than one period.
    bits = prbs_bits(settings.pattern_order, 2 * n_symbols, seed=settings.pattern_seed)
    return bits_to_symbols(bits).astype(np.int64)


# ------------------------------------------------------------ catalog model
@dataclass(frozen=True, eq=False)
class CatalogModel:
    """What the selector knows about the catalog: nominal responses and noise shapes.

    Built from the catalog's nominal design (no PVT corner). Rows follow the
    catalog order. (eq=False: arrays cannot be compared with ==.)
    """

    candidate_ids: tuple[str, ...]  # catalog order
    reference_index: int  # row of the reference CTLE A
    noise_reference_indices: tuple[int, ...]  # rows of B (and C)
    transfer_ratios: np.ndarray = field(repr=False)  # (candidates, bins): H_c(f) / H_A(f) on the transfer grid
    input_lags: np.ndarray = field(repr=False)  # (candidates, MODEL_LAGS): input-noise autocorrelation per unit variance
    hf_lags: np.ndarray = field(repr=False)  # (candidates, MODEL_LAGS): HF-stage noise, per unit variance
    crosstalk_lags: np.ndarray = field(repr=False)  # (candidates, MODEL_LAGS): flat-coupled aggressor, per unit gain


def autocorrelation(values: np.ndarray, lags: int) -> np.ndarray:
    """Sum autocorrelation r[l] = sum_n x[n] x[n + l] of the last axis, for l = 0 .. lags-1.

    Works on one sequence (1-D) or on many at once (2-D, one per row). Lags
    beyond the sequence length are zero.
    """
    values = np.asarray(values, dtype=float)
    length = values.shape[-1]
    # One row of lags per sequence; lags past the length stay zero.
    out = np.zeros(values.shape[:-1] + (lags,))
    for lag in range(min(lags, length)):
        # Products of every sample with the one `lag` positions later, summed.
        out[..., lag] = np.sum(values[..., : length - lag] * values[..., lag:], axis=-1)
    return out


def transfer_frequencies(fft_size: int) -> np.ndarray:
    """Frequencies of the real-FFT bins of a T/2-spaced sequence, in cycles/UI (0 .. 1)."""
    # The sample spacing is half a UI, so the bin spacing is 1 / (fft_size / 2) cycles/UI.
    return np.fft.rfftfreq(fft_size, d=0.5)


def _phase_averaged_lags(fine_pulse: np.ndarray, resolution: int, lags: int) -> np.ndarray:
    """Symbol-rate autocorrelation of a pulse, averaged over every sampling phase.

    fine_pulse has `resolution` samples per UI. Sampling it once per UI at
    phase p gives the sequence fine_pulse[p::resolution]; the average of its
    autocorrelation over the `resolution` phases is the full fine-grid
    autocorrelation at lags of one UI, divided by `resolution`.
    """
    out = np.zeros(lags)
    for lag in range(lags):
        # Fine-grid shift of `lag` UI.
        shift = resolution * lag
        if shift < fine_pulse.size:
            out[lag] = fine_pulse[: fine_pulse.size - shift] @ fine_pulse[shift:] / resolution
    return out


def build_catalog_model(
    catalog: Sequence[CtleV2Candidate],
    config: CtleBenchmarkV2Config,
    settings: SelectorSettings,
) -> CatalogModel:
    """Nominal transfer ratios and noise shapes of every candidate, with the reference rows of `settings`.

    The arrays take about a minute for the 1715-candidate catalog (70 s on the
    development machine, nearly all of it the noise shaping FIRs). They are
    cached per process and shared by every choice of reference settings. In a
    receiver they would be a table stored with the CTLE design, so this time is
    not part of the selector's cost.
    """
    catalog = tuple(catalog)
    candidate_ids = tuple(candidate.candidate_id for candidate in catalog)
    # Rows of the reference settings; every one must be in the catalog.
    for candidate_id in (settings.reference_id, *settings.noise_reference_ids):
        if candidate_id not in candidate_ids:
            raise ValueError(f"reference setting {candidate_id} is not in the catalog")
    reference_index = candidate_ids.index(settings.reference_id)
    noise_indices = tuple(candidate_ids.index(candidate_id) for candidate_id in settings.noise_reference_ids)
    # The stream lengths and the trainer do not shape the noise. Setting them to
    # their defaults lets runs that differ only there (quick runs) share the cache.
    defaults = CtleBenchmarkV2Config()
    shape_config = replace(
        config,
        adaptation_symbols=defaults.adaptation_symbols,
        measurement_symbols=defaults.measurement_symbols,
        trainer=defaults.trainer,
        nlms_mu=defaults.nlms_mu,
    )
    # The heavy part: the same for every choice of reference settings.
    input_lags, hf_lags, crosstalk_lags = _noise_shape_arrays(catalog, shape_config)
    ratios = _transfer_ratio_array(catalog, settings.transfer_fft_size, reference_index)
    return CatalogModel(
        candidate_ids=candidate_ids,
        reference_index=reference_index,
        noise_reference_indices=noise_indices,
        transfer_ratios=ratios,
        input_lags=input_lags,
        hf_lags=hf_lags,
        crosstalk_lags=crosstalk_lags,
    )


@lru_cache(maxsize=4)
def _transfer_ratio_array(catalog: tuple[CtleV2Candidate, ...], fft_size: int, reference_index: int) -> np.ndarray:
    """Transfer ratios H_c(f) / H_A(f) of every candidate on the T/2 grid (cached).

    The AFE is common to every candidate and cancels, so it is left out
    (afe_bandwidth=None). The nominal design is used: the receiver does not
    know its PVT corner.
    """
    frequencies = transfer_frequencies(fft_size)
    reference_response = candidate_response(catalog[reference_index], frequencies, None)
    ratios = np.array([candidate_response(candidate, frequencies, None) for candidate in catalog]) / reference_response
    # Cached arrays are shared, so make them read-only.
    ratios.setflags(write=False)
    return ratios


@lru_cache(maxsize=4)
def _noise_shape_arrays(
    catalog: tuple[CtleV2Candidate, ...], config: CtleBenchmarkV2Config
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Input, HF-stage and crosstalk noise shapes of every candidate (cached), lags 0 .. MODEL_LAGS-1."""
    # 1) Input and HF-stage noise: autocorrelation of each candidate's noise
    #    shaping FIR (the same FIRs the evaluator uses), per unit white variance.
    input_lags = np.empty((len(catalog), MODEL_LAGS))
    hf_lags = np.empty((len(catalog), MODEL_LAGS))
    for row, candidate in enumerate(catalog):
        taps = noise_shaping_taps_v2(
            candidate, config.samples_per_ui, config.noise_taps, config.noise_fft_size, config.afe_bandwidth
        )
        input_lags[row] = autocorrelation(taps, MODEL_LAGS)
        hf_taps = noise_shaping_taps_v2(
            candidate,
            config.samples_per_ui,
            config.noise_taps,
            config.noise_fft_size,
            config.afe_bandwidth,
            None,
            "hf_output",
        )
        hf_lags[row] = autocorrelation(hf_taps, MODEL_LAGS)

    # 2) Crosstalk: an unsynchronized PAM4 aggressor coupled with a flat gain,
    #    so its pulse is the candidate's own response to one symbol (no channel).
    #    The receiver knows neither the coupling nor the aggressor phase, so the
    #    shape is averaged over every phase.
    delta = np.zeros(config.channel_fft_size)
    delta[0] = 1.0
    filter_frequencies = np.fft.fftfreq(config.filter_fft_size, d=1.0 / config.samples_per_ui)
    upsample = config.timing_resolution // config.samples_per_ui
    crosstalk_lags = np.empty((len(catalog), MODEL_LAGS))
    for row, candidate in enumerate(catalog):
        response = candidate_response(candidate, filter_frequencies, config.afe_bandwidth)
        fine = filtered_impulse(
            delta,
            lambda _frequencies, response=response: response,
            config.samples_per_ui,
            config.filter_fft_size,
            lead_ui=config.lead_ui,
            upsample=upsample,
        )
        # Response to one symbol at the fine timing resolution.
        symbol_response = rectangle_pulse(fine, config.timing_resolution)
        crosstalk_lags[row] = _phase_averaged_lags(symbol_response, config.timing_resolution, MODEL_LAGS)
    # Cached arrays are shared, so make them read-only.
    for array in (input_lags, hf_lags, crosstalk_lags):
        array.setflags(write=False)
    return input_lags, hf_lags, crosstalk_lags


# ------------------------------------------------------ reference acquisition
@dataclass(frozen=True, eq=False)
class ReferenceAcquisition:
    """The receiver's records of one reference acquisition.

    samples[name] holds the recorded samples of one setting and rows[name] their
    positions in the pattern stream, so samples[name][k] was received while the
    pattern symbol symbols[rows[name][k]] was at the sampler's cursor position
    (minus the pulse delay). (eq=False: arrays cannot be compared with ==.)
    """

    settings: tuple[ReferenceSetting, ...]  # the settings visited, in round order
    symbols: np.ndarray = field(repr=False)  # pattern symbol indices 0..3 over history + acquisition
    samples: dict = field(repr=False)  # setting name -> recorded samples
    rows: dict = field(repr=False)  # setting name -> stream indices of those samples
    acquisition_symbols: int  # acquisition length in symbols (the cost)
    aggressor_phase_steps: int  # random start phase of drifting aggressors, in fine steps (0 = fixed phase)


def simulate_acquisition(
    evaluator: CtleV2Evaluator,
    prepared: PreparedScenarioV2,
    candidates: dict[str, CtleV2Candidate],
    rule: str,
    settings: SelectorSettings,
) -> ReferenceAcquisition:
    """Simulate the reference acquisition of one scenario with the evaluator's signal model.

    This is the simulated hardware, so it may use the scenario's truth:
    channel, noise, crosstalk, TX, jitter and PVT corner. Each setting's clock
    recovery locks with `rule` ("mm" or "bb"), as the receiver would.

    The evaluator has no public method that receives a given pattern at a
    given CTLE and phase with given random streams, so this function uses its
    private helpers _symbol_response, _crosstalk_pulses and _received. That
    keeps the burst samples exactly on the evaluator's signal model.

    The whole acquisition is one time line: one set of random streams, in which
    every setting records only its own segments. The simulation switches
    settings instantly; the settle symbols are discarded and only counted in
    the cost. With a drifting aggressor clock, the aggressor phase at the start
    of the acquisition is random (the receiver cannot choose it).
    """
    config = evaluator.config
    scenario = prepared.scenario
    resolution = config.timing_resolution
    # Pattern, recorded rows and stream length.
    symbols = reference_pattern(settings, config)
    rows = acquisition_rows(settings, config)
    n = symbols.size

    # Independent random streams: the scenario's seed entropy (as in the
    # evaluator's prepare) plus this module's marker.
    entropy = (
        scenario.seed,
        2,
        round(scenario.loss_db * 1000),
        round(scenario.skin_fraction * 1000),
        round(scenario.sigma_in * 10_000),
        round(scenario.sigma_post * 10_000),
        ACQUISITION_STREAM_MARKER,
    )
    children = np.random.SeedSequence(entropy).spawn(len(ACQUISITION_STREAMS))
    rngs = dict(zip(ACQUISITION_STREAMS, (np.random.default_rng(child) for child in children)))

    # Stream lengths as in the evaluator's prepare: warm-up for the shaped
    # noise, and extra aggressor symbols for a faster aggressor clock.
    warmup = config.noise_taps - 1
    crosstalk = scenario.crosstalk
    offset = 0.0 if crosstalk is None else crosstalk.frequency_offset_ppm * 1e-6
    extra_aggressor = int(np.ceil(max(offset, 0.0) * n)) + 2 if offset != 0 else 0
    part = ACQUISITION_PART
    streams = {
        # White input noise (shaped per setting) and white post-CTLE noise.
        f"{part}_noise_in": rngs["noise_in"].normal(0.0, scenario.sigma_in, n + warmup),
        f"{part}_noise_post": rngs["noise_post"].normal(0.0, scenario.sigma_post, n),
        # The aggressors' own PAM4 symbols.
        f"{part}_next": rngs["next"].integers(0, 4, n + extra_aggressor),
        f"{part}_fext": rngs["fext"].integers(0, 4, n + extra_aggressor),
    }
    if scenario.sigma_hf > 0:
        # White noise at the HF stage's output (shaped per setting by the later stages).
        streams[f"{part}_noise_hf"] = scenario.sigma_hf * rngs["noise_hf"].standard_normal(n + warmup)
    if scenario.jitter_rms_ui > 0:
        # Sampling-time error of every symbol, in UI.
        streams[f"{part}_jitter"] = scenario.jitter_rms_ui * rngs["jitter"].standard_normal(n)

    # What the transmitter sends: the nominal levels, or its RLM levels plus TX noise.
    transmitter = scenario.transmitter
    if transmitter is None:
        transmitted = LEVELS[symbols].astype(float)
    else:
        transmitted = transmitter.levels[symbols]
        if transmitter.noise_sigma > 0:
            transmitted = transmitted + transmitter.noise_sigma * rngs["noise_tx"].standard_normal(n)
    # The evaluator's prepared scenario with these streams in place of its own.
    acquisition_scenario = replace(prepared, streams=streams, transmitted={part: transmitted})

    # A drifting aggressor starts at a random phase; a fixed one keeps the link's phase.
    aggressor_shift = int(rngs["aggressor_phase"].integers(0, resolution)) if offset != 0 else 0

    samples = {}
    plan = reference_settings(settings, resolution)
    for item in plan:
        candidate = candidates[item.candidate_id]
        # The true receiver response of this setting (in the scenario's PVT corner).
        response = candidate_response(candidate, evaluator._frequencies, config.afe_bandwidth, scenario.corner)
        # Victim pulse at the fine resolution, and its clock-recovery lock.
        fine = evaluator._symbol_response(prepared.channel_impulse, response)
        instant, _ = lock_sampling_phase(fine, resolution, rule)
        # The A/2 setting samples half a UI after the lock.
        instant = instant + item.phase_steps
        pulse = sample_symbol_spaced(fine, instant, resolution, config.pulse_pre, config.pulse_post)
        # Jitter needs the pulse slope at the same instants.
        slope = None
        if scenario.jitter_rms_ui > 0:
            slope = pulse_slope(fine, instant, resolution, config.pulse_pre, config.pulse_post)
        # Noise shaping of this setting, in the true corner.
        noise_taps = noise_shaping_taps_v2(
            candidate, config.samples_per_ui, config.noise_taps, config.noise_fft_size, config.afe_bandwidth, scenario.corner
        )
        hf_taps = None
        if scenario.sigma_hf > 0:
            hf_taps = noise_shaping_taps_v2(
                candidate,
                config.samples_per_ui,
                config.noise_taps,
                config.noise_fft_size,
                config.afe_bandwidth,
                scenario.corner,
                "hf_output",
            )
        # Crosstalk pulses at this setting's sampling instant, plus the random start phase.
        crosstalk_pulses = evaluator._crosstalk_pulses(prepared, response, instant + aggressor_shift)
        # The whole stream as if this setting were always on; keep only its own segments.
        received = evaluator._received(
            acquisition_scenario, part, pulse, noise_taps, crosstalk_pulses, hf_taps, slope
        )
        samples[item.name] = received[rows[item.name]]

    return ReferenceAcquisition(
        settings=plan,
        symbols=symbols,
        samples=samples,
        rows=rows,
        acquisition_symbols=acquisition_symbols(settings),
        aggressor_phase_steps=aggressor_shift,
    )


# ---------------------------------------------------------------- pulse fit
@dataclass(frozen=True, eq=False)
class PulseFit:
    """Least-squares fit of one setting's records: pulse, residual noise and fit size."""

    pulse: np.ndarray = field(repr=False)  # symbol-spaced pulse, cursor at pulse_pre (level units)
    residual_lags: np.ndarray = field(repr=False)  # residual autocorrelation per sample, lags 0 .. noise_lags-1
    extra_coefficient: float | None  # coefficient of the extra regressor (the RLM fit), else None
    parameters: int  # fitted coefficients
    observations: int  # recorded samples used


def _tail_basis(n_taps: int, explicit_taps: int, time_constants: Sequence[float]) -> np.ndarray:
    """Exponential tail basis: column t is exp(-(j - last) / tau_t) for the taps j after the explicit ones.

    last = explicit_taps - 1 is the last explicit tap, so each exponential
    starts just below 1 at the first tail tap and decays with time constant
    tau_t (in UI, one tap per UI).
    """
    # Tail taps, counted from the last explicit tap.
    distance = np.arange(explicit_taps, n_taps) - (explicit_taps - 1)
    return np.column_stack([np.exp(-distance / tau) for tau in time_constants]) if time_constants else np.zeros((distance.size, 0))


def _contiguous_runs(rows: np.ndarray) -> list[np.ndarray]:
    """Positions in `rows` of each run of consecutive stream indices (one run per segment)."""
    # A new run starts wherever the next index is not the previous one plus one.
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    return np.split(np.arange(rows.size), breaks)


def fit_pulse(
    samples: np.ndarray,
    rows: np.ndarray,
    levels: np.ndarray,
    config: CtleBenchmarkV2Config,
    settings: SelectorSettings,
    extra: np.ndarray | None = None,
) -> PulseFit:
    """Fit the symbol-spaced pulse of one setting by least squares on the known pattern.

    Model: samples[k] = sum_j pulse[j] * levels[rows[k] - j] (+ c * extra[rows[k]]) + noise,
    with j = 0 .. taps-1 and the cursor at j = pulse_pre. The taps up to
    explicit_post_ui after the cursor are free; the later ones are a sum of
    exponentials (one free amplitude per time constant).

    Arguments:
        samples: the setting's recorded samples (level units).
        rows: their stream indices.
        levels: the level sent for every pattern symbol (nominal or RLM levels).
        extra: optional extra regressor per stream index (the RLM fit).

    The residual autocorrelation is computed inside each segment only (the
    segments are not adjacent in time), divided by the number of products,
    and scaled by N / (N - p) for the p fitted coefficients.
    """
    n_taps = pulse_taps(config)
    explicit = config.pulse_pre + 1 + settings.explicit_post_ui
    if explicit > n_taps:
        raise ValueError("explicit_post_ui is longer than the evaluator's pulse window")
    # Regressor window: window[k, j] = levels[rows[k] - j] for j = 0 .. taps-1.
    # sliding_window_view(levels, taps)[i] is levels[i .. i + taps - 1]; reversed and
    # taken at i = row - taps + 1 it is levels[row], levels[row - 1], ...
    window = sliding_window_view(levels, n_taps)[:, ::-1][rows - (n_taps - 1)]
    # Explicit taps, then the tail: the tail columns weighted by every exponential.
    basis = _tail_basis(n_taps, explicit, settings.tail_time_constants_ui)
    design = np.hstack([window[:, :explicit], window[:, explicit:] @ basis])
    if extra is not None:
        # The extra regressor is one more column.
        design = np.hstack([design, extra[rows][:, None]])
    # Least-squares coefficients and the residual noise.
    coefficients, *_ = np.linalg.lstsq(design, samples, rcond=None)
    residual = samples - design @ coefficients
    extra_coefficient = None
    if extra is not None:
        # Split off the extra coefficient again.
        extra_coefficient = float(coefficients[-1])
        coefficients = coefficients[:-1]
    # The pulse: explicit taps, then the tail rebuilt from its amplitudes.
    pulse = np.concatenate([coefficients[:explicit], basis @ coefficients[explicit:]])
    # Residual autocorrelation inside each segment.
    products = np.zeros(settings.noise_lags)
    counts = np.zeros(settings.noise_lags)
    for run in _contiguous_runs(rows):
        segment = residual[run]
        for lag in range(min(settings.noise_lags, segment.size)):
            products[lag] += segment[: segment.size - lag] @ segment[lag:]
            counts[lag] += segment.size - lag
    n_observations = samples.size
    n_parameters = design.shape[1]
    if n_observations <= n_parameters:
        raise ValueError("too few recorded samples for the pulse fit")
    # Mean product per lag, with the degrees-of-freedom correction.
    residual_lags = products / np.maximum(counts, 1) * n_observations / (n_observations - n_parameters)
    return PulseFit(pulse, residual_lags, extra_coefficient, n_parameters, n_observations)


def inner_level_regressor(symbols: np.ndarray, cursor: int) -> np.ndarray:
    """Regressor for the inner-level mismatch: +-1 where the cursor symbol is an inner level, else 0.

    With RLM, the inner levels are -rlm and +rlm instead of -1 and +1, so the
    received sample gains cursor * (rlm - 1) * u[n - cursor], where u is +1 for
    level +1, -1 for level -1 and 0 for the outer levels. The value at stream
    index n is u of the symbol `cursor` positions earlier.
    """
    nominal = LEVELS[symbols].astype(float)
    # +1 / -1 on the inner levels, 0 on the outer ones.
    inner = np.where(np.abs(nominal) == 1, np.sign(nominal), 0.0)
    # Delay by the cursor position (zeros before the stream starts).
    return np.concatenate([np.zeros(cursor), inner[: inner.size - cursor]])


def estimate_rlm(acquisition: ReferenceAcquisition, config: CtleBenchmarkV2Config, settings: SelectorSettings) -> float:
    """Inner-level ratio RLM estimated from the records at phase 0 (A, B, C).

    Each record is fitted with the nominal levels plus the inner-level
    regressor; its coefficient is cursor * (rlm - 1). The estimate is the mean
    of 1 + coefficient / cursor over those settings.
    """
    cursor = config.pulse_pre
    nominal = LEVELS[acquisition.symbols].astype(float)
    extra = inner_level_regressor(acquisition.symbols, cursor)
    ratios = []
    for item in acquisition.settings:
        # The A/2 record samples off the pulse peak; its cursor tap is smaller and noisier.
        if item.phase_steps != 0:
            continue
        fit = fit_pulse(acquisition.samples[item.name], acquisition.rows[item.name], nominal, config, settings, extra)
        ratios.append(fit.extra_coefficient / fit.pulse[cursor])
    return 1.0 + float(np.mean(ratios))


def rlm_levels(rlm: float) -> np.ndarray:
    """The four PAM4 levels for an inner-level ratio: -3, -rlm, +rlm, +3."""
    return np.array([-3.0, -rlm, rlm, 3.0])


# ------------------------------------------------------- transfer and timing
def reference_spectrum(phase_fit: PulseFit, half_fit: PulseFit, fft_size: int) -> np.ndarray:
    """Real FFT of A's T/2-spaced pulse, interleaved from the A and A/2 fits.

    Element 2j is the A pulse at tap j, element 2j + 1 the A/2 pulse at tap j
    (half a UI later), so the sequence is the pulse every half UI.
    """
    n_taps = phase_fit.pulse.size
    # The FFT must hold the whole T/2 pulse, or its tail would wrap onto its start.
    if fft_size < 2 * n_taps:
        raise ValueError("transfer_fft_size must hold the T/2 pulse (2 x pulse taps)")
    # Interleave: the lock samples at even positions, the half-UI samples at odd ones.
    half_spaced = np.empty(2 * n_taps)
    half_spaced[0::2] = phase_fit.pulse
    half_spaced[1::2] = half_fit.pulse
    # Zero-padded real FFT (bins from 0 to 1 cycle/UI).
    return np.fft.rfft(half_spaced, fft_size)


def transfer_spectra(reference: np.ndarray, model: CatalogModel) -> np.ndarray:
    """Every candidate's T/2 pulse spectrum: A's spectrum times H_c / H_A (Nyquist bin zeroed)."""
    spectra = reference[None, :] * model.transfer_ratios
    # The Nyquist bin of a T/2 sequence (1 cycle/UI) is shared by + and -
    # frequencies; zero it, as filtered_impulse does, so interpolation adds no tone.
    spectra[:, -1] = 0.0
    return spectra


def lock_candidates(spectra: np.ndarray, rule: str, resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clock-recovery lock of every candidate on its reconstructed pulse.

    For each candidate: the coarse peak of its T/2 pulse, then the pulse on a
    fine grid (`resolution` steps per UI) within LOCK_WINDOW_UI of that peak,
    then the evaluator's lock rule on that window.

    Returns (instants, sampling offsets, locked):
        instants: lock instants in T/2 samples (fractional);
        sampling offsets: lock minus pulse peak, in UI (as the evaluator reports);
        locked: False where the rule found no lock point.
    """
    n_candidates, n_bins = spectra.shape
    fft_size = 2 * (n_bins - 1)
    bins = np.arange(n_bins)
    # Coarse pulse every half UI, and its largest sample.
    coarse = np.fft.irfft(spectra, fft_size, axis=1)
    peaks = np.argmax(coarse, axis=1)
    # Fine offsets around the peak, in T/2 samples: one fine step is 2 / resolution of them.
    steps = np.arange(-LOCK_WINDOW_UI * resolution, LOCK_WINDOW_UI * resolution + 1)
    offsets = steps * 2.0 / resolution
    # Inverse real FFT evaluated at arbitrary times t (in T/2 samples):
    # x(t) = (1/N) * sum_k w_k * Re(X_k * exp(j 2 pi k t / N)), with w = 1 at DC,
    # 2 for the inner bins and 0 at Nyquist (zeroed anyway).
    weights = np.full(n_bins, 2.0)
    weights[0] = 1.0
    weights[-1] = 0.0
    # Spectra moved so time 0 is each candidate's coarse peak (a phase ramp).
    centered = spectra * np.exp(2j * np.pi * np.outer(peaks, bins) / fft_size) * weights
    # Pulse at every fine offset: one matrix product for all candidates.
    window = np.real(centered @ np.exp(2j * np.pi * np.outer(bins, offsets) / fft_size)) / fft_size
    instants = np.empty(n_candidates)
    sampling_offsets = np.empty(n_candidates)
    locked = np.empty(n_candidates, dtype=bool)
    for row in range(n_candidates):
        # The evaluator's own rule, on this candidate's fine window.
        index, is_locked = lock_sampling_phase(window[row], resolution, rule)
        instants[row] = peaks[row] + offsets[index]
        # Lock minus peak in UI, as CandidateEvaluationV2.sampling_offset_ui.
        sampling_offsets[row] = (index - int(np.argmax(window[row]))) / resolution
        locked[row] = is_locked
    return instants, sampling_offsets, locked


def sample_spectra(spectra: np.ndarray, instants: np.ndarray, n_pre: int, n_taps: int) -> np.ndarray:
    """Symbol-spaced pulses of every candidate at its lock instant (cursor at n_pre).

    Each spectrum is shifted by the fractional part of its instant (a phase
    ramp), transformed back, and read every second T/2 sample around the
    instant. Positions before the start wrap around the FFT window, where the
    pulse has decayed to nearly zero.
    """
    n_candidates, n_bins = spectra.shape
    fft_size = 2 * (n_bins - 1)
    bins = np.arange(n_bins)
    whole = np.floor(instants)
    fraction = instants - whole
    # x(n + fraction) for every integer n: multiply by exp(j 2 pi k fraction / N).
    shifted = spectra * np.exp(2j * np.pi * np.outer(fraction, bins) / fft_size)
    shifted[:, -1] = 0.0
    samples = np.fft.irfft(shifted, fft_size, axis=1)
    # T/2 positions of the taps: the cursor at the instant, one UI (two T/2 samples) apart.
    taps = np.arange(n_taps) - n_pre
    positions = (whole.astype(int)[:, None] + 2 * taps[None, :]) % fft_size
    return np.take_along_axis(samples, positions, axis=1)


# --------------------------------------------------------------- noise split
@dataclass(frozen=True)
class NoiseSplit:
    """Noise variances fitted to the residual autocorrelation, with the fit's conditioning.

    Units of each variance: input and hf are the white-noise variances before
    their shaping FIRs (as the scenario's sigma_in**2 and sigma_hf**2); post is
    the post-CTLE variance (sigma_post**2); tx is the TX noise variance per
    symbol; crosstalk is the power gain of a flat-coupled PAM4 aggressor (its
    symbols' mean square of 5 included).
    """

    sources: tuple[str, ...]  # fitted noise sources, in NOISE_SOURCES order
    variances: tuple[float, ...]  # fitted variance of each source (non-negative)
    condition_number: float  # condition number of the column-normalized shape matrix
    relative_residual: float  # |shapes @ variances - residual lags| / |residual lags|

    def __post_init__(self) -> None:
        # One variance per source.
        if len(self.sources) != len(self.variances):
            raise ValueError("sources and variances must have the same length")
        # Variances are non-negative numbers.
        if not all(np.isfinite(value) and value >= 0 for value in self.variances):
            raise ValueError("variances must be finite and non-negative")

    def variance(self, source: str) -> float:
        """The fitted variance of one source; 0 when the source is not in the split."""
        return self.variances[self.sources.index(source)] if source in self.sources else 0.0


def noise_shapes(source: str, row: int, fit: PulseFit, model: CatalogModel, lags: int) -> np.ndarray:
    """Residual autocorrelation (lags 0 .. lags-1) that one unit of a noise source gives at one setting.

    row is the setting's CTLE in the catalog model; fit is that setting's pulse
    fit (TX noise passes the same channel and CTLE as the signal, so its shape
    is the fitted pulse's autocorrelation).
    """
    if source == "input":
        return model.input_lags[row, :lags]
    if source == "hf":
        return model.hf_lags[row, :lags]
    if source == "crosstalk":
        return model.crosstalk_lags[row, :lags]
    if source == "post":
        # White noise: all of it at lag 0.
        return np.eye(lags)[0]
    if source == "tx":
        return autocorrelation(fit.pulse, lags)
    raise ValueError(f"unknown noise source {source!r}")


def split_noise(fits: dict[int, PulseFit], model: CatalogModel, settings: SelectorSettings) -> NoiseSplit:
    """Fit every noise source's variance to the residual autocorrelation of the phase-0 settings.

    fits maps a setting's catalog row (A, B, C) to its pulse fit. One equation
    per setting and lag; one unknown per noise source. The shape columns are
    normalized to unit length first (the reported condition number is that of
    the normalized matrix), and the variances are kept non-negative (NNLS).
    """
    lags = settings.noise_lags
    sources = tuple(source for source in NOISE_SOURCES if source in settings.noise_sources)
    blocks = []
    targets = []
    for row, fit in fits.items():
        # One column per source: its shape at this setting.
        blocks.append(np.column_stack([noise_shapes(source, row, fit, model, lags) for source in sources]))
        targets.append(fit.residual_lags[:lags])
    matrix = np.vstack(blocks)
    target = np.concatenate(targets)
    # Normalize every column so no source dominates the fit by its scale alone.
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(norms == 0):
        raise ValueError("a noise shape is zero at every reference setting")
    normalized = matrix / norms
    # Non-negative least squares, then back to variance units.
    solution, _ = nnls(normalized, target)
    variances = solution / norms
    # How much of the residual autocorrelation the fitted shapes leave unexplained (0 = all of it explained).
    residual = float(np.linalg.norm(matrix @ variances - target) / max(np.linalg.norm(target), 1e-300))
    return NoiseSplit(
        sources=sources,
        variances=tuple(float(value) for value in variances),
        condition_number=float(np.linalg.cond(normalized)),
        relative_residual=residual,
    )


def candidate_noise_lags(split: NoiseSplit, model: CatalogModel) -> np.ndarray:
    """Predicted noise autocorrelation (lags 0 .. MODEL_LAGS-1) at every candidate's sampler.

    TX noise is not included: it rides on the signal and enters the figure of
    merit through the pulse.
    """
    lags = split.variance("input") * model.input_lags
    lags = lags + split.variance("hf") * model.hf_lags
    lags = lags + split.variance("crosstalk") * model.crosstalk_lags
    lags = lags.copy()
    # Post-CTLE noise is white: lag 0 only.
    lags[:, 0] += split.variance("post")
    return lags


# ---------------------------------------------------------- figure of merit
def predicted_eye_snr_db(
    pulses: np.ndarray,
    noise_lags: np.ndarray,
    levels: np.ndarray,
    tx_noise_variance: float,
    profile: ReceiverProfile,
    cursor: int,
    slopes: np.ndarray | None = None,
    jitter_variance: float = 0.0,
) -> np.ndarray:
    """Minimum eye SNR (dB) of the MMSE FFE (+ ideal-feedback DFE) of every candidate.

    Arguments:
        pulses: (candidates, taps) symbol-spaced pulses, cursor at `cursor`.
        noise_lags: (candidates, >= FFE taps) noise autocorrelation at the sampler.
        levels: the four transmitted levels (RLM levels).
        tx_noise_variance: TX noise variance per symbol (rides on the levels).
        profile: FFE pre/post taps and DFE taps.
        slopes, jitter_variance: pulse slope (level units per UI) and jitter
            variance (UI**2) for random jitter; None and 0 for none.

    The equalizer is the one the least-squares trainer converges to: it
    minimizes E|f'r - b'x_fb - x_nom[n - D]|**2 with the nominal levels as the
    reference and ideal feedback of the nominal levels. With s = E[x_nom x_tx]
    and P = E[x_tx**2] the solution is f = R^-1 (s h_D), with

        R = (P + tx) T(r_h) + T(r_n) - (s**2 / 5) sum_{k in feedback} h_k h_k',

    where T() is a Toeplitz matrix of autocorrelation lags and h_k the pulse
    taps the FFE sees for the symbol k positions back. The eye of levels a < b
    has SNR 0.5 (g (b - a))**2 / (v_a + v_b), with g = f'h_D the cursor gain
    and v_a the output variance (noise and residual ISI) given level a.
    """
    pulses = np.asarray(pulses, dtype=float)
    noise_lags = np.asarray(noise_lags, dtype=float)
    levels = np.asarray(levels, dtype=float)
    n_candidates, n_taps = pulses.shape
    n_ffe = profile.ffe_pre + 1 + profile.ffe_post
    if noise_lags.shape[0] != n_candidates or noise_lags.shape[1] < n_ffe:
        raise ValueError("noise_lags needs one row per candidate and at least one lag per FFE tap")
    # Delay between a symbol and its equalized estimate.
    delay = cursor + profile.ffe_pre
    # Signal statistics: power of the sent levels, and their correlation with the nominal reference.
    power = float(np.mean(levels**2))
    cross = float(np.mean(levels * LEVELS))

    def taps_for(symbol_delay: int) -> np.ndarray:
        """h_k: the pulse taps the FFE's taps see for the symbol `symbol_delay` positions back."""
        # FFE tap i sees pulse tap (symbol_delay - i).
        index = symbol_delay - np.arange(n_ffe)
        inside = (index >= 0) & (index < n_taps)
        out = np.zeros((n_candidates, n_ffe))
        out[:, inside] = pulses[:, index[inside]]
        return out

    # Toeplitz matrices from autocorrelation lags, for all candidates at once.
    lag_index = np.abs(np.subtract.outer(np.arange(n_ffe), np.arange(n_ffe)))
    noise = noise_lags.copy()
    if slopes is not None and jitter_variance > 0:
        # Jitter's average power is white: tau[n] times the slope-filtered signal.
        noise[:, 0] += jitter_variance * (power + tx_noise_variance) * np.sum(slopes**2, axis=1)
    pulse_lags = autocorrelation(pulses, n_ffe)
    covariance = (power + tx_noise_variance) * pulse_lags[:, lag_index] + noise[:, lag_index]
    # Ideal feedback cancels the symbols it feeds back (as far as they correlate with the nominal levels).
    for feedback in range(delay + 1, delay + 1 + profile.dfe_taps):
        h = taps_for(feedback)
        covariance = covariance - (cross**2 / NOMINAL_POWER) * h[:, :, None] * h[:, None, :]
    # Wiener taps f = R^-1 (s h_D), one solve per candidate.
    cursor_taps = taps_for(delay)
    ffe = np.linalg.solve(covariance, (cross * cursor_taps)[:, :, None])[:, :, 0]
    # Cursor gain and output variance.
    gain = np.sum(ffe * cursor_taps, axis=1)
    output_power = np.einsum("ci,cij,cj->c", ffe, covariance, ffe)
    variance = output_power - gain**2 * power
    # Per-level variance: jitter adds more where the level (and so the slope term) is larger.
    level_variance = np.repeat(variance[:, None], 4, axis=1)
    if slopes is not None and jitter_variance > 0:
        slope_at_cursor = np.zeros((n_candidates, n_ffe))
        index = delay - np.arange(n_ffe)
        inside = (index >= 0) & (index < n_taps)
        slope_at_cursor[:, inside] = slopes[:, index[inside]]
        weight = np.sum(ffe**2 * slope_at_cursor**2, axis=1)
        level_variance = level_variance + jitter_variance * weight[:, None] * (levels[None, :] ** 2 - power)
    # Eye SNR of the three eyes: half the squared gap over the sum of the two level variances.
    gaps = gain[:, None] * np.diff(levels)[None, :]
    spread = level_variance[:, :-1] + level_variance[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        eyes = np.where(spread > 0, 0.5 * gaps**2 / spread, np.inf)
        result = 10.0 * np.log10(np.min(eyes, axis=1))
    # A non-positive gain or a non-finite result cannot be trusted: mark it -inf.
    return np.where((gain > 0) & np.isfinite(result), result, -np.inf)


# ------------------------------------------------------------------ selector
@dataclass(frozen=True, eq=False)
class SelectorPrediction:
    """The selector's prediction for one scenario and receiver profile."""

    candidate_ids: tuple[str, ...]  # catalog order
    predicted_db: np.ndarray = field(repr=False)  # predicted minimum eye SNR per candidate, dB
    chosen_index: int  # candidate with the highest prediction (first one on a tie)
    rlm: float  # estimated inner-level ratio
    noise: NoiseSplit  # fitted noise variances and conditioning
    sampling_offset_ui: np.ndarray = field(repr=False)  # predicted lock minus peak per candidate, UI
    timing_locked: np.ndarray = field(repr=False)  # predicted lock found per candidate
    transfer_misfit: dict  # setting name -> |fitted - transferred pulse|**2 / cursor**2 (B, C)
    acquisition_symbols: int  # acquisition length, symbols

    @property
    def chosen_id(self) -> str:
        """ID of the chosen candidate."""
        return self.candidate_ids[self.chosen_index]


def run_selector(
    acquisition: ReferenceAcquisition,
    model: CatalogModel,
    profile: ReceiverProfile,
    config: CtleBenchmarkV2Config,
    settings: SelectorSettings,
) -> SelectorPrediction:
    """Predict every candidate's eye SNR from one reference acquisition and choose the best."""
    # This selector builds the T/2 pulse from the A/2 record; baud-rate physics has its own selector.
    if not settings.half_ui_reference:
        raise ValueError("run_selector needs the A/2 record; use ctle_physics_baud_v2.run_baud_rate_selector")
    cursor = config.pulse_pre
    resolution = config.timing_resolution
    # The acquisition and the model must use the same reference CTLEs, in the same order.
    expected = (settings.reference_id, settings.reference_id, *settings.noise_reference_ids)
    used = tuple(item.candidate_id for item in acquisition.settings)
    model_ids = (model.candidate_ids[model.reference_index],) * 2 + tuple(
        model.candidate_ids[row] for row in model.noise_reference_indices
    )
    if not used == expected == model_ids:
        raise ValueError("the acquisition, the settings and the catalog model use different reference CTLEs")
    # 1) Level mismatch from the phase-0 records, then the levels sent.
    rlm = estimate_rlm(acquisition, config, settings)
    levels = rlm_levels(rlm)
    sent = levels[acquisition.symbols]
    # 2) Pulse fit of every setting with those levels.
    fits = {
        item.name: fit_pulse(acquisition.samples[item.name], acquisition.rows[item.name], sent, config, settings)
        for item in acquisition.settings
    }
    # 3) A's T/2 pulse, moved to every candidate.
    reference = reference_spectrum(fits[SETTING_A], fits[SETTING_A_HALF], settings.transfer_fft_size)
    spectra = transfer_spectra(reference, model)
    # 4) Each candidate's lock, and its pulse there.
    instants, sampling_offsets, locked = lock_candidates(spectra, profile.timing, resolution)
    pulses = sample_spectra(spectra, instants, cursor, pulse_taps(config))
    # 5) Noise split on the phase-0 settings (A and the noise references), by catalog row.
    rows_by_name = {SETTING_A: model.reference_index}
    for item, row in zip(acquisition.settings[2:], model.noise_reference_indices):
        rows_by_name[item.name] = row
    split = split_noise({rows_by_name[name]: fits[name] for name in rows_by_name}, model, settings)
    # 6) Figure of merit of every candidate.
    predicted = predicted_eye_snr_db(
        pulses, candidate_noise_lags(split, model), levels, split.variance("tx"), profile, cursor
    )
    # Self-check: each noise reference's own fit against its transferred pulse.
    misfit = {}
    for item, row in zip(acquisition.settings[2:], model.noise_reference_indices):
        fitted = fits[item.name].pulse
        misfit[item.name] = float(np.sum((fitted - pulses[row]) ** 2) / fitted[cursor] ** 2)
    return SelectorPrediction(
        candidate_ids=model.candidate_ids,
        predicted_db=predicted,
        chosen_index=int(np.argmax(predicted)),
        rlm=rlm,
        noise=split,
        sampling_offset_ui=sampling_offsets,
        timing_locked=locked,
        transfer_misfit=misfit,
        acquisition_symbols=acquisition.acquisition_symbols,
    )


# -------------------------------------------------------------------- oracle
@dataclass(frozen=True, eq=False)
class OracleInputs:
    """The scenario's true pulses and noise at every candidate's lock, for one timing rule."""

    pulses: np.ndarray = field(repr=False)  # (candidates, taps) true symbol-spaced pulses
    slopes: np.ndarray = field(repr=False)  # (candidates, taps) true pulse slopes, level units per UI
    noise_lags: np.ndarray = field(repr=False)  # (candidates, MODEL_LAGS) true noise autocorrelation
    sampling_offset_ui: np.ndarray = field(repr=False)  # true lock minus peak, UI
    levels: np.ndarray = field(repr=False)  # the four transmitted levels
    tx_noise_variance: float  # TX noise variance per symbol
    jitter_variance: float  # random-jitter variance, UI**2


def oracle_inputs(
    evaluator: CtleV2Evaluator,
    prepared: PreparedScenarioV2,
    catalog: Sequence[CtleV2Candidate],
    rule: str,
) -> OracleInputs:
    """True inputs of the figure of merit for every candidate (uses the scenario's truth).

    Crosstalk with a fixed phase gives its autocorrelation at that phase; a
    drifting one is averaged over its phase table, as the evaluator's long
    measurement averages it. Uses the evaluator's private helpers, as
    simulate_acquisition does.
    """
    config = evaluator.config
    scenario = prepared.scenario
    resolution = config.timing_resolution
    n_taps = pulse_taps(config)
    pulses = np.empty((len(catalog), n_taps))
    slopes = np.empty((len(catalog), n_taps))
    noise = np.zeros((len(catalog), MODEL_LAGS))
    offsets = np.empty(len(catalog))
    for row, candidate in enumerate(catalog):
        # Exactly the evaluator's steps 1-6 for this candidate.
        response = candidate_response(candidate, evaluator._frequencies, config.afe_bandwidth, scenario.corner)
        fine = evaluator._symbol_response(prepared.channel_impulse, response)
        instant, _ = lock_sampling_phase(fine, resolution, rule)
        offsets[row] = (instant - int(np.argmax(fine))) / resolution
        pulses[row] = sample_symbol_spaced(fine, instant, resolution, config.pulse_pre, config.pulse_post)
        slopes[row] = pulse_slope(fine, instant, resolution, config.pulse_pre, config.pulse_post)
        # Input noise through this candidate (true corner).
        taps = noise_shaping_taps_v2(
            candidate, config.samples_per_ui, config.noise_taps, config.noise_fft_size, config.afe_bandwidth, scenario.corner
        )
        noise[row] += scenario.sigma_in**2 * autocorrelation(taps, MODEL_LAGS)
        if scenario.sigma_hf > 0:
            hf_taps = noise_shaping_taps_v2(
                candidate,
                config.samples_per_ui,
                config.noise_taps,
                config.noise_fft_size,
                config.afe_bandwidth,
                scenario.corner,
                "hf_output",
            )
            noise[row] += scenario.sigma_hf**2 * autocorrelation(hf_taps, MODEL_LAGS)
        # Post-CTLE noise is white.
        noise[row, 0] += scenario.sigma_post**2
        # Each aggressor: its PAM4 symbols (mean square 5) through its pulse.
        for table in evaluator._crosstalk_pulses(prepared, response, instant).values():
            if table.ndim == 1:
                noise[row] += NOMINAL_POWER * autocorrelation(table, MODEL_LAGS)
            else:
                # Drifting phase: every row of the table is one phase; average them.
                noise[row] += NOMINAL_POWER * np.mean(autocorrelation(table, MODEL_LAGS), axis=0)
    transmitter = scenario.transmitter
    levels = LEVELS.astype(float) if transmitter is None else np.asarray(transmitter.levels, dtype=float)
    tx_variance = 0.0 if transmitter is None else float(transmitter.noise_sigma**2)
    return OracleInputs(
        pulses=pulses,
        slopes=slopes,
        noise_lags=noise,
        sampling_offset_ui=offsets,
        levels=levels,
        tx_noise_variance=tx_variance,
        jitter_variance=float(scenario.jitter_rms_ui**2),
    )


def oracle_prediction(inputs: OracleInputs, profile: ReceiverProfile, config: CtleBenchmarkV2Config) -> np.ndarray:
    """The figure of merit of every candidate with the true inputs (dB)."""
    return predicted_eye_snr_db(
        inputs.pulses,
        inputs.noise_lags,
        inputs.levels,
        inputs.tx_noise_variance,
        profile,
        config.pulse_pre,
        inputs.slopes,
        inputs.jitter_variance,
    )


# ---------------------------------------------------------------------- cost
def operation_count(
    n_candidates: int,
    profile: ReceiverProfile,
    config: CtleBenchmarkV2Config,
    settings: SelectorSettings,
) -> dict[str, int]:
    """Real multiply-accumulate operations of one selection, by step (an estimate).

    Assumptions: the pattern and the recorded rows are fixed, so each least-
    squares fit is a precomputed matrix times the samples (p MACs per sample),
    plus p per sample for the residual; an N-point real FFT costs about
    2 N log2(N); a complex product costs 4 real MACs.
    """
    # Sizes of every step.
    n_taps = pulse_taps(config)  # symbol-spaced pulse taps (205)
    explicit = config.pulse_pre + 1 + settings.explicit_post_ui  # explicit taps of the pulse fit (45)
    parameters = explicit + len(settings.tail_time_constants_ui)  # fitted coefficients per setting (48)
    recorded = settings.segments_per_setting * settings.segment_symbols  # recorded samples per setting (4000)
    n_settings = (2 if settings.half_ui_reference else 1) + len(settings.noise_reference_ids)  # A, A/2 (if recorded), noise references
    n_phase0 = 1 + len(settings.noise_reference_ids)  # settings sampled at their lock (RLM and noise split)
    fft = int(2 * settings.transfer_fft_size * np.log2(settings.transfer_fft_size))  # one real FFT
    bins = settings.transfer_fft_size // 2 + 1  # real-FFT bins
    window = 2 * LOCK_WINDOW_UI * config.timing_resolution + 1  # fine points of the lock window (257)
    n_ffe = profile.ffe_pre + 1 + profile.ffe_post  # FFE taps of the profile
    sources = len(settings.noise_sources)  # noise sources in the split
    # Steps done once per acquisition.
    once = {
        # RLM pass (one more regressor) on the phase-0 records, then the final fits.
        "pulse_fits": n_phase0 * 2 * recorded * (parameters + 1) + n_settings * 2 * recorded * parameters,
        "residual_lags": n_settings * recorded * settings.noise_lags,
        "reference_fft": fft,
    }
    # Steps done for every candidate.
    per_candidate = {
        "transfer": 4 * bins,
        "coarse_pulse": fft,
        # The lock window: a phase ramp, then a real part of a complex product per point and bin.
        "lock_window": 4 * bins + 2 * bins * window,
        "locked_pulse": 4 * bins + fft,
        "noise_model": sources * MODEL_LAGS,
        # Pulse autocorrelation, covariance (with the DFE update), Cholesky solve and quadratic forms.
        "figure_of_merit": n_ffe * n_taps + n_ffe**2 * (1 + profile.dfe_taps) + n_ffe**3 // 3 + 3 * n_ffe**2,
    }
    # Total: the one-time steps plus every candidate's steps.
    total = sum(once.values()) + n_candidates * sum(per_candidate.values())
    counts = {f"once_{name}": value for name, value in once.items()}
    counts.update({f"per_candidate_{name}": value for name, value in per_candidate.items()})
    counts["total"] = int(total)
    return counts
