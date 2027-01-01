"""Stage 3 fast evaluator: a short measurement of one candidate with its own random streams.

The full evaluator (ctle_benchmark_v2) measures every candidate on 50,000
training and 50,000 measured symbols, and every candidate of a scenario shares
the same random streams (common random numbers). That makes its labels precise,
but hardware cannot do it: a receiver measures one setting after another, each
time with new noise. The V2 plan (section 5.4, frozen for Stage 3 in section
9.1) defines a fast evaluator that a receiver could run:

1. switch the CTLE, then wait for it to settle (256 symbols);
2. train the FFE (and the DFE) by least squares on 2,000 known symbols;
3. measure the CMIS minimum eye SNR on the next 8,000 symbols;
4. use new, independent symbol and noise streams for every measurement.

It is the Stage 1b evaluator itself, with shorter streams and a new seed per
measurement, so fast and full results differ only by length, training and
noise, never by a second implementation of the signal model.

Symbols charged per fast measurement: the settle, the FFE's delay, the
training and the measured symbols (10,261 to 10,263). The simulation also
draws a second warm-up in front of the measured symbols, because it keeps
training and measurement in separate streams; hardware measures right after
training, so that warm-up is not charged.

Idealization: the clock lock uses the candidate's true pulse (the evaluator's
rule, as in the labels). There is no lock noise and no clock-recovery time.

Units: symbols and UI (one symbol is one UI); scores in dB.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np

from .adapt import decision_delay
from .ctle_benchmark_v2 import (
    TRAINERS,
    CandidateEvaluationV2,
    CoarseToFineResultV2,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    ReceiverProfile,
    coarse_to_fine_search_v2,
)
from .ctle_cascade_v2 import CtleV2Candidate

# Version of the fast evaluator's definition. Change it whenever a default or
# the stream rule changes, so results cannot be mixed.
FAST_EVALUATOR_VERSION = "v2-fast-evaluator-v1"

# Marker in the seed of every Stage 3 measurement, so its streams never
# coincide with the evaluator's own streams (marker 2) or with the Stage 2
# acquisition's (marker 22).
STREAM_MARKER = 33

# Task codes in the seed of every measurement. Append new codes at the end;
# never renumber, or the streams of old runs change.
TASK_TOP = 0  # a fast measurement of one of the physics selector's top 5
TASK_SEARCH = 1  # a fast measurement inside the coarse-to-fine search
TASK_FULL = 2  # the seed of a full repeat (one per draw)
TASK_NLMS = 3  # the NLMS sensitivity's fast measurement of a top-5 candidate


@dataclass(frozen=True)
class FastSettings:
    """What defines one fast measurement, with the frozen Stage 3 values (plan section 9.1)."""

    training_symbols: int = 2_000  # LS training rows after the settle and the FFE delay
    measurement_symbols: int = 8_000  # measured symbols after the settle and the FFE delay
    trainer: str = "ls"  # "ls" (the Stage 3 choice) or "nlms" (the P4 sensitivity)
    random_aggressor_phase: bool = True  # drifting aggressors start at a random phase per measurement

    def __post_init__(self) -> None:
        # Symbol counts must be real, positive integers (True and False are rejected).
        for name in ("training_symbols", "measurement_symbols"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        # Only the evaluator's trainers exist.
        if self.trainer not in TRAINERS:
            raise ValueError(f"trainer must be one of {TRAINERS}")
        # The phase switch is a plain flag.
        if not isinstance(self.random_aggressor_phase, bool):
            raise ValueError("random_aggressor_phase must be True or False")


# ------------------------------------------------------------ symbol counts
def settle_symbols(profile: ReceiverProfile, config: CtleBenchmarkV2Config) -> int:
    """Symbols the evaluator drops at the start of every stream: the settle, in symbols (= UI).

    This is the evaluator's own warm-up (ctle_benchmark_v2, evaluate, step 8):
    the longest of the pulse window plus the equalizer span, the noise filter
    and the crosstalk window. After it every response in the model is complete.
    For the Stage 1b settings it is 256 for every profile (the noise filter).
    """
    # FFE taps of this profile: pre-cursor taps, the main tap, post-cursor taps.
    n_ffe = profile.ffe_pre + 1 + profile.ffe_post
    # The symbol-spaced pulse window: pre-cursors, the cursor and post-cursors (205 taps).
    pulse = config.pulse_pre + 1 + config.pulse_post
    # The longest crosstalk window the evaluator keeps (up to 8 taps before its peak, 200 after).
    crosstalk = config.crosstalk_pre + 1 + config.pulse_post
    return max(pulse + n_ffe + profile.dfe_taps, config.noise_taps, crosstalk)


def stream_lengths(profile: ReceiverProfile, config: CtleBenchmarkV2Config, settings: FastSettings) -> tuple[int, int]:
    """(training stream, measurement stream) lengths in symbols.

    Each stream holds the settle, the FFE's delay (the main tap sees symbol m
    at sample m + delay) and then the symbols actually used, so the LS fit has
    exactly training_symbols rows and the eye SNR exactly measurement_symbols
    samples.
    """
    # Symbols dropped at the start of each stream.
    settle = settle_symbols(profile, config)
    # Delay between a symbol and its equalized estimate: the cursor position plus the FFE's pre-taps.
    delay = decision_delay(config.pulse_pre, profile.ffe_pre)
    return settle + delay + settings.training_symbols, settle + delay + settings.measurement_symbols


def fast_config(profile: ReceiverProfile, config: CtleBenchmarkV2Config, settings: FastSettings) -> CtleBenchmarkV2Config:
    """The evaluator settings of a fast measurement: the labels' settings with short streams."""
    training, measurement = stream_lengths(profile, config, settings)
    # Everything else (catalog model, AFE, pulse window, clock rule) stays as in the labels.
    return replace(config, adaptation_symbols=training, measurement_symbols=measurement, trainer=settings.trainer)


def charged_symbols(profile: ReceiverProfile, config: CtleBenchmarkV2Config, settings: FastSettings) -> int:
    """Symbols one fast measurement costs a receiver, from the CTLE switch to the end of the measurement.

    settle + FFE delay + training + measured symbols. The simulation's second
    warm-up (in front of its separate measurement stream) is not charged:
    hardware measures right after training, on the same running signal.
    """
    # The training stream already holds the settle, the delay and the training symbols.
    training_stream, _ = stream_lengths(profile, config, settings)
    return training_stream + settings.measurement_symbols


# ---------------------------------------------------------------- streams
def scenario_key(scenario_id: str) -> int:
    """A stable number for a scenario ID (CRC-32), so two scenarios that share a seed still get their own streams."""
    return zlib.crc32(scenario_id.encode("utf-8"))


def measurement_seed(scenario_seed: int, key_values: Sequence[int], resolution: int) -> tuple[int, int]:
    """(new scenario seed, aggressor start phase in fine steps) for one measurement.

    key_values names the measurement, for example (scenario key, profile
    number, draw, task code, candidate index). Every different key gives
    independent values; the same key always gives the same ones, so a
    stopped run resumes exactly.
    """
    # Seed entropy: the scenario's own seed, this module's marker and the key.
    sequence = np.random.SeedSequence((int(scenario_seed), STREAM_MARKER, *(int(value) for value in key_values)))
    # Two independent children: one for the evaluator's streams, one for the phase.
    seed_child, phase_child = sequence.spawn(2)
    # A 64-bit seed from two 32-bit words; the evaluator's prepare spawns every stream from it.
    words = seed_child.generate_state(2, dtype=np.uint32)
    seed = (int(words[0]) << 32) | int(words[1])
    # A uniform start phase: one of `resolution` fine steps of one UI.
    phase = int(np.random.default_rng(phase_child).integers(0, resolution))
    return seed, phase


def measurement_scenario(
    scenario: CtleScenarioV2, key_values: Sequence[int], resolution: int, random_phase: bool = True
) -> CtleScenarioV2:
    """The scenario as one fast measurement sees it: a new seed and, for drifting aggressors, a random start phase.

    A drifting aggressor moves 100 ppm x 8,000 symbols = 0.8 UI during one fast
    measurement, so without a random start every measurement would see the same
    part of the phase cycle. A fixed-phase aggressor keeps its phase: that phase
    is a property of the link, not of the measurement.
    """
    seed, phase = measurement_seed(scenario.seed, key_values, resolution)
    changes: dict[str, object] = {"seed": seed}
    crosstalk = scenario.crosstalk
    if random_phase and crosstalk is not None and crosstalk.frequency_offset_ppm != 0:
        # The aggressors start `phase` fine steps into the UI (0 <= phase_offset_ui < 1).
        changes["crosstalk"] = replace(crosstalk, phase_offset_ui=phase / resolution)
    return replace(scenario, **changes)


def full_repeat_scenario(scenario: CtleScenarioV2, key_values: Sequence[int], resolution: int) -> CtleScenarioV2:
    """The scenario with a new seed only: the full evaluator re-run on its own independent streams.

    The aggressors keep the labels' start phase: over 50,000 symbols a
    drifting aggressor passes through every phase several times anyway.
    """
    seed, _ = measurement_seed(scenario.seed, key_values, resolution)
    return replace(scenario, seed=seed)


# -------------------------------------------------------------- evaluator
class FastEvaluator:
    """Fast measurements of one receiver profile: the Stage 1b evaluator on short, fresh streams.

    Usage: ``FastEvaluator(profile, label_config).measure(scenario, candidate, key)``.
    Every call draws its own streams (from the key), so two calls are
    independent measurements, as on hardware.
    """

    def __init__(
        self,
        profile: ReceiverProfile,
        config: CtleBenchmarkV2Config,
        settings: FastSettings = FastSettings(),
    ) -> None:
        self.profile = profile
        self.settings = settings
        # The labels' settings (the fast settings are derived from them).
        self.config = config
        # The evaluator with short streams and the chosen trainer.
        self.evaluator = CtleV2Evaluator(profile, fast_config(profile, config, settings))
        # Symbols one measurement costs (see charged_symbols).
        self.charged_symbols = charged_symbols(profile, config, settings)

    def measure(self, scenario: CtleScenarioV2, candidate: CtleV2Candidate, key_values: Sequence[int]) -> CandidateEvaluationV2:
        """One fast measurement of one candidate, on the streams named by key_values."""
        # The scenario with this measurement's own seed (and aggressor start phase).
        own = measurement_scenario(scenario, key_values, self.config.timing_resolution, self.settings.random_aggressor_phase)
        # Channel, crosstalk sources and the short random streams.
        prepared = self.evaluator.prepare(own)
        # Settle, train, measure: the evaluator's own steps.
        return self.evaluator.evaluate(prepared, candidate)


def search_measure(
    evaluator: FastEvaluator,
    scenario: CtleScenarioV2,
    catalog: tuple[CtleV2Candidate, ...],
    key_values: Sequence[int],
) -> Callable[[CtleV2Candidate], CandidateEvaluationV2]:
    """The measure function of a fast search: one independent fast measurement per candidate.

    The candidate's catalog index is appended to key_values, so every
    measured candidate gets its own streams.
    """
    # Catalog position of every candidate: the last part of its measurement key.
    index_of = {candidate.candidate_id: k for k, candidate in enumerate(catalog)}

    def measure(candidate: CtleV2Candidate) -> CandidateEvaluationV2:
        """One fast measurement inside the search."""
        return evaluator.measure(scenario, candidate, (*key_values, index_of[candidate.candidate_id]))

    return measure


def fast_search(
    evaluator: FastEvaluator,
    scenario: CtleScenarioV2,
    catalog: tuple[CtleV2Candidate, ...],
    key_values: Sequence[int],
) -> CoarseToFineResultV2:
    """The Stage 1b coarse-to-fine search, with one independent fast measurement per candidate.

    The search is the benchmark's own (coarse_to_fine_search_v2); only the
    measurement changes (search_measure). The search measures each candidate
    once, so noise can change its path, as on hardware.
    """
    return coarse_to_fine_search_v2(search_measure(evaluator, scenario, catalog, key_values), catalog)
