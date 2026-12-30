"""Stage 1b diagnostic: does the CTLE choice still matter on the extended profile?

This is the Stage 1b exit gate of docs/design_doc/ML_EQUALIZER_V2_PLAN.md
(section 9): "Stage 1a diagnostic rerun on the extended profile; the gate
still holds". Benchmark profile ml-equalizer-3stage-sim-v2b adds two things
to the Stage 1a profile:

* the 1715-candidate catalog: every CTLE stage gets codes -2 and -1 below
  code 0 (the catalog-range probe, ctle_v2_range_probe, showed the gain);
* the rest of the V2 plan's section 5.1 as scenario terms: reflections at
  fractional delays, a TX FFE, level mismatch (RLM) and TX noise, sigma_HF
  (noise from the high-frequency CTLE stage), a drifting aggressor clock,
  random jitter and PVT corners.

Three scenario families, 72 scenarios:

* base (24): the Stage 1a scenarios, unchanged, with every Stage 1b term
  off. Their 625-candidate part reproduces a Stage 1a run exactly
  (--check-against checks that).
* extended (24): the same channels, noise and crosstalk levels with the
  terms every link has, at planning values: TX noise at SNR_TX 31 dB, RLM
  0.96, sigma_HF 1.4 mV, random jitter 0.01 UI rms and, where there is
  crosstalk, aggressors 100 ppm off the victim's clock. This family is the
  "Stage 1a diagnostic on the extended profile" of the gate.
* stress (24): one term at a time, at a stronger value, added to two base
  scenarios (12 and 28 dB loss, skin share 0.65, low noise, 3 mV crosstalk):
  reflections, TX FFE presets, RLM, TX noise, sigma_HF, clock drift, jitter
  and PVT corners. A variant shares its center's random streams, so its
  difference to the center is the effect of that one term (a paired
  comparison).

For every receiver profile (P1-P4) and scenario, all 1715 candidates are
measured. The smaller catalogs are parts of the same measurements: 625 (the
Stage 1a catalog, every stage code 0..4) and 125 (the v1 catalog: also the
shelf off).

Gate (fixed before any Stage 1b run): Stage 1b passes if at least one
profile has a mean oracle headroom over the v1 reference ctle-S0-L2-M2-H2 of
at least 0.5 dB with the 1715-candidate catalog in the extended family.
Everything else is reported next to it; no scenario is ever dropped.

Usage (the output directory must not exist yet):

    python -m serdes_sim.ctle_v2b_diagnostic --output data/ml_equalizer/v2-stage1b-diagnostic \
        --check-against data/ml_equalizer/v2-stage1a-diagnostic
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import scipy

from . import __version__
from . import ctle_v2_diagnostic as stage1a
from .ctle_benchmark_v2 import (
    BENCHMARK_ID_V2B,
    RECEIVER_PROFILES,
    TRAINERS,
    CandidateEvaluationV2,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    FractionalEcho,
    TransmitterImpairment,
    input_noise_sigma,
)
from .ctle_cascade_v2 import (
    EXTENDED_STAGE_CODES,
    STAGE_NAMES,
    CtleCorner,
    CtleV2Candidate,
    center_candidate,
    ctle_v2_catalog,
    extended_stage_settings,
    v1_reference_candidate,
    v1_stage_settings,
)
from .ctle_v2_analysis import DiagnosticRun, finite_difference, load_run

# Version of this diagnostic's scenario families, metrics and gate. Change it
# whenever one of them changes, so reports from different definitions cannot be mixed.
DIAGNOSTIC_VERSION = "v2-stage1b-diagnostic-v1"

# Default output folders (both under data/, which is not committed).
DEFAULT_OUTPUT = Path("data/ml_equalizer/v2-stage1b-diagnostic")
DEFAULT_QUICK_OUTPUT = Path("data/ml_equalizer/v2-stage1b-diagnostic-quick")

# The scenario families, in report order, and the family the gate is computed on.
FAMILIES = ("base", "extended", "stress")
GATE_FAMILY = "extended"

# The three nested catalogs: v1 (125), Stage 1a (625) and Stage 1b (1715).
CATALOG_NAMES = ("125", "625", "1715")
# The catalog the gate uses: the extended profile's own catalog.
GATE_CATALOG = "1715"

# Planning values of the extended family: terms every link has.
EXTENDED_TX_SNR_DB = 31.0  # COM's TX SNR (V2 plan, section 3.6), the middle of 29-33 dB
EXTENDED_RLM = 0.96  # the middle of the planning range 0.92-1.0
EXTENDED_HF_NOISE_MV = 1.4  # the thesis' integrated CTLE noise (Aggarwal 4.3), mostly from the HF stage
EXTENDED_JITTER_UI = 0.01  # the middle of the random-jitter range 0-0.02 UI rms
EXTENDED_DRIFT_PPM = 100.0  # an aggressor clock 100 ppm off the victim's (Ethernet: +-100 ppm per clock)

# The two base scenarios the stress variants start from: low and high loss, the
# larger skin share, low noise and 3 mV of crosstalk (so the drift variant applies).
STRESS_CENTER_IDS = ("loss-12-skin-065-noise-low-xt-icn3", "loss-28-skin-065-noise-low-xt-icn3")

# The consistency check accepts score differences up to this size: floating-point
# noise only. The evaluator is deterministic, so equal settings give equal scores.
CHECK_TOLERANCE_DB = 1e-6

# Quick mode: short streams and three scenarios, only to check that the command
# runs end to end: one stress center, its extended version (TX noise, RLM,
# sigma_HF, jitter and clock drift) and one stress variant (reflections), so
# both paired comparisons appear in the report. The unit tests cover every term.
QUICK_SYMBOLS = 4_000
QUICK_SCENARIO_IDS = (
    "loss-12-skin-065-noise-low-xt-icn3",
    "ext-loss-12-skin-065-noise-low-xt-icn3",
    "stress-refl-notch-loss-12-skin-065-noise-low-xt-icn3",
)

# Columns of candidate_scores.csv: the Stage 1a columns plus the family and the
# 625-catalog flag. ctle_v2_analysis reads these files too.
CANDIDATE_FIELDS = (
    "profile",
    "scenario_id",
    "family",
    "candidate_id",
    "shelf_code",
    "low_code",
    "mid_code",
    "high_code",
    "in_v1_catalog",
    "in_625_catalog",
    "valid",
    "invalid_reason",
    "minimum_eye_snr_db",
    "eye_snr_0_db",
    "eye_snr_1_db",
    "eye_snr_2_db",
    "training_mse",
    "sampling_offset_ui",
    "timing_locked",
    "decision_errors",
    "measured_symbols",
    "ltp_valid",
    "ltp_minimum_eye_db",
)

# Columns of scenario_summary.csv: one row per profile, scenario and catalog.
SCENARIO_FIELDS = (
    "profile",
    "scenario_id",
    "family",
    "variant",
    "base_id",
    "loss_db",
    "skin_fraction",
    "noise",
    "crosstalk",
    "catalog",
    *stage1a.METRIC_FIELDS,
    "oracle_low_code",
    "oracle_mid_code",
    "oracle_high_code",
    "shelf_benefit_db",
    "range_benefit_db",
)


@dataclass(frozen=True)
class StressVariant:
    """One stress variant: a Stage 1b term at a stronger value, added to a base scenario.

    Only the fields that differ from their defaults are applied, so a
    variant changes exactly one kind of term.
    """

    name: str  # short label used in scenario IDs, e.g. "refl-notch"
    description: str  # what it does, for the manifest and the report
    reflections: tuple[FractionalEcho, ...] = ()  # echoes at fractional delays
    transmitter: TransmitterImpairment | None = None  # TX FFE, RLM or TX noise
    hf_noise_mv: float = 0.0  # sigma_HF, declared in mV rms (as the input noise)
    jitter_rms_ui: float = 0.0  # random jitter rms in UI
    drift_ppm: float = 0.0  # aggressor clock-frequency offset in ppm
    corner: CtleCorner | None = None  # PVT corner

    def __post_init__(self) -> None:
        # The name becomes part of scenario IDs, so it must be a non-empty word.
        if not isinstance(self.name, str) or not self.name or " " in self.name:
            raise ValueError("a stress variant needs a non-empty name without spaces")
        # The numbers must be real; noise and jitter cannot be negative.
        if not np.isfinite((self.hf_noise_mv, self.jitter_rms_ui, self.drift_ppm)).all():
            raise ValueError("stress variant values must be finite")
        if self.hf_noise_mv < 0 or self.jitter_rms_ui < 0:
            raise ValueError("hf_noise_mv and jitter_rms_ui must be non-negative")
        # The scenario checks the rest (types, ranges) when the variant is applied.


# The twelve stress variants (planning values inside the V2 plan's section 7.1 ranges).
STRESS_VARIANTS = (
    # Reflections. An uncancelled echo of amplitude rho caps a PAM4 eye SNR
    # near 0.2 / rho**2 (19 dB for rho = 0.05), so 0.05 is already a real stress.
    # The echo at 7.4 UI lies beyond what P1 (4 post-cursor FFE taps) and P4
    # (2 post-cursor FFE taps plus 4 DFE taps) can cancel, but inside the FFE of
    # P2 (8 post-cursor taps) and P3 (12), which can cancel it.
    StressVariant(
        "refl-echo",
        "one echo, rho 0.05 at 7.4 UI (beyond the equalizer span of P1 and P4, inside the FFE span of P2 and P3)",
        reflections=(FractionalEcho(0.05, 7.4),),
    ),
    # Both echoes are in antiphase at 0.45 cycles/UI (0.45 x 10/3 = 1.5 and
    # 0.45 x 50/9 = 2.5 cycles), so the channel has a 1 - 0.2 = -1.9 dB notch there.
    StressVariant(
        "refl-notch",
        "two echoes, rho 0.10 at 3.33 UI and 5.56 UI: a -1.9 dB notch at 0.45 cycles/UI",
        reflections=(FractionalEcho(0.10, 10 / 3), FractionalEcho(0.10, 50 / 9)),
    ),
    # TX FFE presets inside COM-like ranges (pre-cursor down to -0.15, post-cursor down to -0.25).
    StressVariant(
        "tx-ffe-mild",
        "TX FFE pre-cursor -0.05, post-cursor -0.10 (main 0.85)",
        transmitter=TransmitterImpairment(ffe_pre=-0.05, ffe_post=-0.10),
    ),
    StressVariant(
        "tx-ffe-strong",
        "TX FFE pre-cursor -0.10, post-cursor -0.20 (main 0.70)",
        transmitter=TransmitterImpairment(ffe_pre=-0.10, ffe_post=-0.20),
    ),
    StressVariant("rlm", "level mismatch RLM 0.92 (COM's value)", transmitter=TransmitterImpairment(rlm=0.92)),
    StressVariant("tx-noise", "TX noise at SNR_TX 29 dB", transmitter=TransmitterImpairment(snr_db=29.0)),
    StressVariant("hf-noise", "sigma_HF 3 mV rms", hf_noise_mv=3.0),
    StressVariant("xt-drift", "aggressor clocks 100 ppm off the victim's", drift_ppm=100.0),
    StressVariant("rj", "random jitter 0.02 UI rms", jitter_rms_ui=0.02),
    StressVariant(
        "pvt-slow",
        "slow corner: zeros and poles x0.88, parasitic poles x0.80, AFE bandwidth x0.90",
        corner=CtleCorner(zero_scale=0.88, pole_scale=0.88, parasitic_scale=0.80, afe_scale=0.90),
    ),
    StressVariant(
        "pvt-fast",
        "fast corner: zeros and poles x1.12, parasitic poles x1.10, AFE bandwidth x1.10",
        corner=CtleCorner(zero_scale=1.12, pole_scale=1.12, parasitic_scale=1.10, afe_scale=1.10),
    ),
    # Unequal zero and pole scales change the peaking: the "peaking-Q change".
    StressVariant(
        "pvt-peaking",
        "strong-peaking corner: zeros x0.94, first poles x1.06",
        corner=CtleCorner(zero_scale=0.94, pole_scale=1.06),
    ),
)


@dataclass(frozen=True)
class Stage1bScenario:
    """One declared Stage 1b scenario: its ID, family, origin and what is simulated."""

    scenario_id: str  # e.g. "ext-loss-20-skin-065-noise-low-xt-icn3"
    family: str  # "base", "extended" or "stress"
    variant: str  # the stress variant's name ("" outside the stress family)
    base_id: str  # the Stage 1a scenario it is built from (its own ID in the base family)
    noise: stage1a.NoiseSetting  # declared noise level of the base scenario
    crosstalk: stage1a.CrosstalkSetting  # declared crosstalk level of the base scenario
    hf_noise_mv: float  # declared sigma_HF in mV rms (0 = none)
    scenario: CtleScenarioV2  # the evaluator's scenario, in level units

    def __post_init__(self) -> None:
        # Only the declared families exist.
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        # A stress scenario names its variant; the other families have none.
        if (self.family == "stress") != bool(self.variant):
            raise ValueError("a stress scenario needs a variant name, and only a stress scenario has one")
        # A base scenario is its own base.
        if self.family == "base" and self.base_id != self.scenario_id:
            raise ValueError("a base scenario's base_id must be its own ID")
        if not (np.isfinite(self.hf_noise_mv) and self.hf_noise_mv >= 0):
            raise ValueError("hf_noise_mv must be finite and non-negative")


@dataclass(frozen=True, eq=False)
class MeasuredScenario:
    """The evaluations of one profile in one scenario, kept small for a 1715-candidate run.

    The bulky LTP histograms are dropped (results carry ltp=None); the two
    LTP values that candidate_scores.csv needs are kept beside them.
    (eq=False: arrays cannot be compared with ==, and nothing needs to.)
    """

    results: tuple[CandidateEvaluationV2, ...] = field(repr=False)  # catalog order, without LTP
    ltp_valid: tuple = field(repr=False)  # LTP validity per candidate (None if not measured)
    ltp_minimum_eye_db: np.ndarray = field(repr=False)  # worst-eye LTP per candidate (NaN if missing)

    def __post_init__(self) -> None:
        # One entry per candidate in all three.
        if not len(self.results) == len(self.ltp_valid) == len(self.ltp_minimum_eye_db):
            raise ValueError("results, ltp_valid and ltp_minimum_eye_db must have one entry per candidate")


# Signature of the function that measures one profile in one scenario. Tests
# can pass a fake one to run_diagnostic.
Measure = Callable[[str, CtleScenarioV2, CtleBenchmarkV2Config], Sequence[CandidateEvaluationV2]]

# Stage 1a's small helpers are reused as they are: _column (the numbers of one
# column), _mean_by_loss (means per loss level), _fmt (a number for the report)
# and _csv_value (NaN as an empty CSV cell).
_column = stage1a._column
_mean_by_loss = stage1a._mean_by_loss
_fmt = stage1a._fmt
_csv_value = stage1a._csv_value


# ----------------------------------------------------------------- scenarios
def stress_scenario(scenario: CtleScenarioV2, variant: StressVariant, config: CtleBenchmarkV2Config) -> CtleScenarioV2:
    """The base scenario with one stress variant's term added (every other field unchanged)."""
    # Scenario fields to change, by name; a variant sets only one kind of term.
    changes = {}
    # Echoes at fractional delays.
    if variant.reflections:
        changes["reflections"] = variant.reflections
    # TX FFE, level mismatch or TX noise.
    if variant.transmitter is not None:
        changes["transmitter"] = variant.transmitter
    # Noise at the HF stage's output, declared like the input noise: its rms
    # after the AFE alone, converted from mV to level units first.
    if variant.hf_noise_mv:
        changes["sigma_hf"] = input_noise_sigma(
            variant.hf_noise_mv / stage1a.LEVEL_UNIT_MV, config.samples_per_ui, config.afe_bandwidth
        )
    # Random jitter of the sampling instant (UI rms).
    if variant.jitter_rms_ui:
        changes["jitter_rms_ui"] = variant.jitter_rms_ui
    # Aggressor clock offset: the same aggressors, now with a drifting phase.
    if variant.drift_ppm:
        # The drift needs aggressors to act on.
        if scenario.crosstalk is None:
            raise ValueError(f"stress variant {variant.name} needs a base scenario with crosstalk")
        changes["crosstalk"] = replace(scenario.crosstalk, frequency_offset_ppm=variant.drift_ppm)
    # PVT corner of the CTLE and AFE.
    if variant.corner is not None:
        changes["corner"] = variant.corner
    # dataclasses.replace builds a new, validated scenario with only these fields changed.
    return replace(scenario, **changes)


def extended_scenario(scenario: CtleScenarioV2, config: CtleBenchmarkV2Config) -> CtleScenarioV2:
    """The base scenario with the extended family's terms at their planning values."""
    # Aggressors, if any, drift instead of keeping the fixed 0.37-UI phase.
    crosstalk = scenario.crosstalk
    if crosstalk is not None:
        crosstalk = replace(crosstalk, frequency_offset_ppm=EXTENDED_DRIFT_PPM)
    return replace(
        scenario,
        crosstalk=crosstalk,
        # TX noise and level mismatch; no TX FFE (presets are a stress factor).
        transmitter=TransmitterImpairment(rlm=EXTENDED_RLM, snr_db=EXTENDED_TX_SNR_DB),
        # sigma_HF declared like the input noise: its rms after the AFE alone.
        sigma_hf=input_noise_sigma(
            EXTENDED_HF_NOISE_MV / stage1a.LEVEL_UNIT_MV, config.samples_per_ui, config.afe_bandwidth
        ),
        jitter_rms_ui=EXTENDED_JITTER_UI,
    )


def diagnostic_scenarios(config: CtleBenchmarkV2Config) -> tuple[Stage1bScenario, ...]:
    """The 72 declared scenarios: 24 base, 24 extended and 24 stress (12 variants x 2 centers).

    The config is needed because noise levels are converted with this
    config's AFE, as in Stage 1a.
    """
    # The Stage 1a grid, exactly as the Stage 1a diagnostic declares it.
    base = stage1a.diagnostic_scenarios(config)
    items = []
    # Family "base": the Stage 1a scenarios, unchanged and with their Stage 1a IDs.
    for item in base:
        items.append(
            Stage1bScenario(
                scenario_id=item.scenario_id,
                family="base",
                variant="",
                base_id=item.scenario_id,
                noise=item.noise,
                crosstalk=item.crosstalk,
                hf_noise_mv=0.0,
                scenario=item.scenario,
            )
        )
    # Family "extended": the same scenarios with the terms every link has.
    for item in base:
        items.append(
            Stage1bScenario(
                scenario_id=f"ext-{item.scenario_id}",
                family="extended",
                variant="",
                base_id=item.scenario_id,
                noise=item.noise,
                crosstalk=item.crosstalk,
                hf_noise_mv=EXTENDED_HF_NOISE_MV,
                scenario=extended_scenario(item.scenario, config),
            )
        )
    # Family "stress": every variant on top of each center.
    by_id = {item.scenario_id: item for item in base}
    for center_id in STRESS_CENTER_IDS:
        center = by_id[center_id]
        for variant in STRESS_VARIANTS:
            items.append(
                Stage1bScenario(
                    scenario_id=f"stress-{variant.name}-{center_id}",
                    family="stress",
                    variant=variant.name,
                    base_id=center_id,
                    noise=center.noise,
                    crosstalk=center.crosstalk,
                    hf_noise_mv=variant.hf_noise_mv,
                    scenario=stress_scenario(center.scenario, variant, config),
                )
            )
    return tuple(items)


# ------------------------------------------------------------------- catalog
def stage1b_catalog(shelf_zero: float) -> tuple[CtleV2Candidate, ...]:
    """The 1715-candidate catalog: shelf codes 0..4, stage codes -2..4."""
    return ctle_v2_catalog(shelf_zero, extra_codes=EXTENDED_STAGE_CODES)


def catalog_subsets(catalog: Sequence[CtleV2Candidate]) -> dict[str, tuple[CtleV2Candidate, ...]]:
    """The three nested catalogs, each in the order of the full catalog."""
    return {
        # v1: the shelf off and every stage code 0..4.
        "125": tuple(c for c in catalog if c.indices[0] == 0 and min(c.indices[1:]) >= 0),
        # Stage 1a: every stage code 0..4.
        "625": tuple(c for c in catalog if min(c.indices[1:]) >= 0),
        # Stage 1b: everything.
        "1715": tuple(catalog),
    }


def center_ids() -> dict[str, str]:
    """The center candidate of each catalog: the middle code of every control.

    The 125 catalog's center is the v1 reference itself, as in Stage 1a.
    """
    return {
        "125": v1_reference_candidate().candidate_id,
        "625": center_candidate().candidate_id,
        "1715": center_candidate(extra_codes=EXTENDED_STAGE_CODES).candidate_id,
    }


def measure_scenario(
    profile_name: str,
    scenario: CtleScenarioV2,
    config: CtleBenchmarkV2Config,
) -> tuple[CandidateEvaluationV2, ...]:
    """Measure every candidate of the 1715 catalog for one profile in one scenario.

    Runs inside a worker process, so it builds its own evaluator. The results
    are in catalog order.
    """
    # An evaluator for this receiver profile.
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES[profile_name], config)
    # Channel, crosstalk sources and random streams, shared by all candidates.
    prepared = evaluator.prepare(scenario)
    # One evaluation per candidate, in catalog order.
    return tuple(evaluator.evaluate(prepared, candidate) for candidate in stage1b_catalog(config.shelf_zero))


def compact(evaluations: Sequence[CandidateEvaluationV2]) -> MeasuredScenario:
    """Keep one task's evaluations without their LTP histograms (half the memory)."""
    # The two LTP values candidate_scores.csv needs.
    ltp_valid = tuple(None if result.ltp is None else result.ltp.valid for result in evaluations)
    ltp_db = np.array(
        [
            np.nan if result.ltp is None or result.ltp.minimum_eye_db is None else result.ltp.minimum_eye_db
            for result in evaluations
        ],
        dtype=float,
    )
    # Everything else stays, with the histogram removed.
    results = tuple(replace(result, ltp=None) for result in evaluations)
    return MeasuredScenario(results, ltp_valid, ltp_db)


# ------------------------------------------------------------------- metrics
def build_scenario_rows(
    measured: dict[tuple[str, str], MeasuredScenario],
    profiles: Sequence[str],
    scenarios: Sequence[Stage1bScenario],
    catalog: Sequence[CtleV2Candidate],
) -> list[dict[str, object]]:
    """One row per profile, scenario and catalog, with the shelf and range benefits.

    measured[(profile, scenario_id)] holds the evaluations of the full
    catalog. The best constant candidate is chosen per family and catalog,
    over that family's scenarios (in-sample, so optimistic, as in Stage 1a).
    """
    # The three nested catalogs, their centers and the v1 reference.
    subsets = catalog_subsets(catalog)
    centers = center_ids()
    reference_id = v1_reference_candidate().candidate_id
    # Every candidate by ID, to read the codes of each oracle.
    by_id = {candidate.candidate_id: candidate for candidate in catalog}
    rows: list[dict[str, object]] = []
    for profile in profiles:
        # This profile's results, by scenario and then by candidate ID.
        by_scenario = {
            item.scenario_id: {result.candidate_id: result for result in measured[(profile, item.scenario_id)].results}
            for item in scenarios
        }
        for family in FAMILIES:
            members = [item for item in scenarios if item.family == family]
            if not members:
                continue
            # (scenario ID, catalog) -> row, filled catalog by catalog.
            family_rows: dict[tuple[str, str], dict[str, object]] = {}
            for name in CATALOG_NAMES:
                subset = subsets[name]
                ids = [candidate.candidate_id for candidate in subset]
                # Score table of this catalog over the family: one row per scenario.
                table = np.array([stage1a.candidate_scores(by_scenario[item.scenario_id], ids) for item in members])
                # The single best fixed setting over the family's scenarios.
                constant = stage1a.best_constant_index(table, ids)
                constant_id = None if constant is None else ids[constant]
                for item in members:
                    # Stage 1a's per-scenario metrics (oracle, headroom, regrets, coarse-to-fine).
                    metrics = stage1a.catalog_metrics(
                        by_scenario[item.scenario_id], subset, reference_id, centers[name], constant_id
                    )
                    # The oracle's stage codes (NaN if no candidate is valid).
                    oracle = by_id.get(metrics["oracle_id"])
                    codes = oracle.indices if oracle is not None else (np.nan,) * 4
                    family_rows[(item.scenario_id, name)] = {
                        "profile": profile,
                        "scenario_id": item.scenario_id,
                        "family": family,
                        "variant": item.variant,
                        "base_id": item.base_id,
                        "loss_db": item.scenario.loss_db,
                        "skin_fraction": item.scenario.skin_fraction,
                        "noise": item.noise.name,
                        "crosstalk": item.crosstalk.name,
                        "catalog": name,
                        **metrics,
                        "oracle_low_code": codes[1],
                        "oracle_mid_code": codes[2],
                        "oracle_high_code": codes[3],
                        # Filled in below for the 625 and 1715 rows.
                        "shelf_benefit_db": np.nan,
                        "range_benefit_db": np.nan,
                    }
            for item in members:
                # This scenario's rows for the 125, 625 and 1715 catalogs.
                small, middle, full = (family_rows[(item.scenario_id, name)] for name in CATALOG_NAMES)
                # Shelf benefit: best of 625 minus best of 125 (the shelf's gain, as in Stage 1a).
                middle["shelf_benefit_db"] = middle["oracle_snr_db"] - small["oracle_snr_db"]
                # Range benefit: best of 1715 minus best of 625 (the extended stages' gain).
                # The catalogs are nested, so neither benefit is ever negative.
                full["range_benefit_db"] = full["oracle_snr_db"] - middle["oracle_snr_db"]
                rows.extend([small, middle, full])
    return rows


def oracle_code_counts(rows: Sequence[dict[str, object]]) -> dict[str, dict[str, int]]:
    """How often the best candidate uses each code, per control (from 1715-catalog rows)."""
    counts: dict[str, dict[str, int]] = {}
    # Each control: its name, its row column and every code it can take.
    for control, key, codes in (
        ("shelf", "oracle_shelf_code", range(5)),
        ("low", "oracle_low_code", range(-EXTENDED_STAGE_CODES, 5)),
        ("mid", "oracle_mid_code", range(-EXTENDED_STAGE_CODES, 5)),
        ("high", "oracle_high_code", range(-EXTENDED_STAGE_CODES, 5)),
    ):
        # Only rows with a valid oracle have a finite code.
        values = [int(row[key]) for row in rows if np.isfinite(float(row[key]))]
        counts[control] = {str(code): values.count(code) for code in codes}
    return counts


def paired_deltas(rows: Sequence[dict[str, object]], profile: str, family: str) -> dict[str, object]:
    """Each scenario of a family minus the base scenario it was built from (1715 catalog).

    Best-candidate SNR, reference SNR and headroom; the scenarios share
    random streams, so these differences are paired.
    """
    # This profile's 1715-catalog rows, by scenario ID.
    index = {
        row["scenario_id"]: row for row in rows if row["profile"] == profile and row["catalog"] == GATE_CATALOG
    }
    # The family's scenarios, and one list of differences per quantity.
    selected = [row for row in index.values() if row["family"] == family]
    deltas: dict[str, list[float]] = {"best_snr_db": [], "reference_snr_db": [], "headroom_db": []}
    for row in selected:
        base = index.get(row["base_id"])
        # The base scenario may be missing in a partial run (for example --quick).
        if base is None:
            continue
        # This scenario minus its base, for each quantity.
        deltas["best_snr_db"].append(float(row["oracle_snr_db"]) - float(base["oracle_snr_db"]))
        deltas["reference_snr_db"].append(float(row["reference_snr_db"]) - float(base["reference_snr_db"]))
        deltas["headroom_db"].append(float(row["headroom_vs_reference_db"]) - float(base["headroom_vs_reference_db"]))
    return {key: stage1a.describe(values) for key, values in deltas.items()}


def _delta(row: dict[str, object], center: dict[str, object] | None, name: str) -> float:
    """row[name] minus center[name], or NaN when the center is not in the run."""
    if center is None:
        return np.nan
    return float(row[name]) - float(center[name])


def stress_effects(rows: Sequence[dict[str, object]], profile: str) -> dict[str, dict[str, object]]:
    """Per stress variant and center loss: the variant's scores and their change from the center.

    Uses the 1715-catalog rows. Keys: variant name, then the center's loss
    as text (e.g. "12"). A variant whose center is missing (partial run) has
    no deltas.
    """
    # This profile's 1715-catalog rows, by scenario ID.
    index = {
        row["scenario_id"]: row for row in rows if row["profile"] == profile and row["catalog"] == GATE_CATALOG
    }
    effects: dict[str, dict[str, object]] = {}
    for row in index.values():
        # Only stress variants have an effect to report.
        if row["family"] != "stress":
            continue
        # The base scenario the variant was built from (None if it was not run).
        center = index.get(row["base_id"])
        # The center's loss as text, e.g. "12", as a key.
        loss = f"{float(row['loss_db']):g}"
        effects.setdefault(row["variant"], {})[loss] = {
            "scenario_id": row["scenario_id"],
            "center_id": row["base_id"],
            "best_id": row["oracle_id"],
            "best_snr_db": row["oracle_snr_db"],
            "delta_best_db": _delta(row, center, "oracle_snr_db"),
            "reference_snr_db": row["reference_snr_db"],
            "delta_reference_db": _delta(row, center, "reference_snr_db"),
            "headroom_db": row["headroom_vs_reference_db"],
            "delta_headroom_db": _delta(row, center, "headroom_vs_reference_db"),
            "range_benefit_db": row["range_benefit_db"],
            # True when the term changes which candidate is best (None without the center).
            "best_changed": None if center is None else row["oracle_id"] != center["oracle_id"],
        }
    return effects


def summarize(
    rows: Sequence[dict[str, object]],
    profiles: Sequence[str],
    gate_threshold_db: float = stage1a.GATE_THRESHOLD_DB,
) -> dict[str, object]:
    """Aggregate the scenario rows into summary.json: per profile, family and catalog, and the gate."""
    profile_summaries: dict[str, object] = {}
    per_profile_gate: dict[str, object] = {}
    for profile in profiles:
        families: dict[str, object] = {}
        for family in FAMILIES:
            # This profile's rows of one family; a family that was not run is left out.
            family_rows = [row for row in rows if row["profile"] == profile and row["family"] == family]
            if not family_rows:
                continue
            # Statistics over the family's scenarios, per catalog.
            catalogs: dict[str, object] = {}
            for name in CATALOG_NAMES:
                selected = [row for row in family_rows if row["catalog"] == name]
                catalogs[name] = {
                    "scenarios": len(selected),
                    "headroom_vs_reference_db": stage1a.describe(_column(selected, "headroom_vs_reference_db")),
                    "headroom_vs_center_db": stage1a.describe(_column(selected, "headroom_vs_center_db")),
                    # The best constant is the same in every row of this family and catalog.
                    "best_constant_id": selected[0]["best_constant_id"],
                    "best_constant_regret_db": stage1a.describe(_column(selected, "best_constant_regret_db")),
                    "near_ties": stage1a.describe(_column(selected, "near_ties")),
                    "coarse_to_fine_regret_db": stage1a.describe(_column(selected, "coarse_to_fine_regret_db")),
                    "coarse_to_fine_evaluations": stage1a.describe(_column(selected, "coarse_to_fine_evaluations")),
                    "invalid_candidates": int(sum(row["invalid_candidates"] for row in selected)),
                    "unlocked_candidates": int(sum(row["unlocked_candidates"] for row in selected)),
                    # The mean of each field per loss level.
                    "mean_by_loss_db": _mean_by_loss(
                        selected,
                        ("headroom_vs_reference_db", "best_constant_regret_db", "coarse_to_fine_regret_db"),
                    ),
                }
            # The shelf benefit lives in the 625 rows, the range benefit and codes in the 1715 rows.
            middle = [row for row in family_rows if row["catalog"] == "625"]
            full = [row for row in family_rows if row["catalog"] == "1715"]
            families[family] = {
                "catalogs": catalogs,
                "shelf_benefit_db": stage1a.describe(_column(middle, "shelf_benefit_db")),
                "range_benefit_db": stage1a.describe(_column(full, "range_benefit_db")),
                "mean_range_benefit_by_loss_db": _mean_by_loss(full, ("range_benefit_db",)),
                "oracle_codes_1715": oracle_code_counts(full),
            }
            if family != "base":
                # Paired change from the base scenarios (1715 catalog).
                families[family]["minus_base"] = paired_deltas(rows, profile, family)
        profile_summaries[profile] = {"families": families, "stress_effects": stress_effects(rows, profile)}
        # Gate values of this profile: mean headroom over the v1 reference in the
        # gate family, per catalog (None if the gate family was not run).
        gate_values = {}
        for name in CATALOG_NAMES:
            mean = None
            if GATE_FAMILY in families:
                mean = families[GATE_FAMILY]["catalogs"][name]["headroom_vs_reference_db"]["mean"]
            gate_values[f"mean_headroom_{name}_db"] = mean
        gate_mean = gate_values[f"mean_headroom_{GATE_CATALOG}_db"]
        gate_values["pass"] = bool(gate_mean is not None and gate_mean >= gate_threshold_db)
        per_profile_gate[profile] = gate_values
    return {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "benchmark_id": BENCHMARK_ID_V2B,
        "gate": {
            "rule": (
                "Stage 1b passes if at least one profile has a mean oracle headroom over "
                f"{v1_reference_candidate().candidate_id} of at least {gate_threshold_db} dB "
                f"with the {GATE_CATALOG}-candidate catalog in the {GATE_FAMILY} family"
            ),
            "family": GATE_FAMILY,
            "catalog": GATE_CATALOG,
            "threshold_db": gate_threshold_db,
            "per_profile": per_profile_gate,
            "stage_1b_pass": any(value["pass"] for value in per_profile_gate.values()),
        },
        "profiles": profile_summaries,
    }


# --------------------------------------------------------- consistency check
def check_against_stage1a(
    run: DiagnosticRun,
    stage1a_run: DiagnosticRun,
    tolerance_db: float = CHECK_TOLERANCE_DB,
) -> dict:
    """Compare the base family's 625 candidates with a Stage 1a run.

    With the same evaluator settings, receiver profiles and Stage 1a scenario
    definitions, every shared score must be equal: the Stage 1b terms are off
    in the base family, and the evaluator is deterministic. The benchmark IDs
    differ by design (v2 and v2b), so they are not compared. The check is
    skipped when anything else differs (for example a quick run against a
    full Stage 1a run).
    """
    result = {"path": str(stage1a_run.path), "tolerance_db": float(tolerance_db)}
    # Profiles that both runs measured.
    profiles = [name for name in run.profiles if name in stage1a_run.profiles]
    # Base-family scenarios of this run that the Stage 1a run also has.
    base_ids = {item["scenario_id"] for item in run.manifest["scenarios"] if item.get("family") == "base"}
    scenario_ids = [sid for sid in run.scenario_ids if sid in base_ids and sid in stage1a_run.scenario_ids]
    # Candidates of both runs, as (column here, column there): the 625 catalog.
    their_column = {candidate_id: k for k, candidate_id in enumerate(stage1a_run.candidate_ids)}
    shared = [(j, their_column[c]) for j, c in enumerate(run.candidate_ids) if c in their_column]
    if not (profiles and scenario_ids and shared):
        return {**result, "status": "skipped", "reason": "the runs share no profile, base scenario or candidate"}

    # Settings that must agree, or the scores differ by design.
    differences = []
    if run.manifest["evaluator_config"] != stage1a_run.manifest["evaluator_config"]:
        differences.append("evaluator settings")
    if any(run.manifest["profiles"][name] != stage1a_run.manifest["profiles"][name] for name in profiles):
        differences.append("receiver profiles")
    # Every Stage 1a field of a scenario must have the same value here (the
    # Stage 1b manifest adds fields of its own, which Stage 1a does not have).
    here = {item["scenario_id"]: item for item in run.manifest["scenarios"]}
    there = {item["scenario_id"]: item for item in stage1a_run.manifest["scenarios"]}
    for sid in scenario_ids:
        if any(here[sid].get(key) != value for key, value in there[sid].items()):
            differences.append("scenario definitions")
            break
    if differences:
        return {**result, "status": "skipped", "reason": "the runs differ in: " + ", ".join(differences)}

    # Rows and columns of the shared cells in both runs.
    rows_here = [run.scenario_ids.index(sid) for sid in scenario_ids]
    rows_there = [stage1a_run.scenario_ids.index(sid) for sid in scenario_ids]
    columns_here = [j for j, _ in shared]
    columns_there = [k for _, k in shared]
    # Largest difference, and how many scores differ or change validity.
    largest = 0.0
    differing = 0
    validity_mismatches = 0
    for name in profiles:
        # The shared scores of this profile, as two equal-shaped matrices.
        mine = run.profiles[name].scores[np.ix_(rows_here, columns_here)]
        theirs = stage1a_run.profiles[name].scores[np.ix_(rows_there, columns_there)]
        # A candidate that is valid in one run and invalid in the other is a mismatch too.
        validity_mismatches += int(np.count_nonzero(np.isfinite(mine) != np.isfinite(theirs)))
        # Size of every difference between two valid scores.
        delta = np.abs(finite_difference(mine, theirs))
        delta = delta[np.isfinite(delta)]
        if delta.size:
            largest = max(largest, float(delta.max()))
            # Differences above the tolerance are real, not floating-point noise.
            differing += int(np.count_nonzero(delta > tolerance_db))
    # Pass: every shared score equal, and the same candidates valid in both runs.
    passed = differing == 0 and validity_mismatches == 0
    return {
        **result,
        "status": "pass" if passed else "fail",
        "profiles": profiles,
        "scenarios": len(scenario_ids),
        "candidates": len(shared),
        "max_abs_delta_db": largest,
        "differing_scores": differing,
        "validity_mismatches": validity_mismatches,
    }


# -------------------------------------------------------------------- output
def candidate_rows(
    measured: dict[tuple[str, str], MeasuredScenario],
    profiles: Sequence[str],
    scenarios: Sequence[Stage1bScenario],
    catalog: Sequence[CtleV2Candidate],
):
    """One row per profile, scenario and candidate, for candidate_scores.csv.

    A generator, so the half million rows of a full run are never all in
    memory at once.
    """
    for profile in profiles:
        for item in scenarios:
            # The compact results of this profile and scenario, in catalog order.
            task = measured[(profile, item.scenario_id)]
            for k, (candidate, result) in enumerate(zip(catalog, task.results)):
                # The candidate's four codes.
                shelf, low, mid, high = candidate.indices
                # LTP validity: None (not measured) becomes an empty cell.
                ltp_valid = task.ltp_valid[k]
                yield {
                    "profile": profile,
                    "scenario_id": item.scenario_id,
                    "family": item.family,
                    "candidate_id": result.candidate_id,
                    "shelf_code": shelf,
                    "low_code": low,
                    "mid_code": mid,
                    "high_code": high,
                    # The v1 catalog: shelf off and every stage code 0..4.
                    "in_v1_catalog": shelf == 0 and min(low, mid, high) >= 0,
                    # The Stage 1a catalog: every stage code 0..4.
                    "in_625_catalog": min(low, mid, high) >= 0,
                    "valid": result.valid,
                    "invalid_reason": result.invalid_reason or "",
                    "minimum_eye_snr_db": result.minimum_eye_snr_db,
                    "eye_snr_0_db": result.per_eye_snr_db[0],
                    "eye_snr_1_db": result.per_eye_snr_db[1],
                    "eye_snr_2_db": result.per_eye_snr_db[2],
                    "training_mse": result.training_mse,
                    "sampling_offset_ui": result.sampling_offset_ui,
                    "timing_locked": result.timing_locked,
                    "decision_errors": result.decision_errors,
                    "measured_symbols": result.measured_symbols,
                    "ltp_valid": "" if ltp_valid is None else ltp_valid,
                    "ltp_minimum_eye_db": task.ltp_minimum_eye_db[k],
                }


def scenario_metadata(item: Stage1bScenario) -> dict[str, object]:
    """Everything that defines one scenario, for manifest.json.

    The Stage 1a fields come first, from Stage 1a's own function, so a base
    scenario's Stage 1a fields equal those of a Stage 1a run.
    """
    scenario = item.scenario
    transmitter = scenario.transmitter
    # The Stage 1a fields (loss, noise, crosstalk, seed, ...), written by Stage 1a's own function.
    stage1a_item = stage1a.DiagnosticScenario(item.scenario_id, item.noise, item.crosstalk, scenario)
    metadata = stage1a.scenario_metadata(stage1a_item)
    # Then the Stage 1b fields.
    metadata.update(
        {
            "family": item.family,
            "variant": item.variant,
            "base_id": item.base_id,
            # Stage 1b terms, with the values that mean "off" when absent.
            "reflections": [asdict(echo) for echo in scenario.reflections],
            "tx_ffe_pre": 0.0 if transmitter is None else transmitter.ffe_pre,
            "tx_ffe_post": 0.0 if transmitter is None else transmitter.ffe_post,
            "tx_rlm": 1.0 if transmitter is None else transmitter.rlm,
            "tx_snr_db": None if transmitter is None else transmitter.snr_db,
            "hf_noise_mv": item.hf_noise_mv,
            "sigma_hf": scenario.sigma_hf,
            "jitter_rms_ui": scenario.jitter_rms_ui,
            "crosstalk_frequency_offset_ppm": None if scenario.crosstalk is None else scenario.crosstalk.frequency_offset_ppm,
            "corner": None if scenario.corner is None else asdict(scenario.corner),
        }
    )
    return metadata


def stage_ladders() -> dict[str, list[dict]]:
    """Code, zero and poles of every setting of each stage, strongest code first (for manifest.json)."""
    settings = v1_stage_settings()
    return {
        # asdict gives {"index": code, "fz": ..., "fp1": ..., "fp2": ...} per setting.
        name: [asdict(setting) for setting in extended_stage_settings(settings[name], EXTENDED_STAGE_CODES)]
        for name in STAGE_NAMES
    }


def build_manifest(
    profiles: Sequence[str],
    scenarios: Sequence[Stage1bScenario],
    config: CtleBenchmarkV2Config,
    catalog: Sequence[CtleV2Candidate],
    quick: bool,
) -> dict[str, object]:
    """Settings, versions and scenario definitions needed to reproduce the run."""
    # The nested catalogs, for their sizes.
    subsets = catalog_subsets(catalog)
    return {
        # Versions of the definitions and of the software.
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "benchmark_id": BENCHMARK_ID_V2B,
        "simulator_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "quick": quick,
        "profiles": {name: asdict(RECEIVER_PROFILES[name]) for name in profiles},
        "evaluator_config": asdict(config),
        "catalog": {
            "candidates": len(catalog),
            "v1_candidates": len(subsets["125"]),
            "v2_candidates": len(subsets["625"]),
            "extra_stage_codes": EXTENDED_STAGE_CODES,
            "reference_id": v1_reference_candidate().candidate_id,
            "center_ids": center_ids(),
            "stage_ladders": stage_ladders(),
            "candidate_ids": [candidate.candidate_id for candidate in catalog],
        },
        "units": {
            "launch_peak_to_peak_mv": stage1a.LAUNCH_PEAK_TO_PEAK_MV,
            "level_unit_mv": stage1a.LEVEL_UNIT_MV,
            "fext_to_next_rms_ratio": stage1a.FEXT_TO_NEXT_RATIO,
        },
        "noise_settings": [asdict(setting) for setting in stage1a.NOISE_SETTINGS],
        "crosstalk_settings": [asdict(setting) for setting in stage1a.CROSSTALK_SETTINGS],
        "families": {
            "base": "the Stage 1a scenarios, every Stage 1b term off",
            "extended": {
                "tx_snr_db": EXTENDED_TX_SNR_DB,
                "tx_rlm": EXTENDED_RLM,
                "hf_noise_mv": EXTENDED_HF_NOISE_MV,
                "jitter_rms_ui": EXTENDED_JITTER_UI,
                "crosstalk_frequency_offset_ppm": EXTENDED_DRIFT_PPM,
            },
            "stress": {
                "centers": list(STRESS_CENTER_IDS),
                "variants": [asdict(variant) for variant in STRESS_VARIANTS],
            },
        },
        "scenarios": [scenario_metadata(item) for item in scenarios],
        "metrics": {
            "near_tie_db": stage1a.NEAR_TIE_DB,
            "gate_threshold_db": stage1a.GATE_THRESHOLD_DB,
            "gate_family": GATE_FAMILY,
            "gate_catalog": GATE_CATALOG,
            "best_constant": "chosen per family and catalog on the scenarios it is scored on (optimistic)",
            "coarse_to_fine": "replayed on the stored measurements (common random numbers)",
        },
    }


def _signed(value, digits: int = 2) -> str:
    """A difference for the report, with its sign (+0.31, -1.20), or "n/a"."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    return f"{value:+.{digits}f}"


def render_report(summary: dict[str, object], manifest: dict[str, object], check: dict | None) -> str:
    """Human-readable report.md with the gate and the main tables."""
    gate = summary["gate"]
    config = manifest["evaluator_config"]
    reference_id = manifest["catalog"]["reference_id"]
    lines = [
        "# Stage 1b diagnostic: does the CTLE choice still matter on the extended profile?",
        "",
        f"Benchmark `{manifest['benchmark_id']}`, diagnostic `{manifest['diagnostic_version']}`, "
        f"trainer `{config['trainer']}`, {config['adaptation_symbols']:,} training and "
        f"{config['measurement_symbols']:,} measurement symbols per candidate, "
        f"{len(manifest['scenarios'])} scenarios, {manifest['catalog']['candidates']} candidates.",
        "",
    ]
    # Quick runs only check the command; say so at the top.
    if manifest["quick"]:
        lines += [
            "**Quick run:** few scenarios and short streams, to check that the command works. "
            "Do not use these numbers for analysis.",
            "",
        ]
    # Gate table.
    lines += [
        "## Gate",
        "",
        gate["rule"] + ".",
        "",
        f"| Profile | Mean headroom, {gate['family']} family: 125 / 625 / 1715 candidates (dB) | Gate |",
        "|---|---|---|",
    ]
    for profile, value in gate["per_profile"].items():
        values = " / ".join(_fmt(value[f"mean_headroom_{name}_db"]) for name in CATALOG_NAMES)
        lines.append(f"| {profile} | {values} | {'pass' if value['pass'] else 'fail'} |")
    lines += ["", f"**Stage 1b gate: {'pass' if gate['stage_1b_pass'] else 'fail'}.**", ""]
    # Consistency with Stage 1a, if it was checked.
    if check is not None:
        if check["status"] == "skipped":
            text = f"skipped ({check['reason']})"
        else:
            text = (
                f"{check['status']}: {check['candidates']} candidates x {check['scenarios']} base scenarios x "
                f"{len(check['profiles'])} profiles, largest difference {check['max_abs_delta_db']:.2g} dB, "
                f"{check['differing_scores']} differing scores, {check['validity_mismatches']} validity mismatches"
            )
        lines += [f"Base family against the Stage 1a run `{check['path']}`: {text}.", ""]

    # Per profile, family and catalog.
    lines += [
        "## Problem relevance per family",
        "",
        f"Headroom is the best candidate minus `{reference_id}`. Regret is the best candidate minus the "
        "chosen one. Values are over the family's scenarios.",
        "",
        "| Profile | Family | Catalog | Headroom mean / p95 / max (dB) | Best constant | Best-constant regret "
        "mean / p95 (dB) | Near ties, mean | Coarse-to-fine regret mean / max (dB) | Coarse-to-fine "
        "evaluations, mean | Invalid / unlocked |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        for family, data in entry["families"].items():
            for name in CATALOG_NAMES:
                stats = data["catalogs"][name]
                headroom = stats["headroom_vs_reference_db"]
                constant = stats["best_constant_regret_db"]
                search = stats["coarse_to_fine_regret_db"]
                lines.append(
                    f"| {profile} | {family} | {name} | {_fmt(headroom['mean'])} / {_fmt(headroom['p95'])} / "
                    f"{_fmt(headroom['max'])} | `{stats['best_constant_id'] or 'n/a'}` | "
                    f"{_fmt(constant['mean'])} / {_fmt(constant['p95'])} | {_fmt(stats['near_ties']['mean'], 1)} | "
                    f"{_fmt(search['mean'])} / {_fmt(search['max'])} | "
                    f"{_fmt(stats['coarse_to_fine_evaluations']['mean'], 1)} | "
                    f"{stats['invalid_candidates']} / {stats['unlocked_candidates']} |"
                )
    lines.append("")

    # Catalog range and shelf.
    lines += [
        "## Catalog range and shelf",
        "",
        "Range benefit is the best of 1715 candidates minus the best of 625 (the extended stages' gain); "
        "shelf benefit is the best of 625 minus the best of 125. \"Best at code -2\" counts how often the best "
        "of 1715 candidates uses code -2, the new edge, in each stage.",
        "",
        "| Profile | Family | Range benefit mean / p95 / max (dB) | Shelf benefit mean / p95 (dB) | "
        "Best at code -2: low / mid / high | Scenarios |",
        "|---|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        for family, data in entry["families"].items():
            span = data["range_benefit_db"]
            shelf = data["shelf_benefit_db"]
            codes = data["oracle_codes_1715"]
            edge = " / ".join(str(codes[stage][str(-EXTENDED_STAGE_CODES)]) for stage in STAGE_NAMES)
            lines.append(
                f"| {profile} | {family} | {_fmt(span['mean'])} / {_fmt(span['p95'])} / {_fmt(span['max'])} | "
                f"{_fmt(shelf['mean'])} / {_fmt(shelf['p95'])} | {edge} | {span['count']} |"
            )
    lines.append("")

    # Extended and stress families against their base scenarios.
    lines += [
        "## Extended profile against the base scenarios",
        "",
        "Each extended scenario minus the base scenario it was built from (1715 candidates; paired, same "
        "random streams).",
        "",
        "| Profile | Best SNR change mean / min (dB) | Reference SNR change mean (dB) | Headroom change mean (dB) |",
        "|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        deltas = entry["families"].get("extended", {}).get("minus_base")
        if not deltas:
            continue
        lines.append(
            f"| {profile} | {_signed(deltas['best_snr_db']['mean'])} / {_signed(deltas['best_snr_db']['min'])} | "
            f"{_signed(deltas['reference_snr_db']['mean'])} | {_signed(deltas['headroom_db']['mean'])} |"
        )
    lines.append("")

    # Stress variants, one table per profile.
    lines += [
        "## Stress variants",
        "",
        "Each variant adds one term to a base scenario (the center). Changes are variant minus center "
        "(1715 candidates; paired). \"Best moves\" says whether the term changes which candidate is best.",
        "",
    ]
    descriptions = {variant["name"]: variant["description"] for variant in manifest["families"]["stress"]["variants"]}
    for profile, entry in summary["profiles"].items():
        effects = entry["stress_effects"]
        if not effects:
            continue
        # The center losses present in this run, in increasing order.
        losses = sorted({loss for values in effects.values() for loss in values}, key=float)
        header = " | ".join(
            f"{loss} dB: best / change / reference change / headroom (dB) | {loss} dB: best moves" for loss in losses
        )
        lines += [f"### {profile}", "", f"| Variant | {header} |", "|---|" + "---|---|" * len(losses)]
        for variant, by_loss in effects.items():
            cells = []
            for loss in losses:
                value = by_loss.get(loss)
                if value is None:
                    cells += ["n/a", "n/a"]
                    continue
                cells.append(
                    f"{_fmt(value['best_snr_db'])} / {_signed(value['delta_best_db'])} / "
                    f"{_signed(value['delta_reference_db'])} / {_fmt(value['headroom_db'])}"
                )
                moved = value["best_changed"]
                cells.append("n/a" if moved is None else ("yes" if moved else "no"))
            lines.append(f"| {variant}: {descriptions.get(variant, '')} | " + " | ".join(cells) + " |")
        lines.append("")

    # Breakdown by channel loss for the base and extended families.
    lines += [
        "## By channel loss (means over scenarios)",
        "",
        "| Profile | Family | Loss (dB) | Headroom, 625 (dB) | Headroom, 1715 (dB) | Range benefit (dB) | "
        "Best-constant regret, 1715 (dB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        for family in ("base", "extended"):
            data = entry["families"].get(family)
            if data is None:
                continue
            by_loss_625 = data["catalogs"]["625"]["mean_by_loss_db"]
            by_loss_1715 = data["catalogs"]["1715"]["mean_by_loss_db"]
            range_by_loss = data["mean_range_benefit_by_loss_db"]
            for loss in by_loss_1715:
                lines.append(
                    f"| {profile} | {family} | {loss} | {_fmt(by_loss_625[loss]['headroom_vs_reference_db'])} | "
                    f"{_fmt(by_loss_1715[loss]['headroom_vs_reference_db'])} | "
                    f"{_fmt(range_by_loss[loss]['range_benefit_db'])} | "
                    f"{_fmt(by_loss_1715[loss]['best_constant_regret_db'])} |"
                )
    extended = manifest["families"]["extended"]
    lines += [
        "",
        "## Notes",
        "",
        f"- Extended family terms: TX noise at SNR_TX {extended['tx_snr_db']:g} dB, RLM {extended['tx_rlm']:g}, "
        f"sigma_HF {extended['hf_noise_mv']:g} mV, random jitter {extended['jitter_rms_ui']:g} UI rms and, with "
        f"crosstalk, aggressors {extended['crosstalk_frequency_offset_ppm']:g} ppm off the victim's clock.",
        "- All candidates of a scenario share its random streams (common random numbers), and a derived "
        "scenario shares the streams of the base scenario it was built from.",
        "- The best constant is chosen per family on the scenarios it is scored on, so its regret is optimistic.",
        "- Near ties count the candidates within "
        f"{manifest['metrics']['near_tie_db']} dB of the best one, the best one included.",
        "- Coarse-to-fine is replayed on the stored measurements; the 1715 catalog's coarse grid uses stage "
        "codes {-2, 1, 4}.",
        "- Per-scenario values are in `scenario_summary.csv`; every candidate is in `candidate_scores.csv`.",
        "",
    ]
    return "\n".join(lines)


def write_csv(path: Path, fields: Sequence[str], rows) -> None:
    """Write rows (dicts) to a new CSV file; mode "x" refuses to overwrite.

    NaN and infinities become empty cells, like the Stage 1a files.
    """
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({name: _csv_value(row[name]) for name in fields} for row in rows)


def write_json(path: Path, content: dict) -> None:
    """Write a new JSON file; allow_nan=False makes sure no NaN slips in."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def json_ready(value):
    """A copy of value with NaN and infinities replaced by None, so it can be written as JSON."""
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


# ----------------------------------------------------------------------- run
def run_diagnostic(
    output_dir: str | Path,
    profiles: Sequence[str] = tuple(RECEIVER_PROFILES),
    config: CtleBenchmarkV2Config = CtleBenchmarkV2Config(trainer="ls"),
    scenarios: Sequence[Stage1bScenario] | None = None,
    workers: int = 1,
    quick: bool = False,
    measure: Measure = measure_scenario,
    progress: Callable[[str], None] | None = print,
    check_against: str | Path | None = None,
) -> dict[str, object]:
    """Measure every profile and scenario, then write the outputs. Returns the summary."""
    output_dir = Path(output_dir)
    # Fail before any work if the results could not be written or checked.
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    if check_against is not None and not (Path(check_against) / "manifest.json").is_file():
        raise FileNotFoundError(f"no Stage 1a run (manifest.json) in {check_against}")
    # Profiles must be known and listed once.
    profiles = tuple(profiles)
    if not profiles or len(set(profiles)) != len(profiles) or any(p not in RECEIVER_PROFILES for p in profiles):
        raise ValueError(f"profiles must be distinct names from {tuple(RECEIVER_PROFILES)}")
    # Default to the declared scenarios; IDs must be unique.
    scenarios = diagnostic_scenarios(config) if scenarios is None else tuple(scenarios)
    if not scenarios or len({item.scenario_id for item in scenarios}) != len(scenarios):
        raise ValueError("scenarios must be non-empty with unique IDs")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    catalog = stage1b_catalog(config.shelf_zero)
    catalog_ids = tuple(candidate.candidate_id for candidate in catalog)
    # One task per profile and scenario; each measures the whole catalog.
    tasks = [(profile, item) for profile in profiles for item in scenarios]
    measured: dict[tuple[str, str], MeasuredScenario] = {}
    start = time.perf_counter()

    def record(done: int, profile: str, item: Stage1bScenario, evaluations) -> None:
        # The worker must return the whole catalog, in catalog order.
        evaluations = tuple(evaluations)
        if tuple(result.candidate_id for result in evaluations) != catalog_ids:
            raise RuntimeError(f"{profile} {item.scenario_id}: results do not match the catalog")
        measured[(profile, item.scenario_id)] = compact(evaluations)
        if progress is not None:
            # One progress line: the best candidate and the elapsed time.
            scores = stage1a.candidate_scores({r.candidate_id: r for r in evaluations}, catalog_ids)
            best = stage1a.best_index(scores, catalog_ids)
            best_text = "no valid candidate" if best is None else f"best {catalog_ids[best]} {scores[best]:.2f} dB"
            minutes = (time.perf_counter() - start) / 60
            progress(f"[{done}/{len(tasks)}] {profile} {item.scenario_id}: {best_text} ({minutes:.1f} min)")

    if workers == 1:
        # In-process: simplest to debug, and what the tests use.
        for done, (profile, item) in enumerate(tasks, start=1):
            record(done, profile, item, measure(profile, item.scenario, config))
    else:
        # Worker processes; results are stored by key, so completion order does not matter.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(measure, profile, item.scenario, config): (profile, item) for profile, item in tasks}
            for done, future in enumerate(as_completed(futures), start=1):
                profile, item = futures[future]
                record(done, profile, item, future.result())

    # The candidate scores and the manifest first: the consistency check reads them back.
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "candidate_scores.csv", CANDIDATE_FIELDS, candidate_rows(measured, profiles, scenarios, catalog))
    manifest = build_manifest(profiles, scenarios, config, catalog, quick)
    write_json(output_dir / "manifest.json", json_ready(manifest))
    # Optional: the base family against a Stage 1a run.
    check = None
    if check_against is not None:
        check = check_against_stage1a(load_run(output_dir), load_run(check_against))
    # The tables, the summary and the report.
    scenario_rows = build_scenario_rows(measured, profiles, scenarios, catalog)
    write_csv(output_dir / "scenario_summary.csv", SCENARIO_FIELDS, scenario_rows)
    summary = summarize(scenario_rows, profiles)
    if check is not None:
        summary["stage1a_check"] = check
    write_json(output_dir / "summary.json", json_ready(summary))
    with (output_dir / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(render_report(summary, manifest, check))
    return summary


def parse_names(text: str, allowed: Sequence[str], what: str) -> tuple[str, ...]:
    """Turn "a,b" into ("a", "b"), rejecting unknown or repeated names."""
    names = tuple(name.strip() for name in text.split(",") if name.strip())
    if not names or len(set(names)) != len(names) or any(name not in allowed for name in names):
        raise argparse.ArgumentTypeError(f"{what} must be distinct names from {', '.join(allowed)}")
    return names


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Stage 1b diagnostic of benchmark ml-equalizer-3stage-sim-v2b: "
        "does the CTLE choice still matter on the extended profile?"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"new output directory, must not exist (default {DEFAULT_OUTPUT}, or {DEFAULT_QUICK_OUTPUT} with --quick)",
    )
    parser.add_argument(
        "--profiles",
        type=lambda text: parse_names(text.upper(), tuple(RECEIVER_PROFILES), "profiles"),
        default=tuple(RECEIVER_PROFILES),
        help="comma-separated receiver profiles (default P1,P2,P3,P4)",
    )
    parser.add_argument(
        "--families",
        type=lambda text: parse_names(text.lower(), FAMILIES, "families"),
        default=FAMILIES,
        help="comma-separated scenario families (default base,extended,stress); the gate needs extended",
    )
    parser.add_argument(
        "--trainer",
        choices=TRAINERS,
        default="ls",
        help="equalizer training: ls = converged least squares (default), nlms = adaptive, about 15x slower",
    )
    parser.add_argument("--adaptation-symbols", type=int, default=None, help="training symbols per candidate")
    parser.add_argument("--measurement-symbols", type=int, default=None, help="measurement symbols per candidate")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="worker processes (default: CPU count minus one)",
    )
    parser.add_argument(
        "--check-against",
        type=Path,
        default=None,
        help="a Stage 1a diagnostic run: check that the base family reproduces its 625-candidate scores",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"{len(QUICK_SCENARIO_IDS)} scenarios and {QUICK_SYMBOLS:,} symbols, to check the command; not for analysis",
    )
    args = parser.parse_args(argv)

    # Symbol counts: the benchmark defaults, short streams in quick mode, or the given values.
    default_symbols = QUICK_SYMBOLS if args.quick else CtleBenchmarkV2Config().adaptation_symbols
    config = CtleBenchmarkV2Config(
        trainer=args.trainer,
        adaptation_symbols=default_symbols if args.adaptation_symbols is None else args.adaptation_symbols,
        measurement_symbols=default_symbols if args.measurement_symbols is None else args.measurement_symbols,
    )
    # The declared scenarios of the chosen families, or the quick subset.
    scenarios = tuple(item for item in diagnostic_scenarios(config) if item.family in args.families)
    if args.quick:
        scenarios = tuple(item for item in scenarios if item.scenario_id in QUICK_SCENARIO_IDS)
    if not scenarios:
        parser.error("the chosen families and --quick leave no scenario")
    output = args.output or (DEFAULT_QUICK_OUTPUT if args.quick else DEFAULT_OUTPUT)

    print(
        f"{len(args.profiles)} profiles x {len(scenarios)} scenarios x {len(stage1b_catalog(config.shelf_zero))} "
        f"candidates, trainer {config.trainer}, {args.workers} workers -> {output}",
        flush=True,
    )
    summary = run_diagnostic(
        output,
        profiles=args.profiles,
        config=config,
        scenarios=scenarios,
        workers=args.workers,
        quick=args.quick,
        progress=lambda line: print(line, flush=True),
        check_against=args.check_against,
    )
    # Short gate result on the console; the full tables are in report.md.
    gate = summary["gate"]
    for profile, value in gate["per_profile"].items():
        means = ", ".join(f"{_fmt(value[f'mean_headroom_{name}_db'])} dB ({name})" for name in CATALOG_NAMES)
        print(f"{profile}: mean headroom in the {gate['family']} family {means} -> {'pass' if value['pass'] else 'fail'}")
    if "stage1a_check" in summary:
        print(f"Stage 1a check: {summary['stage1a_check']['status']}")
    print(f"Stage 1b gate: {'PASS' if gate['stage_1b_pass'] else 'FAIL'}. Report: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
