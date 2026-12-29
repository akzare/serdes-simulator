"""Stage 1a diagnostic: does the CTLE choice matter in benchmark ml-equalizer-3stage-sim-v2?

This is the Stage 1 exit gate of docs/design_doc/ML_EQUALIZER_V2_PLAN.md
(section 9). For every receiver profile (P1-P4) and every declared scenario,
the v2 evaluator measures all 625 candidates. The 125-candidate v1 catalog
(shelf off) is the shelf-0 part of the same measurements, so both catalogs are
compared on identical data.

Measured per profile and per catalog (125 and 625 candidates):

* oracle headroom: the best candidate minus the v1 reference ctle-S0-L2-M2-H2,
  and minus the 625 catalog's center ctle-S2-L2-M2-H2;
* best-constant regret: how much the single candidate that is best on average
  loses in each scenario (chosen on the same scenarios, so it is optimistic);
* near ties: candidates within 0.05 dB of the best one, the best included;
* coarse-to-fine regret and its number of candidate evaluations;
* shelf benefit: the best of 625 minus the best of 125, and which shelf code
  the best candidate uses;
* clock-recovery lock failures and invalid measurements.

Gate (pre-registered in the V2 plan): Stage 1 passes if at least one profile
has a mean oracle headroom over the v1 reference of at least 0.5 dB with the
625-candidate catalog. The gate is only reported; no scenario is ever dropped.

Usage (the output directory must not exist yet):

    python -m serdes_sim.ctle_v2_diagnostic --output data/ml_equalizer/v2-stage1a-diagnostic
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import scipy

from . import __version__
from .ctle_benchmark_v2 import (
    BENCHMARK_ID_V2,
    RECEIVER_PROFILES,
    TRAINERS,
    CandidateEvaluationV2,
    CrosstalkImpairment,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    coarse_to_fine_search_v2,
    input_noise_sigma,
)
from .ctle_cascade_v2 import CtleV2Candidate, center_candidate, ctle_v2_catalog, v1_reference_candidate

# Version of this diagnostic's scenario grid and metrics. Change it whenever
# either one changes, so reports from different definitions cannot be mixed.
DIAGNOSTIC_VERSION = "v2-stage1a-diagnostic-v1"

# Millivolts are converted to PAM4 level units with the launch amplitude: the
# outer levels -3 and +3 are 800 mV apart (differential, peak to peak), so one
# level unit is 800 / 6 = 133.3 mV.
LAUNCH_PEAK_TO_PEAK_MV = 800.0
LEVEL_UNIT_MV = LAUNCH_PEAK_TO_PEAK_MV / 6.0

# Channel loss at Nyquist in dB, and the skin-effect share of that loss.
LOSS_LEVELS_DB = (12.0, 20.0, 28.0)
SKIN_FRACTIONS = (0.35, 0.65)


@dataclass(frozen=True)
class NoiseSetting:
    """A named receiver noise level, declared in millivolts rms."""

    name: str  # short label used in scenario IDs, e.g. "low"
    input_mv: float  # input-referred noise after the AFE (V2 plan: 1.4-5 mV)
    post_mv: float  # noise added after the CTLE, referred to the input at 0 dB gain


@dataclass(frozen=True)
class CrosstalkSetting:
    """A named crosstalk level: total ICN rms at the receiver input, after the AFE."""

    name: str  # short label used in scenario IDs, e.g. "icn3"
    icn_mv: float  # integrated crosstalk noise in mV rms (0 = no aggressors)


# Two noise levels inside the plan's 1.4-5 mV input-referred range.
NOISE_SETTINGS = (NoiseSetting("low", 2.0, 1.0), NoiseSetting("high", 5.0, 2.0))

# No crosstalk, or 3 mV rms of ICN (the plan's range is 0-4 mV).
CROSSTALK_SETTINGS = (CrosstalkSetting("none", 0.0), CrosstalkSetting("icn3", 3.0))

# FEXT rms is three times the NEXT rms (V2 plan, section 5.1).
FEXT_TO_NEXT_RATIO = 3.0

# Root seed of every scenario's random streams.
ROOT_SEED = 1

# Stage 1 passes if a profile's mean headroom reaches this value (V2 plan, section 9).
GATE_THRESHOLD_DB = 0.5

# Candidates closer than this to the best one count as near ties.
NEAR_TIE_DB = 0.05

# Quick mode: two contrasting scenarios and short streams, only to check that
# the command runs end to end.
QUICK_SYMBOLS = 4_000
QUICK_SCENARIO_IDS = ("loss-12-skin-035-noise-low-xt-none", "loss-20-skin-065-noise-high-xt-icn3")

# Default output folders (both under data/, which is not committed).
DEFAULT_OUTPUT = Path("data/ml_equalizer/v2-stage1a-diagnostic")
DEFAULT_QUICK_OUTPUT = Path("data/ml_equalizer/v2-stage1a-diagnostic-quick")

# The two catalogs compared: v1 (shelf off) and the full v2 catalog.
CATALOG_NAMES = ("125", "625")

# Columns of candidate_scores.csv: one row per profile, scenario and candidate.
CANDIDATE_FIELDS = (
    "profile",
    "scenario_id",
    "candidate_id",
    "shelf_code",
    "low_code",
    "mid_code",
    "high_code",
    "in_v1_catalog",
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

# Columns produced by catalog_metrics (the per-scenario metrics of one catalog).
METRIC_FIELDS = (
    "candidates",
    "invalid_candidates",
    "unlocked_candidates",
    "oracle_id",
    "oracle_shelf_code",
    "oracle_snr_db",
    "oracle_sampling_offset_ui",
    "oracle_decision_errors",
    "reference_id",
    "reference_snr_db",
    "headroom_vs_reference_db",
    "center_id",
    "center_snr_db",
    "headroom_vs_center_db",
    "best_constant_id",
    "best_constant_snr_db",
    "best_constant_regret_db",
    "near_ties",
    "coarse_to_fine_id",
    "coarse_to_fine_snr_db",
    "coarse_to_fine_regret_db",
    "coarse_to_fine_evaluations",
)

# Columns of scenario_summary.csv: one row per profile, scenario and catalog.
SCENARIO_FIELDS = (
    "profile",
    "scenario_id",
    "loss_db",
    "skin_fraction",
    "noise",
    "crosstalk",
    "catalog",
    *METRIC_FIELDS,
    "shelf_benefit_db",
)

# Metric columns that hold candidate IDs (text); all other metrics are numbers.
_ID_FIELDS = ("oracle_id", "reference_id", "center_id", "best_constant_id", "coarse_to_fine_id")


@dataclass(frozen=True)
class DiagnosticScenario:
    """One declared scenario: its ID, the settings it came from, and what is simulated."""

    scenario_id: str  # e.g. "loss-20-skin-065-noise-low-xt-icn3"
    noise: NoiseSetting  # declared noise level
    crosstalk: CrosstalkSetting  # declared crosstalk level
    scenario: CtleScenarioV2  # the evaluator's scenario, in level units


# Signature of the function that measures one profile in one scenario. Tests
# can pass a fake one to run_diagnostic.
Measure = Callable[[str, CtleScenarioV2, CtleBenchmarkV2Config], Sequence[CandidateEvaluationV2]]


def crosstalk_for_icn(icn_mv: float) -> CrosstalkImpairment | None:
    """NEXT and FEXT levels that add up to `icn_mv` of ICN, with FEXT = 3 x NEXT.

    The two aggressors are independent, so their powers add:
    icn**2 = next**2 + fext**2 = next**2 * (1 + 3**2).
    Returns None for no crosstalk.
    """
    if not (np.isfinite(icn_mv) and icn_mv >= 0):
        raise ValueError("icn_mv must be finite and non-negative")
    # Zero ICN means no aggressors at all.
    if icn_mv == 0:
        return None
    # Total crosstalk rms in level units.
    total = icn_mv / LEVEL_UNIT_MV
    # Split it so that the powers add up and FEXT is three times NEXT.
    next_rms = total / np.sqrt(1.0 + FEXT_TO_NEXT_RATIO**2)
    return CrosstalkImpairment(next_rms=float(next_rms), fext_rms=float(FEXT_TO_NEXT_RATIO * next_rms))


def diagnostic_scenarios(config: CtleBenchmarkV2Config) -> tuple[DiagnosticScenario, ...]:
    """The declared 24-scenario grid: 3 losses x 2 skin shares x 2 noise x 2 crosstalk levels.

    The config is needed because sigma_in is set so the input noise has the
    declared rms after this config's AFE.
    """
    scenarios = []
    for loss_db in LOSS_LEVELS_DB:
        for skin_fraction in SKIN_FRACTIONS:
            for noise in NOISE_SETTINGS:
                for crosstalk in CROSSTALK_SETTINGS:
                    # Readable, sortable ID, e.g. loss-20-skin-065-noise-low-xt-icn3.
                    scenario_id = (
                        f"loss-{int(loss_db):02d}-skin-{int(round(skin_fraction * 100)):03d}"
                        f"-noise-{noise.name}-xt-{crosstalk.name}"
                    )
                    # Input noise std per oversampled sample, from its rms after the AFE.
                    sigma_in = input_noise_sigma(
                        noise.input_mv / LEVEL_UNIT_MV, config.samples_per_ui, config.afe_bandwidth
                    )
                    # Post-CTLE noise is white, so its std is its rms.
                    sigma_post = noise.post_mv / LEVEL_UNIT_MV
                    scenario = CtleScenarioV2(
                        loss_db=loss_db,
                        skin_fraction=skin_fraction,
                        sigma_in=sigma_in,
                        sigma_post=sigma_post,
                        seed=ROOT_SEED,
                        crosstalk=crosstalk_for_icn(crosstalk.icn_mv),
                    )
                    scenarios.append(DiagnosticScenario(scenario_id, noise, crosstalk, scenario))
    return tuple(scenarios)


def measure_scenario(
    profile_name: str,
    scenario: CtleScenarioV2,
    config: CtleBenchmarkV2Config,
) -> tuple[CandidateEvaluationV2, ...]:
    """Measure every candidate of the 625 catalog for one profile in one scenario.

    Runs inside a worker process, so it builds its own evaluator. The results
    are in catalog order.
    """
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES[profile_name], config)
    # Channel, crosstalk sources and random streams, shared by all candidates.
    prepared = evaluator.prepare(scenario)
    return tuple(evaluator.evaluate(prepared, candidate) for candidate in ctle_v2_catalog(config.shelf_zero))


def candidate_scores(results: dict[str, CandidateEvaluationV2], ids: Sequence[str]) -> np.ndarray:
    """Selection scores in the order of `ids`: the minimum-eye SNR, or -inf if invalid."""
    return np.array(
        [results[i].minimum_eye_snr_db if results[i].valid else -np.inf for i in ids],
        dtype=float,
    )


def best_index(scores, ids: Sequence[str]) -> int | None:
    """Position of the best candidate: the highest finite score, ties to the smallest ID.

    This is the coarse-to-fine search's rule. Returns None if no score is finite.
    """
    scores = np.asarray(scores, dtype=float)
    # Only finite scores count; invalid candidates carry -inf.
    finite = np.flatnonzero(np.isfinite(scores))
    if finite.size == 0:
        return None
    # The highest score among them.
    top = scores[finite].max()
    # Every candidate with exactly that score; the smallest ID wins the tie.
    tied = [int(i) for i in finite if scores[i] == top]
    return min(tied, key=lambda i: ids[i])


def best_constant_index(score_table, ids: Sequence[str]) -> int | None:
    """The one candidate that is best on average over all scenarios.

    score_table[s, c] is candidate c's score in scenario s. The highest mean
    score is also the lowest mean regret, because each scenario's oracle is
    fixed. A candidate that is invalid in any scenario is not eligible.
    """
    table = np.asarray(score_table, dtype=float)
    if table.ndim != 2 or table.shape[1] != len(ids):
        raise ValueError("score_table must have one column per candidate ID")
    # Eligible candidates have a finite score in every scenario.
    eligible = np.isfinite(table).all(axis=0)
    # Mean score per candidate; ineligible ones get -inf so best_index skips them.
    means = np.full(table.shape[1], -np.inf)
    means[eligible] = table[:, eligible].mean(axis=0)
    return best_index(means, ids)


def catalog_metrics(
    results: dict[str, CandidateEvaluationV2],
    catalog: Sequence[CtleV2Candidate],
    reference_id: str,
    center_id: str,
    constant_id: str | None,
    near_tie_db: float = NEAR_TIE_DB,
) -> dict[str, object]:
    """Problem-relevance metrics of one scenario for one catalog.

    results holds every measured candidate by ID; catalog selects the ones
    that belong to this catalog (125 or 625 candidates). Missing values are
    NaN (numbers) or "" (candidate IDs).
    """
    ids = [candidate.candidate_id for candidate in catalog]
    scores = candidate_scores(results, ids)
    # Start with every metric missing, then fill in what can be computed.
    row: dict[str, object] = {field: ("" if field in _ID_FIELDS else np.nan) for field in METRIC_FIELDS}
    # Size of the catalog and how many of its measurements failed.
    row["candidates"] = len(ids)
    row["invalid_candidates"] = int(sum(not results[i].valid for i in ids))
    row["unlocked_candidates"] = int(sum(not results[i].timing_locked for i in ids))
    # The two fixed comparison settings are always recorded.
    row["reference_id"] = reference_id
    row["center_id"] = center_id
    row["best_constant_id"] = constant_id or ""

    # Oracle: the best measured candidate. Without one nothing else is defined.
    oracle = best_index(scores, ids)
    if oracle is None:
        return row
    oracle_id = ids[oracle]
    oracle_snr = float(scores[oracle])

    def snr_of(candidate_id: str | None) -> float:
        # Score of one candidate, or NaN if it is missing or invalid.
        if not candidate_id:
            return np.nan
        value = scores[ids.index(candidate_id)]
        return float(value) if np.isfinite(value) else np.nan

    # Oracle details.
    row["oracle_id"] = oracle_id
    row["oracle_shelf_code"] = int(catalog[oracle].indices[0])
    row["oracle_snr_db"] = oracle_snr
    row["oracle_sampling_offset_ui"] = float(results[oracle_id].sampling_offset_ui)
    row["oracle_decision_errors"] = int(results[oracle_id].decision_errors)
    # Headroom: how much better the oracle is than a fixed setting.
    row["reference_snr_db"] = snr_of(reference_id)
    row["headroom_vs_reference_db"] = oracle_snr - row["reference_snr_db"]
    row["center_snr_db"] = snr_of(center_id)
    row["headroom_vs_center_db"] = oracle_snr - row["center_snr_db"]
    # Regret of the best constant setting in this scenario.
    row["best_constant_snr_db"] = snr_of(constant_id)
    row["best_constant_regret_db"] = oracle_snr - row["best_constant_snr_db"]
    # Candidates within near_tie_db of the oracle (the oracle itself included).
    row["near_ties"] = int(np.count_nonzero(scores >= oracle_snr - near_tie_db))

    # Coarse-to-fine baseline, replayed on the stored measurements. All
    # candidates share the scenario's random streams, so this gives exactly
    # the result of running the search with the evaluator.
    try:
        search = coarse_to_fine_search_v2(lambda candidate: results[candidate.candidate_id], tuple(catalog))
    except ValueError:
        # No valid coarse-grid candidate: the search has no answer.
        return row
    row["coarse_to_fine_id"] = search.best.candidate_id
    row["coarse_to_fine_snr_db"] = float(search.best.minimum_eye_snr_db)
    row["coarse_to_fine_regret_db"] = oracle_snr - float(search.best.minimum_eye_snr_db)
    row["coarse_to_fine_evaluations"] = len(search.evaluations)
    return row


def build_scenario_rows(
    results: dict[tuple[str, str], Sequence[CandidateEvaluationV2]],
    profiles: Sequence[str],
    scenarios: Sequence[DiagnosticScenario],
    catalog: Sequence[CtleV2Candidate],
) -> list[dict[str, object]]:
    """One row per profile, scenario and catalog, plus the shelf benefit.

    results[(profile, scenario_id)] holds the evaluations of the full catalog.
    """
    # The two catalogs: shelf off (the v1 catalog) and the full v2 catalog.
    catalogs = {
        "125": tuple(candidate for candidate in catalog if candidate.indices[0] == 0),
        "625": tuple(catalog),
    }
    reference_id = v1_reference_candidate().candidate_id
    # The center of the 125 catalog is the v1 reference itself.
    center_ids = {"125": reference_id, "625": center_candidate().candidate_id}
    rows: list[dict[str, object]] = []
    for profile in profiles:
        # This profile's results, by scenario and then by candidate ID.
        by_scenario = {
            item.scenario_id: {result.candidate_id: result for result in results[(profile, item.scenario_id)]}
            for item in scenarios
        }
        profile_rows = []
        for name in CATALOG_NAMES:
            subset = catalogs[name]
            ids = [candidate.candidate_id for candidate in subset]
            # Score table of this catalog: one row per scenario.
            table = np.array([candidate_scores(by_scenario[item.scenario_id], ids) for item in scenarios])
            # The single best fixed setting over all scenarios (in-sample, so optimistic).
            constant = best_constant_index(table, ids)
            constant_id = None if constant is None else ids[constant]
            for item in scenarios:
                metrics = catalog_metrics(
                    by_scenario[item.scenario_id], subset, reference_id, center_ids[name], constant_id
                )
                profile_rows.append(
                    {
                        "profile": profile,
                        "scenario_id": item.scenario_id,
                        "loss_db": item.scenario.loss_db,
                        "skin_fraction": item.scenario.skin_fraction,
                        "noise": item.noise.name,
                        "crosstalk": item.crosstalk.name,
                        "catalog": name,
                        **metrics,
                        # Filled in below for the 625 rows only.
                        "shelf_benefit_db": np.nan,
                    }
                )
        # Shelf benefit: best of 625 minus best of 125 in the same scenario. The
        # 125 catalog is part of the 625 one, so the benefit is never negative.
        best_125 = {row["scenario_id"]: row["oracle_snr_db"] for row in profile_rows if row["catalog"] == "125"}
        for row in profile_rows:
            if row["catalog"] == "625":
                row["shelf_benefit_db"] = row["oracle_snr_db"] - best_125[row["scenario_id"]]
        rows.extend(profile_rows)
    return rows


def describe(values) -> dict[str, object]:
    """Count, mean, median, 95th percentile, min and max of the finite values.

    Non-finite values (missing metrics) are counted separately. Statistics are
    None when there is no finite value.
    """
    array = np.asarray(list(values), dtype=float)
    finite = array[np.isfinite(array)]
    stats: dict[str, object] = {"count": int(finite.size), "non_finite": int(array.size - finite.size)}
    if finite.size == 0:
        stats.update(mean=None, median=None, p95=None, min=None, max=None)
        return stats
    stats.update(
        mean=float(np.mean(finite)),
        median=float(np.median(finite)),
        p95=float(np.percentile(finite, 95)),
        min=float(np.min(finite)),
        max=float(np.max(finite)),
    )
    return stats


def _column(rows: Sequence[dict[str, object]], field: str) -> list[float]:
    """The numeric values of one column."""
    return [float(row[field]) for row in rows]


def _mean_by_loss(rows: Sequence[dict[str, object]], fields: Sequence[str]) -> dict[str, dict[str, object]]:
    """Mean of each field for each loss level, keyed by the loss as text (e.g. "20")."""
    losses = sorted({float(row["loss_db"]) for row in rows})
    return {
        f"{loss:g}": {
            field: describe(_column([row for row in rows if row["loss_db"] == loss], field))["mean"]
            for field in fields
        }
        for loss in losses
    }


def summarize(
    rows: Sequence[dict[str, object]],
    profiles: Sequence[str],
    gate_threshold_db: float = GATE_THRESHOLD_DB,
) -> dict[str, object]:
    """Aggregate the scenario rows into summary.json: per profile, per catalog, and the gate."""
    profile_summaries: dict[str, object] = {}
    per_profile_gate: dict[str, object] = {}
    for profile in profiles:
        entry: dict[str, object] = {}
        for name in CATALOG_NAMES:
            selected = [row for row in rows if row["profile"] == profile and row["catalog"] == name]
            entry[f"catalog_{name}"] = {
                "scenarios": len(selected),
                "headroom_vs_reference_db": describe(_column(selected, "headroom_vs_reference_db")),
                "headroom_vs_center_db": describe(_column(selected, "headroom_vs_center_db")),
                # The best constant is the same in every row of this catalog.
                "best_constant_id": selected[0]["best_constant_id"] if selected else "",
                "best_constant_regret_db": describe(_column(selected, "best_constant_regret_db")),
                "near_ties": describe(_column(selected, "near_ties")),
                "coarse_to_fine_regret_db": describe(_column(selected, "coarse_to_fine_regret_db")),
                "coarse_to_fine_evaluations": describe(_column(selected, "coarse_to_fine_evaluations")),
                "invalid_candidates": int(sum(row["invalid_candidates"] for row in selected)),
                "unlocked_candidates": int(sum(row["unlocked_candidates"] for row in selected)),
                "mean_by_loss_db": _mean_by_loss(
                    selected,
                    ("headroom_vs_reference_db", "best_constant_regret_db", "coarse_to_fine_regret_db"),
                ),
            }
        # Shelf statistics come from the 625 rows.
        full = [row for row in rows if row["profile"] == profile and row["catalog"] == "625"]
        codes = [int(row["oracle_shelf_code"]) for row in full if np.isfinite(row["oracle_shelf_code"])]
        entry["shelf"] = {
            "benefit_db": describe(_column(full, "shelf_benefit_db")),
            "mean_benefit_by_loss_db": _mean_by_loss(full, ("shelf_benefit_db",)),
            # How often the best candidate uses each shelf code S0..S4.
            "oracle_shelf_codes": {f"S{code}": codes.count(code) for code in range(5)},
        }
        profile_summaries[profile] = entry
        # Gate value of this profile: mean headroom over the v1 reference, 625 catalog.
        mean_125 = entry["catalog_125"]["headroom_vs_reference_db"]["mean"]
        mean_625 = entry["catalog_625"]["headroom_vs_reference_db"]["mean"]
        per_profile_gate[profile] = {
            "mean_headroom_125_db": mean_125,
            "mean_headroom_625_db": mean_625,
            "pass": bool(mean_625 is not None and mean_625 >= gate_threshold_db),
        }
    return {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "benchmark_id": BENCHMARK_ID_V2,
        "gate": {
            "rule": (
                "Stage 1 passes if at least one profile has a mean oracle headroom over "
                f"{v1_reference_candidate().candidate_id} of at least {gate_threshold_db} dB "
                "with the 625-candidate catalog"
            ),
            "threshold_db": gate_threshold_db,
            "per_profile": per_profile_gate,
            "stage_1_pass": any(value["pass"] for value in per_profile_gate.values()),
        },
        "profiles": profile_summaries,
    }


def candidate_rows(
    results: dict[tuple[str, str], Sequence[CandidateEvaluationV2]],
    profiles: Sequence[str],
    scenarios: Sequence[DiagnosticScenario],
    catalog: Sequence[CtleV2Candidate],
) -> list[dict[str, object]]:
    """One row per profile, scenario and candidate, for candidate_scores.csv."""
    rows = []
    for profile in profiles:
        for item in scenarios:
            for candidate, result in zip(catalog, results[(profile, item.scenario_id)]):
                shelf, low, mid, high = candidate.indices
                ltp = result.ltp
                rows.append(
                    {
                        "profile": profile,
                        "scenario_id": item.scenario_id,
                        "candidate_id": result.candidate_id,
                        "shelf_code": shelf,
                        "low_code": low,
                        "mid_code": mid,
                        "high_code": high,
                        # Shelf-off candidates form the v1 catalog.
                        "in_v1_catalog": shelf == 0,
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
                        "ltp_valid": "" if ltp is None else ltp.valid,
                        "ltp_minimum_eye_db": (
                            np.nan if ltp is None or ltp.minimum_eye_db is None else ltp.minimum_eye_db
                        ),
                    }
                )
    return rows


def scenario_metadata(item: DiagnosticScenario) -> dict[str, object]:
    """Everything that defines one scenario, for manifest.json."""
    scenario = item.scenario
    crosstalk = scenario.crosstalk
    return {
        "scenario_id": item.scenario_id,
        "loss_db": scenario.loss_db,
        "skin_fraction": scenario.skin_fraction,
        "noise": item.noise.name,
        "input_noise_mv": item.noise.input_mv,
        "post_noise_mv": item.noise.post_mv,
        "crosstalk": item.crosstalk.name,
        "icn_mv": item.crosstalk.icn_mv,
        # The level-unit values the evaluator actually uses.
        "sigma_in": scenario.sigma_in,
        "sigma_post": scenario.sigma_post,
        "next_rms": 0.0 if crosstalk is None else crosstalk.next_rms,
        "fext_rms": 0.0 if crosstalk is None else crosstalk.fext_rms,
        "crosstalk_phase_offset_ui": None if crosstalk is None else crosstalk.phase_offset_ui,
        "next_corner": None if crosstalk is None else crosstalk.next_corner,
        "seed": scenario.seed,
    }


def build_manifest(
    profiles: Sequence[str],
    scenarios: Sequence[DiagnosticScenario],
    config: CtleBenchmarkV2Config,
    catalog: Sequence[CtleV2Candidate],
    quick: bool,
) -> dict[str, object]:
    """Settings, versions and scenario definitions needed to reproduce the run."""
    return {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "benchmark_id": BENCHMARK_ID_V2,
        "simulator_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "quick": quick,
        "profiles": {name: asdict(RECEIVER_PROFILES[name]) for name in profiles},
        "evaluator_config": asdict(config),
        "catalog": {
            "candidates": len(catalog),
            "v1_candidates": sum(1 for candidate in catalog if candidate.indices[0] == 0),
            "reference_id": v1_reference_candidate().candidate_id,
            "center_id": center_candidate().candidate_id,
            "candidate_ids": [candidate.candidate_id for candidate in catalog],
        },
        "units": {
            "launch_peak_to_peak_mv": LAUNCH_PEAK_TO_PEAK_MV,
            "level_unit_mv": LEVEL_UNIT_MV,
            "fext_to_next_rms_ratio": FEXT_TO_NEXT_RATIO,
        },
        "noise_settings": [asdict(setting) for setting in NOISE_SETTINGS],
        "crosstalk_settings": [asdict(setting) for setting in CROSSTALK_SETTINGS],
        "scenarios": [scenario_metadata(item) for item in scenarios],
        "metrics": {
            "near_tie_db": NEAR_TIE_DB,
            "gate_threshold_db": GATE_THRESHOLD_DB,
            "best_constant": "chosen on the same scenarios it is scored on (optimistic)",
            "coarse_to_fine": "replayed on the stored measurements (common random numbers)",
        },
    }


def _fmt(value, digits: int = 2) -> str:
    """A number for the report, or "n/a" if it is missing."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def render_report(summary: dict[str, object], manifest: dict[str, object]) -> str:
    """Human-readable report.md with the gate and the main tables."""
    gate = summary["gate"]
    config = manifest["evaluator_config"]
    reference_id = manifest["catalog"]["reference_id"]
    lines = [
        "# Stage 1a diagnostic: does the CTLE choice matter?",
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
        "| Profile | Mean headroom, 125 candidates (dB) | Mean headroom, 625 candidates (dB) | Gate |",
        "|---|---|---|---|",
    ]
    for profile, value in gate["per_profile"].items():
        verdict = "pass" if value["pass"] else "fail"
        lines.append(
            f"| {profile} | {_fmt(value['mean_headroom_125_db'])} | {_fmt(value['mean_headroom_625_db'])} | {verdict} |"
        )
    lines += ["", f"**Stage 1 gate: {'pass' if gate['stage_1_pass'] else 'fail'}.**", ""]

    # Per profile and catalog.
    lines += [
        "## Problem relevance per profile",
        "",
        f"Headroom is the best candidate minus `{reference_id}`. Regret is the best candidate minus "
        "the chosen one. Values are over scenarios.",
        "",
        "| Profile | Catalog | Headroom mean / p95 / max (dB) | Best constant | Best-constant regret "
        "mean / p95 (dB) | Near ties, mean | Coarse-to-fine regret mean / max (dB) | Coarse-to-fine "
        "evaluations, mean | Invalid / unlocked |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        for name in CATALOG_NAMES:
            data = entry[f"catalog_{name}"]
            headroom = data["headroom_vs_reference_db"]
            constant = data["best_constant_regret_db"]
            search = data["coarse_to_fine_regret_db"]
            lines.append(
                f"| {profile} | {name} | {_fmt(headroom['mean'])} / {_fmt(headroom['p95'])} / "
                f"{_fmt(headroom['max'])} | `{data['best_constant_id'] or 'n/a'}` | "
                f"{_fmt(constant['mean'])} / {_fmt(constant['p95'])} | {_fmt(data['near_ties']['mean'], 1)} | "
                f"{_fmt(search['mean'])} / {_fmt(search['max'])} | "
                f"{_fmt(data['coarse_to_fine_evaluations']['mean'], 1)} | "
                f"{data['invalid_candidates']} / {data['unlocked_candidates']} |"
            )
    lines.append("")

    # Shelf stage.
    lines += [
        "## Shelf stage",
        "",
        "Shelf benefit is the best of 625 candidates minus the best of the 125 shelf-off candidates.",
        "",
        "| Profile | Shelf benefit mean / p95 / max (dB) | Best candidate's shelf code S0 / S1 / S2 / S3 / S4 |",
        "|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        benefit = entry["shelf"]["benefit_db"]
        codes = entry["shelf"]["oracle_shelf_codes"]
        lines.append(
            f"| {profile} | {_fmt(benefit['mean'])} / {_fmt(benefit['p95'])} / {_fmt(benefit['max'])} | "
            + " / ".join(str(codes[f"S{code}"]) for code in range(5))
            + " |"
        )
    lines.append("")

    # Breakdown by channel loss.
    lines += [
        "## By channel loss (means over scenarios)",
        "",
        "| Profile | Loss (dB) | Headroom, 125 (dB) | Headroom, 625 (dB) | Shelf benefit (dB) | "
        "Best-constant regret, 625 (dB) |",
        "|---|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        by_loss_125 = entry["catalog_125"]["mean_by_loss_db"]
        by_loss_625 = entry["catalog_625"]["mean_by_loss_db"]
        shelf_by_loss = entry["shelf"]["mean_benefit_by_loss_db"]
        for loss in by_loss_625:
            lines.append(
                f"| {profile} | {loss} | {_fmt(by_loss_125[loss]['headroom_vs_reference_db'])} | "
                f"{_fmt(by_loss_625[loss]['headroom_vs_reference_db'])} | "
                f"{_fmt(shelf_by_loss[loss]['shelf_benefit_db'])} | "
                f"{_fmt(by_loss_625[loss]['best_constant_regret_db'])} |"
            )
    lines += [
        "",
        "## Notes",
        "",
        "- All candidates of a scenario share its random streams (common random numbers).",
        "- The best constant is chosen on the same scenarios it is scored on, so its regret is optimistic.",
        "- Near ties count the candidates within "
        f"{manifest['metrics']['near_tie_db']} dB of the best one, the best one included.",
        "- Coarse-to-fine is replayed on the stored measurements; with common random numbers this is "
        "the same as running it.",
        "- Per-scenario values are in `scenario_summary.csv`; every candidate is in `candidate_scores.csv`.",
        "",
    ]
    return "\n".join(lines)


def _csv_value(value):
    """Write NaN and infinities as empty cells, like the v1 dataset files."""
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return ""
    return value


def write_outputs(
    output_dir: Path,
    candidates: Sequence[dict[str, object]],
    scenario_rows: Sequence[dict[str, object]],
    summary: dict[str, object],
    manifest: dict[str, object],
    report: str,
) -> None:
    """Write the five output files into a new directory (never overwrite)."""
    # exist_ok=False: refuse to write into an existing directory.
    output_dir.mkdir(parents=True, exist_ok=False)
    # Mode "x" also refuses to overwrite a file.
    for name, fields, rows in (
        ("candidate_scores.csv", CANDIDATE_FIELDS, candidates),
        ("scenario_summary.csv", SCENARIO_FIELDS, scenario_rows),
    ):
        with (output_dir / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({field: _csv_value(row[field]) for field in fields} for row in rows)
    # JSON files; allow_nan=False makes sure no NaN slips into them.
    for name, content in (("summary.json", summary), ("manifest.json", manifest)):
        with (output_dir / name).open("x", encoding="utf-8") as stream:
            json.dump(content, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    with (output_dir / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(report)


def run_diagnostic(
    output_dir: str | Path,
    profiles: Sequence[str] = tuple(RECEIVER_PROFILES),
    config: CtleBenchmarkV2Config = CtleBenchmarkV2Config(trainer="ls"),
    scenarios: Sequence[DiagnosticScenario] | None = None,
    workers: int = 1,
    quick: bool = False,
    measure: Measure = measure_scenario,
    progress: Callable[[str], None] | None = print,
) -> dict[str, object]:
    """Measure every profile and scenario, then write the outputs. Returns the summary."""
    output_dir = Path(output_dir)
    # Fail before any work if the results could not be written.
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    # Profiles must be known and listed once.
    profiles = tuple(profiles)
    if not profiles or len(set(profiles)) != len(profiles) or any(p not in RECEIVER_PROFILES for p in profiles):
        raise ValueError(f"profiles must be distinct names from {tuple(RECEIVER_PROFILES)}")
    # Default to the declared grid; scenario IDs must be unique.
    scenarios = diagnostic_scenarios(config) if scenarios is None else tuple(scenarios)
    if not scenarios or len({item.scenario_id for item in scenarios}) != len(scenarios):
        raise ValueError("scenarios must be non-empty with unique IDs")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    catalog = ctle_v2_catalog(config.shelf_zero)
    catalog_ids = tuple(candidate.candidate_id for candidate in catalog)
    # One task per profile and scenario; each measures the whole catalog.
    tasks = [(profile, item) for profile in profiles for item in scenarios]
    results: dict[tuple[str, str], tuple[CandidateEvaluationV2, ...]] = {}
    start = time.perf_counter()

    def record(done: int, profile: str, item: DiagnosticScenario, evaluations) -> None:
        # The worker must return the whole catalog, in catalog order.
        evaluations = tuple(evaluations)
        if tuple(result.candidate_id for result in evaluations) != catalog_ids:
            raise RuntimeError(f"{profile} {item.scenario_id}: results do not match the catalog")
        results[(profile, item.scenario_id)] = evaluations
        if progress is not None:
            # One progress line: the best candidate and the elapsed time.
            scores = candidate_scores({r.candidate_id: r for r in evaluations}, catalog_ids)
            best = best_index(scores, catalog_ids)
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

    # Turn the measurements into the output tables, summary and report.
    scenario_rows = build_scenario_rows(results, profiles, scenarios, catalog)
    summary = summarize(scenario_rows, profiles)
    manifest = build_manifest(profiles, scenarios, config, catalog, quick)
    report = render_report(summary, manifest)
    write_outputs(
        output_dir,
        candidate_rows(results, profiles, scenarios, catalog),
        scenario_rows,
        summary,
        manifest,
        report,
    )
    return summary


def parse_profiles(text: str) -> tuple[str, ...]:
    """Turn "P1,P4" into ("P1", "P4"), rejecting unknown or repeated names."""
    names = tuple(name.strip().upper() for name in text.split(",") if name.strip())
    if not names or len(set(names)) != len(names) or any(name not in RECEIVER_PROFILES for name in names):
        raise argparse.ArgumentTypeError(f"profiles must be distinct names from {', '.join(RECEIVER_PROFILES)}")
    return names


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Stage 1a diagnostic of benchmark ml-equalizer-3stage-sim-v2: does the CTLE choice matter?"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"new output directory, must not exist (default {DEFAULT_OUTPUT}, or {DEFAULT_QUICK_OUTPUT} with --quick)",
    )
    parser.add_argument(
        "--profiles",
        type=parse_profiles,
        default=tuple(RECEIVER_PROFILES),
        help="comma-separated receiver profiles (default P1,P2,P3,P4)",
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
    # The declared grid, or its quick subset.
    scenarios = diagnostic_scenarios(config)
    if args.quick:
        scenarios = tuple(item for item in scenarios if item.scenario_id in QUICK_SCENARIO_IDS)
    output = args.output or (DEFAULT_QUICK_OUTPUT if args.quick else DEFAULT_OUTPUT)

    print(
        f"{len(args.profiles)} profiles x {len(scenarios)} scenarios x 625 candidates, "
        f"trainer {config.trainer}, {args.workers} workers -> {output}",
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
    )
    # Short gate result on the console; the full tables are in report.md.
    gate = summary["gate"]
    for profile, value in gate["per_profile"].items():
        print(
            f"{profile}: mean headroom {_fmt(value['mean_headroom_125_db'])} dB (125), "
            f"{_fmt(value['mean_headroom_625_db'])} dB (625) -> {'pass' if value['pass'] else 'fail'}"
        )
    print(f"Stage 1 gate: {'PASS' if gate['stage_1_pass'] else 'FAIL'}. Report: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
