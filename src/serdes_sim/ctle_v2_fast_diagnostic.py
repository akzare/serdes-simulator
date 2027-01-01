"""Stage 3 diagnostic: the fast evaluator against the full evaluator's labels.

This is the Stage 3 exit gate of docs/design_doc/ML_EQUALIZER_V2_PLAN.md,
pre-registered in its section 9.1 before any Stage 3 run. In short:

* **Regret** of a choice: the scenario's best label minus the label of the
  chosen candidate (dB). Labels are the stored full-evaluator scores (LS).
* **Added regret**: the regret of the fast choice minus the regret of a
  full-evaluator choice made on its own independent streams (a "full
  repeat"), on the same task and in the same draw.
* Two gated tasks:
  (a) ``top5``: choose among the physics selector's top 5;
  (b) ``search``: the complete coarse-to-fine search, run live.
* **Gate:** for every profile and both tasks, the mean added regret over the
  80 validation scenarios is at most 0.05 dB, and no choice has an invalid
  label. Each scenario's value is the mean of 4 independent draws; 95%
  intervals are over scenarios.

Also reported (not gated):

* does the fast check help? Physics top 1 against physics plus K = 1, 2, 3, 5
  fast checks, and a combined choice that weights prediction and measurement
  by their error variances (weights set on 24 calibration scenarios outside
  the 80);
* fast-versus-full consistency on the 81 coarse points of every search (rank
  correlation, top-5 overlap) and the flip rate, each next to the full repeat;
* NLMS instead of LS for P4 (a sensitivity);
* the upward bias of a winner's own fast score (why it is never reported as
  the winner's SNR).

Inputs are the label runs of Stage 1b (ctle_v2b_diagnostic, its extended
family) and Stage 2 (ctle_v2_validation_labels: continuous and stress-drift).
The physics top 5 come from the Stage 2 selector (ctle_physics_v2, the
four-setting design), re-run per scenario; it is deterministic, so it
reproduces the Stage 2 run. --check-selector compares its top 1 with that run.

Usage (the output directory must not exist yet):

    python -m serdes_sim.ctle_v2_fast_diagnostic --labels data/ml_equalizer/v2-stage1b-diagnostic \
        data/ml_equalizer/v2-stage2-labels --check-selector data/ml_equalizer/v2-stage2-selector \
        --output <new folder>

Each finished task (one profile in one scenario) is kept in
'<output>.checkpoint'. If the run stops, repeat the same command with
--resume to evaluate only the tasks still missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import scipy
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from . import __version__
from . import ctle_fast_v2 as fast
from . import ctle_physics_v2 as physics
from . import ctle_v2_diagnostic as stage1a
from . import ctle_v2_selector as selector
from . import ctle_v2_validation_labels as labels
from . import ctle_v2b_diagnostic as diag
from .ctle_benchmark_v2 import (
    RECEIVER_PROFILES,
    CandidateEvaluationV2,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    coarse_codes,
    coarse_to_fine_search_v2,
)
from .ctle_cascade_v2 import CtleV2Candidate
from .ctle_v2_checkpoint import Checkpoint

# Version of this diagnostic's metrics and gate.
DIAGNOSTIC_VERSION = "v2-stage3-fast-diagnostic-v1"

# Default quick output (a full run needs --output, so it never lands in data/ by accident).
DEFAULT_QUICK_OUTPUT = Path("data/ml_equalizer/v2-stage3-fast-quick")

# The gate: mean added regret at most this many dB, per profile and gated task.
GATE_ADDED_REGRET_DB = 0.05

# Task names: (a) choose among the physics top 5, (b) the coarse-to-fine search,
# and the P4 sensitivity (task a with the NLMS trainer).
TASK_TOP = "top5"
TASK_SEARCH = "search"
TASK_NLMS = "top5-nlms"
GATED_TASKS = (TASK_TOP, TASK_SEARCH)
TASK_ORDER = (TASK_TOP, TASK_SEARCH, TASK_NLMS)

# The validation families (as in Stage 2): 24 extended, 32 continuous, 24 stress-drift.
VALIDATION_FAMILIES = selector.VALIDATION_FAMILIES

# Independent draws per scenario.
DRAWS = 4

# Candidates the physics selector hands to the fast check (task a).
TOP_K = 5

# Fast checks compared with physics top 1 (the first K of the top 5).
CHECK_COUNTS = (1, 2, 3, 5)

# Profiles that also get the NLMS sensitivity.
NLMS_PROFILES = ("P4",)

# Calibration family of the combined choice: new continuous scenarios, outside the 80.
CALIBRATION_COUNT = 24
CALIBRATION_SEED = 5000
CALIBRATION_PREFIX = "cal"

# The physics selector: the Stage 2 four-setting design.
DESIGN_NAME = selector.GATE_DESIGN
DESIGN = selector.DESIGNS[DESIGN_NAME]

# Confidence level of every interval (over scenarios).
INTERVAL_LEVEL = 0.95

# The labels must be the full evaluator with least squares (plan section 9.1, item 3).
LABEL_TRAINER = "ls"

# Number of every profile in the measurement seeds (P1 = 0 ... P4 = 3).
PROFILE_NUMBER = {name: number for number, name in enumerate(RECEIVER_PROFILES)}

# The two kinds of task.
KIND_VALIDATION = "validation"
KIND_CALIBRATION = "calibration"

# Choice rules of the fast-check study.
RULE_MEASURED = "measured"  # the best fast measurement among the top K
RULE_COMBINED = "combined"  # the best of w * prediction + (1 - w) * measurement
CHECK_RULES = (RULE_MEASURED, RULE_COMBINED)

# Quick mode: a few scenarios, two profiles and one draw, to check the command.
QUICK_PROFILES = ("P1", "P4")
QUICK_SCENARIOS_PER_FAMILY = 1
QUICK_DRAWS = 1
QUICK_CALIBRATION_COUNT = 2

# Columns of choices.csv: one row per profile, scenario, draw and task.
CHOICE_FIELDS = (
    "profile",
    "scenario_id",
    "family",
    "aggressors",
    "loss_db",
    "draw",
    "task",
    "label_best_id",
    "label_best_db",
    "label_choice_id",
    "fast_choice_id",
    "full_choice_id",
    "fast_label_db",
    "full_label_db",
    "fast_regret_db",
    "full_regret_db",
    "added_regret_db",
    "fast_flip",
    "full_flip",
    "fast_winner_score_db",
    "fast_winner_optimism_db",
    "fast_evaluations",
    "full_evaluations",
    "fast_symbols",
    "full_symbols",
    "fast_coarse_spearman",
    "full_coarse_spearman",
    "fast_coarse_top5_overlap",
    "full_coarse_top5_overlap",
)

# Columns of checks.csv: one row per profile, scenario, draw, K and rule.
CHECK_FIELDS = (
    "profile",
    "scenario_id",
    "family",
    "draw",
    "checks",
    "rule",
    "chosen_id",
    "regret_db",
    "physics_regret_db",
    "reduction_db",
    "symbols",
)

# Columns of calibration.csv: one row per profile, calibration scenario, top-5 rank and draw.
CALIBRATION_FIELDS = ("profile", "scenario_id", "rank", "candidate_id", "predicted_db", "label_db", "draw", "fast_db")

# Columns of measurements.csv: every measurement of the validation tasks.
MEASUREMENT_FIELDS = ("profile", "scenario_id", "draw", "method", "candidate_id", "score_db", "label_db")


# ------------------------------------------------------------------ records
@dataclass(frozen=True, eq=False)
class SearchRecord:
    """One coarse-to-fine search: every candidate it measured, and its choice. (eq=False: dict field.)"""

    scores: dict  # catalog index -> measured minimum eye SNR in dB (-inf when the measurement is invalid)
    chosen: int | None  # catalog index of the search's choice; None when no coarse measurement was valid
    coarse_evaluations: int  # how many of the measurements were coarse-grid points

    def __post_init__(self) -> None:
        # A choice must be one of the measured candidates.
        if self.chosen is not None and self.chosen not in self.scores:
            raise ValueError("the search's choice must be one of its measured candidates")


@dataclass(frozen=True, eq=False)
class DrawRecord:
    """The measurements of one draw. The top-5 tuples follow the prediction order (best first)."""

    draw: int  # draw number, 0 .. draws-1
    fast_top: tuple  # fast LS scores of the top 5 (dB)
    full_top: tuple | None = None  # full-repeat scores of the top 5 (validation only)
    nlms_top: tuple | None = None  # fast NLMS scores of the top 5 (NLMS profiles only)
    fast_search: SearchRecord | None = None  # coarse-to-fine with fast measurements (validation only)
    full_search: SearchRecord | None = None  # coarse-to-fine on the full repeat (validation only)

    def __post_init__(self) -> None:
        # Draws are numbered from 0 (bool is not a draw number).
        if isinstance(self.draw, bool) or not isinstance(self.draw, int) or self.draw < 0:
            raise ValueError("draw must be a non-negative integer")


@dataclass(frozen=True, eq=False)
class TaskOutcome:
    """Everything the worker computes for one profile in one scenario."""

    kind: str  # "validation" or "calibration"
    profile: str  # "P1" .. "P4"
    scenario_id: str
    top: tuple  # catalog indices of the physics top 5, the selector's choice first
    predicted: tuple  # their predicted minimum eye SNR (dB)
    top_labels: tuple | None  # calibration only: the labels of the top 5 (full evaluator, label streams)
    draws: tuple  # one DrawRecord per draw
    seconds: float  # worker time

    def __post_init__(self) -> None:
        # Only the two kinds exist, and a calibration outcome carries its own labels.
        if self.kind not in (KIND_VALIDATION, KIND_CALIBRATION):
            raise ValueError(f"kind must be {KIND_VALIDATION!r} or {KIND_CALIBRATION!r}")
        if (self.kind == KIND_CALIBRATION) != (self.top_labels is not None):
            raise ValueError("a calibration outcome, and only one, carries the labels of its top 5")
        # One prediction per top candidate.
        if len(self.top) != len(self.predicted):
            raise ValueError("top and predicted must have the same length")


# --------------------------------------------------------------- scenarios
def calibration_scenarios(
    config: CtleBenchmarkV2Config, count: int = CALIBRATION_COUNT, seed: int = CALIBRATION_SEED
) -> tuple:
    """The calibration family: new continuous scenarios (another seed), renamed 'cal-01', 'cal-02', ...

    The Stage 2 continuous generator draws them, so they come from the same
    ranges as the validation family, but with other values and seeds. The
    new IDs keep them apart from the validation scenarios ('cont-..').
    """
    items = labels.label_scenarios(config, ("continuous",), count, seed)
    return tuple(replace(item, scenario_id=f"{CALIBRATION_PREFIX}-{k + 1:02d}") for k, item in enumerate(items))


def top_candidates(predicted: np.ndarray, chosen: int, count: int = TOP_K) -> tuple[int, ...]:
    """Catalog indices of the physics top `count`: the selector's choice first, then the best other predictions.

    The order of the others is the stable sort of the predictions (as the
    Stage 2 diagnostic's top 5), so the first K are always the K best.
    """
    # Candidates by prediction, best first; the selector's own choice is put in front.
    order = [int(k) for k in np.argsort(-np.asarray(predicted, dtype=float), kind="stable") if int(k) != int(chosen)]
    return (int(chosen), *order[: count - 1])


def _score(result: CandidateEvaluationV2) -> float:
    """The selection score of one measurement in dB; -inf when the measurement is invalid."""
    return float(result.minimum_eye_snr_db) if result.valid else float("-inf")


def run_search(
    measure: Callable[[CtleV2Candidate], CandidateEvaluationV2],
    catalog: Sequence[CtleV2Candidate],
    index_of: dict[str, int],
) -> SearchRecord:
    """Run coarse_to_fine_search_v2 with `measure`, and keep a compact record of it.

    The record holds every measured score by catalog index, the choice and
    the number of coarse points. The search refuses to choose when no coarse
    measurement is valid; that case is kept as a search without a choice
    (chosen None: an invalid choice for the gate), so one bad scenario cannot
    stop a long run.
    """
    # Every measurement the search makes, by catalog index (kept even if the search refuses).
    measured: dict[int, float] = {}

    def recording(candidate: CtleV2Candidate) -> CandidateEvaluationV2:
        """One measurement of the search, also kept in `measured`."""
        result = measure(candidate)
        measured[index_of[candidate.candidate_id]] = _score(result)
        return result

    try:
        result = coarse_to_fine_search_v2(recording, catalog)
    except ValueError:
        # Only the "no valid coarse measurement" refusal is kept; any other error is a bug and stops the run.
        if not measured or any(np.isfinite(score) for score in measured.values()):
            raise
        return SearchRecord(scores=dict(sorted(measured.items())), chosen=None, coarse_evaluations=len(measured))
    scores = {index_of[evaluation.candidate_id]: _score(evaluation) for evaluation in result.evaluations}
    return SearchRecord(scores=scores, chosen=index_of[result.best.candidate_id], coarse_evaluations=result.coarse_evaluations)


# ------------------------------------------------------------------ worker
def evaluate_task(
    kind: str,
    profile_name: str,
    scenario: CtleScenarioV2,
    scenario_id: str,
    config: CtleBenchmarkV2Config,
    draws: int,
) -> TaskOutcome:
    """All measurements of one profile in one scenario. Runs in a worker process.

    1. Physics: the Stage 2 acquisition and selector give the top 5.
    2. Calibration: the labels of the top 5 (full evaluator, label streams),
       then per draw a fast measurement of each.
    3. Validation, per draw: fast measurements of the top 5; a full repeat
       (new seed) that measures the top 5 and runs its own search; a search
       with fast measurements; for NLMS profiles the top 5 with NLMS.
    """
    start = time.perf_counter()
    catalog = diag.stage1b_catalog(config.shelf_zero)
    by_id = {candidate.candidate_id: candidate for candidate in catalog}
    index_of = {candidate.candidate_id: k for k, candidate in enumerate(catalog)}
    profile = RECEIVER_PROFILES[profile_name]

    # 1) The full evaluator with the labels' settings, on the label streams.
    full = CtleV2Evaluator(profile, config)
    prepared = full.prepare(scenario)
    # The physics selector, exactly as in Stage 2 (its catalog model is cached per process).
    model = physics.build_catalog_model(catalog, config, DESIGN)
    acquisition = physics.simulate_acquisition(full, prepared, by_id, profile.timing, DESIGN)
    prediction = physics.run_selector(acquisition, model, profile, config, DESIGN)
    top = top_candidates(prediction.predicted_db, prediction.chosen_index)
    predicted = tuple(float(prediction.predicted_db[k]) for k in top)

    # Fast evaluators: LS for every profile, NLMS as the sensitivity of the NLMS profiles.
    fast_ls = fast.FastEvaluator(profile, config)
    fast_nlms = None
    if kind == KIND_VALIDATION and profile_name in NLMS_PROFILES:
        fast_nlms = fast.FastEvaluator(profile, config, fast.FastSettings(trainer="nlms"))
    # The first parts of every measurement key: this scenario and this profile.
    base_key = (fast.scenario_key(scenario_id), PROFILE_NUMBER[profile_name])

    top_labels = None
    if kind == KIND_CALIBRATION:
        # 2) Calibration labels: the full evaluator on the label streams, top 5 only.
        top_labels = tuple(_score(full.evaluate(prepared, catalog[k])) for k in top)

    records = []
    for draw in range(draws):
        # Fast LS measurements of the top 5, each on its own streams.
        fast_top = tuple(_score(fast_ls.measure(scenario, catalog[k], (*base_key, draw, fast.TASK_TOP, k))) for k in top)
        if kind == KIND_CALIBRATION:
            records.append(DrawRecord(draw=draw, fast_top=fast_top))
            continue

        # 3) The full repeat of this draw: the full evaluator on a new seed,
        #    shared by every candidate it measures (as in the labels).
        repeat_scenario = fast.full_repeat_scenario(scenario, (*base_key, draw, fast.TASK_FULL, 0), config.timing_resolution)
        repeat = full.prepare(repeat_scenario)
        # One full measurement per candidate and draw: the top 5 and the search share them.
        cache: dict[str, CandidateEvaluationV2] = {}

        def full_measure(candidate):
            """The full repeat's measurement of one candidate (measured once per draw)."""
            if candidate.candidate_id not in cache:
                cache[candidate.candidate_id] = full.evaluate(repeat, candidate)
            return cache[candidate.candidate_id]

        full_top = tuple(_score(full_measure(catalog[k])) for k in top)
        full_search = run_search(full_measure, catalog, index_of)
        # The search with fast measurements, run live (its path follows its own noise).
        fast_measure = fast.search_measure(fast_ls, scenario, catalog, (*base_key, draw, fast.TASK_SEARCH))
        fast_search = run_search(fast_measure, catalog, index_of)
        # The NLMS sensitivity: the top 5 measured with NLMS instead of LS.
        nlms_top = None
        if fast_nlms is not None:
            nlms_top = tuple(_score(fast_nlms.measure(scenario, catalog[k], (*base_key, draw, fast.TASK_NLMS, k))) for k in top)
        records.append(
            DrawRecord(
                draw=draw,
                fast_top=fast_top,
                full_top=full_top,
                nlms_top=nlms_top,
                fast_search=fast_search,
                full_search=full_search,
            )
        )
    return TaskOutcome(
        kind=kind,
        profile=profile_name,
        scenario_id=scenario_id,
        top=top,
        predicted=predicted,
        top_labels=top_labels,
        draws=tuple(records),
        seconds=time.perf_counter() - start,
    )


# Signature of the per-task function; tests pass a fake one.
Evaluate = Callable[[str, str, CtleScenarioV2, str, CtleBenchmarkV2Config, int], TaskOutcome]


# ----------------------------------------------------------------- metrics
def best_position(scores: Sequence[float], ids: Sequence[str]) -> int | None:
    """Position of the highest finite score; a tie goes to the smaller candidate ID (the search's own rule).

    None when no score is finite.
    """
    # (-score, ID, position): the smallest tuple is the highest score, then the smallest ID.
    ranked = [(-float(score), str(candidate_id), position) for position, (score, candidate_id) in enumerate(zip(scores, ids)) if np.isfinite(score)]
    return min(ranked)[2] if ranked else None


def regret_db(scores: np.ndarray, column: int | None) -> float:
    """The best label minus the label of the chosen column, in dB; +inf without a choice or for an invalid label."""
    if column is None:
        return float("inf")
    value = float(scores[column])
    return float(np.max(scores) - value) if np.isfinite(value) else float("inf")


def mean_interval(values: Sequence[float], level: float = INTERVAL_LEVEL) -> dict[str, object]:
    """Mean of the finite values and its t-interval (one value per independent unit, here a scenario).

    Non-finite values are counted, not averaged. The interval needs two values.
    """
    array = np.asarray(list(values), dtype=float)
    finite = array[np.isfinite(array)]
    result: dict[str, object] = {"n": int(finite.size), "non_finite": int(array.size - finite.size), "mean": None, "low": None, "high": None}
    if finite.size == 0:
        return result
    mean = float(np.mean(finite))
    result["mean"] = mean
    if finite.size >= 2:
        # Half-width: the t quantile times the standard error of the mean.
        quantile = float(student_t.ppf(0.5 + level / 2, finite.size - 1))
        half = float(quantile * np.std(finite, ddof=1) / np.sqrt(finite.size))
        result["low"] = mean - half
        result["high"] = mean + half
    return result


def scenario_means(rows: Sequence[dict], key: str) -> list[float]:
    """One value per scenario: the mean of `key` over that scenario's draws (NaN if any draw is not finite)."""
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(row["scenario_id"], []).append(float(row[key]))
    means = []
    for values in groups.values():
        array = np.asarray(values, dtype=float)
        # A draw without a finite value (an invalid choice) makes the scenario's value undefined.
        means.append(float(np.mean(array)) if np.isfinite(array).all() else float("nan"))
    return means


def coarse_columns(catalog) -> np.ndarray:
    """Catalog indices of the coarse grid, exactly as coarse_to_fine_search_v2 builds it (81 for the 1715 catalog)."""
    n_controls = len(catalog[0].indices)
    # The codes that occur for each control, and their coarse codes.
    present = [sorted({candidate.indices[d] for candidate in catalog}) for d in range(n_controls)]
    grid = [coarse_codes(codes) for codes in present]
    return np.array([k for k, candidate in enumerate(catalog) if all(candidate.indices[d] in grid[d] for d in range(n_controls))])


def coarse_consistency(record: SearchRecord, scores: np.ndarray, coarse: np.ndarray) -> tuple[float, int]:
    """(Spearman rho, top-5 overlap) of one search's coarse measurements against the labels.

    Every search measures the whole coarse grid first, so this compares fast,
    full repeat and labels on the same 81 candidates.
    """
    measured = np.array([record.scores.get(int(k), float("nan")) for k in coarse], dtype=float)
    truth = scores[coarse]
    usable = np.isfinite(measured) & np.isfinite(truth)
    rho = float("nan")
    if usable.sum() > 2:
        rho = float(spearmanr(measured[usable], truth[usable])[0])
    # The five best coarse points by measurement and by label (invalid ones last).
    best_measured = set(coarse[np.argsort(-np.where(np.isfinite(measured), measured, -np.inf), kind="stable")[:TOP_K]].tolist())
    best_truth = set(coarse[np.argsort(-np.where(np.isfinite(truth), truth, -np.inf), kind="stable")[:TOP_K]].tolist())
    return rho, len(best_measured & best_truth)


def calibration_weights(outcomes: Sequence[TaskOutcome]) -> dict[str, object]:
    """Error spreads of the prediction and of one fast measurement, and the prediction's weight.

    For each calibration scenario, the errors against the labels of its top 5
    are centered on their mean (a common offset does not change a choice),
    then pooled: variance = sum of squared centered errors / degrees of freedom.
    The prediction's weight is w = var_m / (var_p + var_m).
    """
    squares_p = squares_m = 0.0
    dof_p = dof_m = 0
    for outcome in outcomes:
        truth = np.asarray(outcome.top_labels, dtype=float)
        predicted = np.asarray(outcome.predicted, dtype=float)
        valid = np.isfinite(truth) & np.isfinite(predicted)
        if valid.sum() >= 2:
            # Prediction errors of this scenario, centered.
            errors = predicted[valid] - truth[valid]
            squares_p += float(np.sum((errors - errors.mean()) ** 2))
            dof_p += int(errors.size - 1)
        for record in outcome.draws:
            measured = np.asarray(record.fast_top, dtype=float)
            both = np.isfinite(truth) & np.isfinite(measured)
            if both.sum() >= 2:
                # Measurement errors of this scenario and draw, centered.
                errors = measured[both] - truth[both]
                squares_m += float(np.sum((errors - errors.mean()) ** 2))
                dof_m += int(errors.size - 1)
    variance_p = squares_p / dof_p if dof_p else float("nan")
    variance_m = squares_m / dof_m if dof_m else float("nan")
    weight = float("nan")
    if np.isfinite(variance_p) and np.isfinite(variance_m) and variance_p + variance_m > 0:
        weight = variance_m / (variance_p + variance_m)
    return {
        "scenarios": len(outcomes),
        "sigma_prediction_db": float(np.sqrt(variance_p)),
        "sigma_measurement_db": float(np.sqrt(variance_m)),
        "prediction_weight": weight,
        "prediction_dof": dof_p,
        "measurement_dof": dof_m,
    }


# -------------------------------------------------------------------- rows
def _choice_row(
    common: dict,
    draw: int,
    task: str,
    scores: np.ndarray,
    catalog_ids: Sequence[str],
    label_choice: int,
    fast_choice: int | None,
    full_choice: int | None,
    fast_winner: float,
    evaluations: tuple[int, int],
    symbols: tuple[int, int],
    consistency: tuple | None,
) -> dict[str, object]:
    """One choices.csv row: the fast and full-repeat choices of one task in one draw, scored by the labels."""
    best_column = int(np.argmax(scores))
    fast_regret = regret_db(scores, fast_choice)
    full_regret = regret_db(scores, full_choice)
    # Added regret is defined only when both choices have a valid label.
    added = fast_regret - full_regret if np.isfinite(fast_regret) and np.isfinite(full_regret) else float("nan")
    fast_label = float(scores[fast_choice]) if fast_choice is not None else float("-inf")
    # Consistency on the coarse grid exists for the search only.
    rho_fast, rho_full, overlap_fast, overlap_full = consistency if consistency is not None else (float("nan"),) * 4
    return {
        **common,
        "draw": draw,
        "task": task,
        "label_best_id": catalog_ids[best_column],
        "label_best_db": float(scores[best_column]),
        "label_choice_id": catalog_ids[label_choice],
        "fast_choice_id": "" if fast_choice is None else catalog_ids[fast_choice],
        "full_choice_id": "" if full_choice is None else catalog_ids[full_choice],
        "fast_label_db": fast_label,
        "full_label_db": float(scores[full_choice]) if full_choice is not None else float("-inf"),
        "fast_regret_db": fast_regret,
        "full_regret_db": full_regret,
        "added_regret_db": added,
        "fast_flip": int(fast_choice != label_choice),
        "full_flip": int(full_choice != label_choice),
        "fast_winner_score_db": fast_winner,
        # How much the winner's own fast score overstates its label.
        "fast_winner_optimism_db": fast_winner - fast_label if np.isfinite(fast_winner) and np.isfinite(fast_label) else float("nan"),
        "fast_evaluations": evaluations[0],
        "full_evaluations": evaluations[1],
        "fast_symbols": symbols[0],
        "full_symbols": symbols[1],
        "fast_coarse_spearman": rho_fast,
        "full_coarse_spearman": rho_full,
        "fast_coarse_top5_overlap": overlap_fast,
        "full_coarse_top5_overlap": overlap_full,
    }


def validation_rows(
    outcome: TaskOutcome,
    item,
    scores: np.ndarray,
    catalog,
    coarse: np.ndarray,
    charged: int,
    full_per_try: int,
) -> tuple[list[dict], list[dict]]:
    """choices.csv and measurements.csv rows of one validation outcome (every draw and task)."""
    catalog_ids = [candidate.candidate_id for candidate in catalog]
    top = list(outcome.top)
    top_ids = [catalog_ids[k] for k in top]
    scenario = item.scenario
    common = {
        "profile": outcome.profile,
        "scenario_id": outcome.scenario_id,
        "family": item.family,
        "aggressors": selector.aggressor_kind(scenario),
        "loss_db": scenario.loss_db,
    }
    # The labels' own choices: the best label among the top 5, and the search replayed on the labels.
    label_top = top[best_position(scores[top], top_ids)]
    label_search, _ = selector.replay_coarse_to_fine(scores, catalog)

    def pick(values: Sequence[float]) -> int | None:
        """Catalog index of the best of the top-5 measurements `values` (None if none is valid)."""
        position = best_position(values, top_ids)
        return None if position is None else top[position]

    choices: list[dict] = []
    measurements: list[dict] = []
    for record in outcome.draws:
        # (a) Top 5: fast LS against the full repeat.
        fast_choice = pick(record.fast_top)
        winner = record.fast_top[top.index(fast_choice)] if fast_choice is not None else float("nan")
        choices.append(
            _choice_row(
                common, record.draw, TASK_TOP, scores, catalog_ids, label_top, fast_choice, pick(record.full_top),
                winner, (len(top), len(top)), (len(top) * charged, len(top) * full_per_try), None,
            )
        )
        # (b) The search: fast against the full repeat, with the coarse-grid consistency.
        fast_search, full_search = record.fast_search, record.full_search
        rho_fast, overlap_fast = coarse_consistency(fast_search, scores, coarse)
        rho_full, overlap_full = coarse_consistency(full_search, scores, coarse)
        # The winner's own fast score (none when the search had no choice).
        search_winner = fast_search.scores[fast_search.chosen] if fast_search.chosen is not None else float("nan")
        choices.append(
            _choice_row(
                common, record.draw, TASK_SEARCH, scores, catalog_ids, label_search, fast_search.chosen, full_search.chosen,
                search_winner,
                (len(fast_search.scores), len(full_search.scores)),
                (len(fast_search.scores) * charged, len(full_search.scores) * full_per_try),
                (rho_fast, rho_full, overlap_fast, overlap_full),
            )
        )
        # The NLMS sensitivity, against the same full repeat.
        if record.nlms_top is not None:
            nlms_choice = pick(record.nlms_top)
            nlms_winner = record.nlms_top[top.index(nlms_choice)] if nlms_choice is not None else float("nan")
            choices.append(
                _choice_row(
                    common, record.draw, TASK_NLMS, scores, catalog_ids, label_top, nlms_choice, pick(record.full_top),
                    nlms_winner, (len(top), len(top)), (len(top) * charged, len(top) * full_per_try), None,
                )
            )
        # Every measurement of this draw, next to its label.
        per_method = [("fast-top5", dict(zip(top, record.fast_top))), ("full-top5", dict(zip(top, record.full_top)))]
        if record.nlms_top is not None:
            per_method.append(("nlms-top5", dict(zip(top, record.nlms_top))))
        per_method += [("fast-search", fast_search.scores), ("full-search", full_search.scores)]
        for method, measured in per_method:
            for k in sorted(measured):
                measurements.append(
                    {
                        "profile": outcome.profile,
                        "scenario_id": outcome.scenario_id,
                        "draw": record.draw,
                        "method": method,
                        "candidate_id": catalog_ids[k],
                        "score_db": float(measured[k]),
                        "label_db": float(scores[k]),
                    }
                )
    return choices, measurements


def check_rows(
    outcome: TaskOutcome,
    item,
    scores: np.ndarray,
    catalog_ids: Sequence[str],
    weight: float,
    acquisition: int,
    charged: int,
) -> list[dict]:
    """checks.csv rows of one validation outcome: physics plus K fast checks, per draw, K and rule."""
    top = list(outcome.top)
    top_ids = [catalog_ids[k] for k in top]
    predicted = np.asarray(outcome.predicted, dtype=float)
    # Physics alone: the selector's choice (the first of the top 5).
    physics_regret = regret_db(scores, top[0])
    rows = []
    for record in outcome.draws:
        measured = np.asarray(record.fast_top, dtype=float)
        for count in CHECK_COUNTS:
            rules = {RULE_MEASURED: measured[:count]}
            # The combined rule needs the calibration weight.
            if np.isfinite(weight):
                rules[RULE_COMBINED] = weight * predicted[:count] + (1.0 - weight) * measured[:count]
            for rule, values in rules.items():
                position = best_position(values, top_ids[:count])
                chosen = None if position is None else top[position]
                regret = regret_db(scores, chosen)
                rows.append(
                    {
                        "profile": outcome.profile,
                        "scenario_id": outcome.scenario_id,
                        "family": item.family,
                        "draw": record.draw,
                        "checks": count,
                        "rule": rule,
                        "chosen_id": "" if chosen is None else catalog_ids[chosen],
                        "regret_db": regret,
                        "physics_regret_db": physics_regret,
                        "reduction_db": physics_regret - regret if np.isfinite(regret) and np.isfinite(physics_regret) else float("nan"),
                        "symbols": acquisition + count * charged,
                    }
                )
    return rows


def calibration_rows(outcome: TaskOutcome, catalog_ids: Sequence[str]) -> list[dict]:
    """calibration.csv rows of one calibration outcome: prediction, label and fast measurement of the top 5."""
    rows = []
    for record in outcome.draws:
        for rank, k in enumerate(outcome.top):
            rows.append(
                {
                    "profile": outcome.profile,
                    "scenario_id": outcome.scenario_id,
                    "rank": rank + 1,
                    "candidate_id": catalog_ids[k],
                    "predicted_db": outcome.predicted[rank],
                    "label_db": outcome.top_labels[rank],
                    "draw": record.draw,
                    "fast_db": record.fast_top[rank],
                }
            )
    return rows


# ----------------------------------------------------------------- summary
def _task_summary(rows: Sequence[dict], task: str) -> dict[str, object]:
    """Statistics of one task: added regret (gate), both regrets, flips, optimism, cost and consistency."""
    mine = [row for row in rows if row["task"] == task]
    added_per_scenario = scenario_means(mine, "added_regret_db")
    summary = {
        "scenarios": len(added_per_scenario),
        "rows": len(mine),
        # The gate metric: per-scenario means, their mean and interval, and the spread.
        "added_regret_db": {**mean_interval(added_per_scenario), **{k: v for k, v in stage1a.describe(added_per_scenario).items() if k in ("p95", "max", "min", "median")}},
        "fast_regret_db": {**mean_interval(scenario_means(mine, "fast_regret_db")), "p95": stage1a.describe([row["fast_regret_db"] for row in mine])["p95"]},
        "full_regret_db": {**mean_interval(scenario_means(mine, "full_regret_db")), "p95": stage1a.describe([row["full_regret_db"] for row in mine])["p95"]},
        # Choices that differ from the labels' own choice for the same task.
        "fast_flip_rate": float(np.mean([row["fast_flip"] for row in mine])),
        "full_flip_rate": float(np.mean([row["full_flip"] for row in mine])),
        # The winner's own fast score minus its label.
        "winner_optimism_db": stage1a.describe([row["fast_winner_optimism_db"] for row in mine]),
        "fast_evaluations": float(np.mean([row["fast_evaluations"] for row in mine])),
        "full_evaluations": float(np.mean([row["full_evaluations"] for row in mine])),
        "fast_symbols": float(np.mean([row["fast_symbols"] for row in mine])),
        "full_symbols": float(np.mean([row["full_symbols"] for row in mine])),
    }
    if task == TASK_SEARCH:
        # Consistency on the coarse grid, fast against full repeat.
        for name in ("fast_coarse_spearman", "full_coarse_spearman", "fast_coarse_top5_overlap", "full_coarse_top5_overlap"):
            summary[name] = stage1a.describe([row[name] for row in mine])["mean"]
    return summary


def _checks_summary(rows: Sequence[dict], acquisition: int) -> dict[str, object]:
    """The fast-check study of one profile: physics top 1 and every K and rule."""
    # Physics top 1: one value per scenario (it has no draws), taken from the K = 1 rows.
    first = [row for row in rows if row["checks"] == CHECK_COUNTS[0] and row["rule"] == RULE_MEASURED]
    physics_per_scenario = scenario_means(first, "physics_regret_db")
    result: dict[str, object] = {
        "physics": {
            "regret_db": {**mean_interval(physics_per_scenario), "p95": stage1a.describe(physics_per_scenario)["p95"]},
            "symbols": acquisition,
        },
        "checks": {},
    }
    for count in CHECK_COUNTS:
        per_rule = {}
        for rule in CHECK_RULES:
            mine = [row for row in rows if row["checks"] == count and row["rule"] == rule]
            if not mine:
                continue
            reduction = mean_interval(scenario_means(mine, "reduction_db"))
            per_rule[rule] = {
                "regret_db": {**mean_interval(scenario_means(mine, "regret_db")), "p95": stage1a.describe([row["regret_db"] for row in mine])["p95"]},
                "reduction_db": reduction,
                # Pre-registered: K checks help only if the paired reduction's interval is above zero.
                "helps": bool(reduction["low"] is not None and reduction["low"] > 0),
                "symbols": int(mine[0]["symbols"]),
            }
        result["checks"][str(count)] = per_rule
    # "K = 1 is as good" when no larger K helps under the measured rule (the pre-registered verdict).
    larger = [result["checks"][str(count)].get(RULE_MEASURED, {}) for count in CHECK_COUNTS if count > 1]
    result["one_check_is_as_good"] = not any(entry.get("helps", False) for entry in larger)
    # The counts K whose combined rule helps, reported next to that verdict;
    # None when there is no combined rule (no calibration weight).
    if any(RULE_COMBINED in result["checks"][str(count)] for count in CHECK_COUNTS):
        result["combined_helps"] = [
            str(count) for count in CHECK_COUNTS if result["checks"][str(count)].get(RULE_COMBINED, {}).get("helps", False)
        ]
    else:
        result["combined_helps"] = None
    return result


def summarize(
    choice_rows: Sequence[dict],
    check_table: Sequence[dict],
    weights: dict[str, dict],
    profiles: Sequence[str],
    manifest: dict,
) -> dict[str, object]:
    """Per profile: tasks, fast-check study, calibration and cost; then the gate."""
    summary: dict[str, object] = {"profiles": {}}
    for profile in profiles:
        mine = [row for row in choice_rows if row["profile"] == profile]
        tasks = {task: _task_summary(mine, task) for task in TASK_ORDER if any(row["task"] == task for row in mine)}
        checks = _checks_summary([row for row in check_table if row["profile"] == profile], manifest["acquisition_symbols"])
        # Cost: physics against the fast and the long search.
        physics_symbols = manifest["acquisition_symbols"]
        one_check = physics_symbols + manifest["charged_symbols"][profile]
        search = tasks.get(TASK_SEARCH, {})
        fast_search_symbols = search.get("fast_symbols", float("nan"))
        full_search_symbols = search.get("full_symbols", float("nan"))
        summary["profiles"][profile] = {
            "tasks": tasks,
            "checks": checks,
            "calibration": weights.get(profile),
            "symbols": {
                "physics": physics_symbols,
                "physics_one_check": one_check,
                "fast_per_try": manifest["charged_symbols"][profile],
                "fast_search": fast_search_symbols,
                "full_search": full_search_symbols,
                "fast_search_over_physics": fast_search_symbols / physics_symbols,
                "fast_search_over_physics_one_check": fast_search_symbols / one_check,
                "full_search_over_physics": full_search_symbols / physics_symbols,
            },
        }
    # The gate: both gated tasks, every profile.
    gate = {}
    for profile in profiles:
        per_task = {}
        for task in GATED_TASKS:
            added = summary["profiles"][profile]["tasks"].get(task, {}).get("added_regret_db", {})
            mean = added.get("mean")
            invalid = added.get("non_finite", 0)
            passed = mean is not None and mean <= GATE_ADDED_REGRET_DB and invalid == 0
            per_task[task] = {
                "mean_added_regret_db": mean,
                "low": added.get("low"),
                "high": added.get("high"),
                "invalid_scenarios": invalid,
                "pass": passed,
            }
        gate[profile] = per_task
    summary["gate"] = {
        "threshold_db": GATE_ADDED_REGRET_DB,
        "tasks": list(GATED_TASKS),
        "families": list(VALIDATION_FAMILIES),
        "per_profile": gate,
        "stage_3_pass": bool(gate) and all(entry["pass"] for per_task in gate.values() for entry in per_task.values()),
    }
    return summary


def read_selector_choices(path: str | Path) -> dict[tuple[str, str], str]:
    """The choices of a Stage 2 selector run (the four-setting design), by (profile, scenario ID).

    Read before any work, so a wrong folder is refused at the start of a long
    run, not at its end. Only a Stage 2 selector run of this selector version
    is a valid reference.
    """
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("diagnostic_version") != selector.DIAGNOSTIC_VERSION:
        raise ValueError(f"{path} is not a Stage 2 selector run ({selector.DIAGNOSTIC_VERSION})")
    if manifest.get("selector_version") != physics.SELECTOR_VERSION:
        raise ValueError(f"{path} used selector {manifest.get('selector_version')!r}, not {physics.SELECTOR_VERSION!r}")
    with (path / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        # One row per profile, scenario and design; keep the gated design only.
        return {(row["profile"], row["scenario_id"]): row["chosen_id"] for row in csv.DictReader(stream) if row["design"] == DESIGN_NAME}


def compare_selector_choices(
    path: str | Path,
    stage2: dict[tuple[str, str], str],
    outcomes: Sequence[TaskOutcome],
    catalog_ids: Sequence[str],
) -> dict[str, object]:
    """Compare the physics top 1 of every validation outcome with the Stage 2 run's choice (from read_selector_choices).

    The selector is deterministic, so every compared choice must match.
    """
    compared = matches = 0
    mismatches = []
    for outcome in outcomes:
        key = (outcome.profile, outcome.scenario_id)
        if outcome.kind != KIND_VALIDATION or key not in stage2:
            continue
        compared += 1
        if catalog_ids[outcome.top[0]] == stage2[key]:
            matches += 1
        else:
            mismatches.append(f"{outcome.profile} {outcome.scenario_id}")
    return {"path": str(Path(path)), "compared": compared, "matches": matches, "mismatches": mismatches}


# ------------------------------------------------------------------ report
def _interval_text(stats: dict, digits: int = 3) -> str:
    """'mean (low to high)' for the report; 'n/a' where a value is missing."""
    fmt = stage1a._fmt
    if stats.get("low") is None:
        return fmt(stats.get("mean"), digits)
    return f"{fmt(stats['mean'], digits)} ({fmt(stats['low'], digits)} to {fmt(stats['high'], digits)})"


def _count_text(value) -> str:
    """A symbol count for the report, with thousands separators ('n/a' where it is missing)."""
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:,.0f}"


def render_report(summary: dict, manifest: dict) -> str:
    """report.md: the gate first, then the fast-check study, consistency, calibration, cost and notes."""
    fmt = stage1a._fmt
    gate = summary["gate"]
    lines = [
        "# Stage 3 diagnostic: fast evaluator",
        "",
        f"Diagnostic `{manifest['diagnostic_version']}`, fast evaluator `{manifest['fast_evaluator_version']}`, "
        f"selector `{manifest['selector_version']}` ({manifest['design']['name']})"
        + (" (**quick run: not for analysis**)" if manifest["quick"] else "")
        + ".",
        "",
        "Label runs: " + ", ".join(f"`{run['path']}` ({run['diagnostic_version']})" for run in manifest["label_runs"]) + ".",
        "",
        "- **Regret:** the best label minus the label of the chosen candidate (dB, lower is better). "
        "The label is the full evaluator's score; it is the achieved SNR of every choice.",
        "- **Added regret:** the fast choice's regret minus the full repeat's (the full evaluator on its own "
        "independent streams), same task and draw.",
        f"- **Draws:** {manifest['draws']} per scenario. Intervals are 95% t-intervals over scenarios.",
        "",
        "## Gate",
        "",
        f"For every profile and both tasks, the mean added regret over the validation families "
        f"({', '.join(gate['families'])}) must be at most {gate['threshold_db']:g} dB, with no invalid choice.",
        "",
        "| Profile | Task | Mean added regret (95% interval) | p95 | Max | Invalid | Pass |",
        "|---|---|---|---|---|---|---|",
    ]
    for profile, per_task in gate["per_profile"].items():
        for task, entry in per_task.items():
            added = summary["profiles"][profile]["tasks"].get(task, {}).get("added_regret_db", {})
            lines.append(
                f"| {profile} | {task} | {_interval_text(added)} | {fmt(added.get('p95'), 3)} | {fmt(added.get('max'), 3)} "
                f"| {entry['invalid_scenarios']} | {'yes' if entry['pass'] else 'no'} |"
            )
    lines += ["", f"**Stage 3 gate: {'PASS' if gate['stage_3_pass'] else 'FAIL'}.**", ""]

    # Both choices of every task.
    lines += [
        "## Fast and full choices",
        "",
        "Regret means are over scenarios (with intervals); p95 over all scenario-draw choices. "
        "`Flips`: how often a choice differs from the labels' own choice for the same task. "
        "`Optimism`: the winner's own fast score minus its label; this is why it is never reported as its SNR.",
        "",
        "| Profile | Task | Fast regret | Fast p95 | Full-repeat regret | Full p95 | Flips fast / full | Optimism (dB) | Tries fast / full |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        for task, stats in entry["tasks"].items():
            lines.append(
                f"| {profile} | {task} | {_interval_text(stats['fast_regret_db'])} | {fmt(stats['fast_regret_db']['p95'], 3)} "
                f"| {_interval_text(stats['full_regret_db'])} | {fmt(stats['full_regret_db']['p95'], 3)} "
                f"| {fmt(stats['fast_flip_rate'], 2)} / {fmt(stats['full_flip_rate'], 2)} "
                f"| {fmt(stats['winner_optimism_db']['mean'], 3)} | {fmt(stats['fast_evaluations'], 0)} / {fmt(stats['full_evaluations'], 0)} |"
            )
    lines.append("")

    # Consistency on the coarse grid.
    lines += [
        "## Consistency on the 81 coarse points",
        "",
        "Every search measures the coarse grid first. Rank correlation (Spearman) and top-5 overlap with the labels.",
        "",
        "| Profile | Spearman fast | Spearman full repeat | Top-5 overlap fast | Top-5 overlap full repeat |",
        "|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        search = entry["tasks"].get(TASK_SEARCH)
        if search is None:
            continue
        lines.append(
            f"| {profile} | {fmt(search['fast_coarse_spearman'], 3)} | {fmt(search['full_coarse_spearman'], 3)} "
            f"| {fmt(search['fast_coarse_top5_overlap'], 2)} | {fmt(search['full_coarse_top5_overlap'], 2)} |"
        )
    lines.append("")

    # The fast-check study.
    lines += [
        "## Does the fast check help?",
        "",
        "Physics top 1 against physics plus K fast checks (the K best predictions measured; `measured`: the best "
        "measurement wins; `combined`: the best of w x prediction + (1 - w) x measurement). Checks help only if the "
        "reduction against physics top 1 has a 95% interval above zero. Symbols: the acquisition plus K fast tries.",
        "",
        "| Profile | Method | Mean regret (95% interval) | p95 | Reduction vs top 1 (95% interval) | Helps | Symbols |",
        "|---|---|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        checks = entry["checks"]
        base = checks["physics"]
        lines.append(
            f"| {profile} | physics top 1 | {_interval_text(base['regret_db'])} | {fmt(base['regret_db']['p95'], 3)} | | | {base['symbols']:,} |"
        )
        for count, per_rule in checks["checks"].items():
            for rule, stats in per_rule.items():
                lines.append(
                    f"| {profile} | + {count} check{'s' if count != '1' else ''}, {rule} | {_interval_text(stats['regret_db'])} "
                    f"| {fmt(stats['regret_db']['p95'], 3)} | {_interval_text(stats['reduction_db'])} "
                    f"| {'yes' if stats['helps'] else 'no'} | {stats['symbols']:,} |"
                )
    lines.append("")
    for profile, entry in summary["profiles"].items():
        checks = entry["checks"]
        # The pre-registered verdict (plan section 9.1, item 2) is about the measured rule.
        if checks["one_check_is_as_good"]:
            measured = "K = 1 is as good; more fast checks do not help"
        else:
            measured = "more fast checks help (see the table)"
        text = f"- {profile}, measured rule (the pre-registered verdict): {measured}."
        # The combined rule too, so this line never hides a "yes" of the table above.
        helping = checks.get("combined_helps")
        if helping:
            # The largest mean reduction among the K that help (dB).
            largest = max(checks["checks"][count][RULE_COMBINED]["reduction_db"]["mean"] for count in helping)
            text += f" Combined rule: K = {', '.join(helping)} help (mean reduction at most {fmt(largest, 3)} dB)."
        elif helping is not None:
            text += " Combined rule: no K helps."
        lines.append(text)
    lines.append("")

    # The calibration of the combined choice.
    lines += [
        "## Calibration of the combined choice",
        "",
        f"{manifest['calibration']['count']} calibration scenarios (continuous family, seed {manifest['calibration']['seed']}), "
        "outside the validation families, labeled on their physics top 5. Error spreads within a scenario, against the label.",
        "",
        "| Profile | Scenarios | σ prediction (dB) | σ fast measurement (dB) | Weight on the prediction |",
        "|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        weights = entry["calibration"] or {}
        lines.append(
            f"| {profile} | {weights.get('scenarios', 0)} | {fmt(weights.get('sigma_prediction_db'), 3)} "
            f"| {fmt(weights.get('sigma_measurement_db'), 3)} | {fmt(weights.get('prediction_weight'), 2)} |"
        )
    lines.append("")

    # Cost.
    lines += [
        "## Symbols",
        "",
        "Per fast try: settle, FFE delay, training and measured symbols. Physics: the 17,600-symbol acquisition. "
        "A full-evaluator try: 100,000 symbols. Every method's final choice is verified the same way (not counted).",
        "",
        "| Profile | Physics | Physics + 1 check | Fast try | Fast search | Long search | Fast search / physics | Fast search / (physics + 1 check) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for profile, entry in summary["profiles"].items():
        symbols = entry["symbols"]
        lines.append(
            f"| {profile} | {symbols['physics']:,} | {symbols['physics_one_check']:,} | {symbols['fast_per_try']:,} "
            f"| {_count_text(symbols['fast_search'])} | {_count_text(symbols['full_search'])} "
            f"| {fmt(symbols['fast_search_over_physics'], 1)} | {fmt(symbols['fast_search_over_physics_one_check'], 1)} |"
        )
    lines.append("")

    # Idealizations and the optional selector check.
    lines += ["## Notes", ""]
    lines += [f"- {text}" for text in manifest["notes"]]
    check = summary.get("selector_check")
    if check is not None:
        lines.append(
            f"- Stage 2 selector check (`{check['path']}`): the physics top 1 equals the Stage 2 choice in "
            f"{check['matches']} of {check['compared']} compared profile-scenario pairs."
        )
    lines += [
        "",
        "Rows: `choices.csv` (one per profile, scenario, draw and task), `checks.csv` (the fast-check study), "
        "`calibration.csv`, `measurements.csv` (every measurement). Every number: `summary.json`.",
        "",
    ]
    return "\n".join(lines)


def build_manifest(
    runs: Sequence[selector.LabelRun],
    profiles: Sequence[str],
    draws: int,
    quick: bool,
    calibration: Sequence,
) -> dict[str, object]:
    """Versions, inputs and settings that define the run (also its checkpoint fingerprint)."""
    config = runs[0].config
    ls_settings = fast.FastSettings()
    nlms_settings = fast.FastSettings(trainer="nlms")
    return {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "fast_evaluator_version": fast.FAST_EVALUATOR_VERSION,
        "selector_version": physics.SELECTOR_VERSION,
        "benchmark_id": runs[0].manifest["benchmark_id"],
        "simulator_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "quick": quick,
        "profiles": list(profiles),
        "draws": draws,
        "label_runs": [
            {
                "path": str(run.path),
                "diagnostic_version": run.manifest["diagnostic_version"],
                "benchmark_id": run.manifest["benchmark_id"],
                "validation_scenarios": sum(1 for item in run.items if item.family in VALIDATION_FAMILIES),
            }
            for run in runs
        ],
        # The labels' evaluator (also the full repeat's) and the fast measurement.
        "label_config": asdict(config),
        "fast_settings": asdict(ls_settings),
        "nlms_settings": asdict(nlms_settings),
        "nlms_profiles": [name for name in NLMS_PROFILES if name in profiles],
        "settle_symbols": {name: fast.settle_symbols(RECEIVER_PROFILES[name], config) for name in profiles},
        "stream_lengths": {name: list(fast.stream_lengths(RECEIVER_PROFILES[name], config, ls_settings)) for name in profiles},
        "charged_symbols": {name: fast.charged_symbols(RECEIVER_PROFILES[name], config, ls_settings) for name in profiles},
        "full_symbols_per_try": config.adaptation_symbols + config.measurement_symbols,
        "stream_marker": fast.STREAM_MARKER,
        # The physics selector and what it hands to the fast check.
        "design": {"name": DESIGN_NAME, "settings": asdict(DESIGN)},
        "acquisition_symbols": physics.acquisition_symbols(DESIGN),
        "top_k": TOP_K,
        "check_counts": list(CHECK_COUNTS),
        "gate": {"threshold_db": GATE_ADDED_REGRET_DB, "tasks": list(GATED_TASKS), "families": list(VALIDATION_FAMILIES)},
        "calibration": {
            "family": "continuous",
            "count": len(calibration),
            "seed": CALIBRATION_SEED,
            "scenarios": [labels.scenario_metadata(item) for item in calibration],
        },
        "notes": [
            "Idealization: every clock lock uses the candidate's true pulse (as in the labels and the Stage 2 "
            "acquisition): no lock noise and no clock-recovery time.",
            "Settle: the evaluator's 256-symbol warm-up; the slowest CTLE pole (the shallowest shelf, about 17 UI) "
            "decays by about e^-15 in that time.",
            "The simulation's second warm-up, in front of its separate measurement stream, is not charged: "
            "hardware measures right after training.",
            "Fast measurements use new streams each, and drifting aggressors start at a random phase; the full "
            "repeat uses one new seed per draw, shared by its candidates, with the labels' start phase.",
        ],
    }


# -------------------------------------------------------------------- run
def run_fast_diagnostic(
    output_dir: str | Path,
    label_paths: Sequence[str | Path],
    profiles: Sequence[str] = tuple(RECEIVER_PROFILES),
    workers: int = 1,
    quick: bool = False,
    evaluate: Evaluate = evaluate_task,
    progress: Callable[[str], None] | None = print,
    resume: bool = False,
    selector_run: str | Path | None = None,
    draws: int | None = None,
    calibration_count: int | None = None,
) -> dict[str, object]:
    """Run the Stage 3 diagnostic and write its outputs. Returns the summary.

    Outputs: choices.csv, checks.csv, calibration.csv, measurements.csv,
    manifest.json, summary.json and report.md. Each finished task is also kept
    in '<output_dir>.checkpoint'; rerun with resume=True (--resume) after a
    stop. draws and calibration_count default to the frozen values (the
    quick values in quick mode); tests may pass smaller ones.
    """
    output_dir = Path(output_dir)
    # Fail before any work if the results could not be written.
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    profiles = tuple(profiles)
    if not profiles or len(set(profiles)) != len(profiles) or any(p not in RECEIVER_PROFILES for p in profiles):
        raise ValueError(f"profiles must be distinct names from {tuple(RECEIVER_PROFILES)}")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    # Draws and calibration size: the frozen values unless given.
    draws = (QUICK_DRAWS if quick else DRAWS) if draws is None else draws
    calibration_count = (QUICK_CALIBRATION_COUNT if quick else CALIBRATION_COUNT) if calibration_count is None else calibration_count
    for name, value in (("draws", draws), ("calibration_count", calibration_count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not label_paths:
        raise ValueError("at least one label run is needed")

    # Read every label run (this also rebuilds and checks its scenarios).
    runs = [selector.load_label_run(path) for path in label_paths]
    config = runs[0].config
    for run in runs:
        # Every run must be labeled for every profile, with one evaluator: the full one, with LS.
        missing = [name for name in profiles if name not in run.data.profiles]
        if missing:
            raise ValueError(f"{run.path} has no labels for {', '.join(missing)}")
        if run.config != config:
            raise ValueError(f"{run.path} was labeled with other evaluator settings than {runs[0].path}")
    if config.trainer != LABEL_TRAINER:
        raise ValueError(f"the labels must use the {LABEL_TRAINER!r} trainer (plan section 9.1), not {config.trainer!r}")
    # One scenario ID may appear in one run only.
    seen: dict[str, Path] = {}
    for run in runs:
        for item in run.items:
            if item.scenario_id in seen:
                raise ValueError(f"scenario {item.scenario_id} appears in {seen[item.scenario_id]} and {run.path}")
            seen[item.scenario_id] = run.path

    # Validation tasks: the validation families of every run (quick: the first scenario of each family).
    validation = []
    for number, run in enumerate(runs):
        kept: dict[str, int] = {}
        for index, item in enumerate(run.items):
            if item.family not in VALIDATION_FAMILIES:
                continue
            if quick and kept.get(item.family, 0) >= QUICK_SCENARIOS_PER_FAMILY:
                continue
            kept[item.family] = kept.get(item.family, 0) + 1
            validation.append((number, index))
    if not validation:
        raise ValueError("the label runs hold no scenario of the validation families")
    # The calibration family, outside the validation scenarios (its IDs must be new).
    calibration = calibration_scenarios(config, calibration_count)
    clashes = [item.scenario_id for item in calibration if item.scenario_id in seen]
    if clashes:
        raise ValueError(f"calibration scenario IDs already used by a label run: {', '.join(clashes)}")
    # The optional Stage 2 selector run: read (and checked) now, compared at the end.
    selector_choices = None if selector_run is None else read_selector_choices(selector_run)

    # Every task: (kind, profile, item, label run number, row), scenario-major, calibration last.
    tasks = []
    for number, index in validation:
        for profile in profiles:
            tasks.append((KIND_VALIDATION, profile, runs[number].items[index], number, index))
    for item in calibration:
        for profile in profiles:
            tasks.append((KIND_CALIBRATION, profile, item, None, None))

    # The catalog, its label order in every run, and the coarse grid.
    catalog = diag.stage1b_catalog(config.shelf_zero)
    catalog_ids = [candidate.candidate_id for candidate in catalog]
    orders = []
    for run in runs:
        column_of = {candidate_id: j for j, candidate_id in enumerate(run.data.candidate_ids)}
        orders.append(np.array([column_of[candidate_id] for candidate_id in catalog_ids]))
    coarse = coarse_columns(catalog)

    # The manifest plus the task list is the checkpoint's fingerprint.
    manifest = build_manifest(runs, profiles, draws, quick, calibration)
    keys = [f"{profile}_{item.scenario_id}" for _, profile, item, _, _ in tasks]
    checkpoint = Checkpoint.open(output_dir, diag.json_ready({"manifest": manifest, "tasks": keys}), resume)
    finished = checkpoint.load()

    def labels_of(number: int, index: int, profile: str) -> np.ndarray:
        """The labels of one validation scenario and profile, in catalog order (dB, -inf invalid)."""
        return runs[number].data.profiles[profile].scores[index][orders[number]]

    outcomes: dict[str, TaskOutcome] = {}
    start = time.perf_counter()
    done = 0

    def record(key: str, task: tuple, outcome: TaskOutcome) -> None:
        """Keep one outcome and print its progress line."""
        nonlocal done
        kind, profile, item, number, index = task
        # A damaged or foreign checkpoint would give another object or another task.
        if not isinstance(outcome, TaskOutcome) or (outcome.kind, outcome.profile, outcome.scenario_id) != (kind, profile, item.scenario_id):
            raise ValueError(f"{checkpoint.folder}: task {key!r} does not hold its own outcome")
        outcomes[key] = outcome
        done += 1
        if progress is None:
            return
        minutes = (time.perf_counter() - start) / 60
        if kind == KIND_CALIBRATION:
            progress(f"[{done}/{len(tasks)}] {profile} {item.scenario_id} (calibration) ({minutes:.1f} min)")
            return
        # The mean added regret of this scenario's two gated tasks.
        rows, _ = validation_rows(outcome, item, labels_of(number, index, profile), catalog, coarse, 1, 1)
        text = ", ".join(
            f"{task} {stage1a._fmt(mean_interval(scenario_means([row for row in rows if row['task'] == task], 'added_regret_db'))['mean'], 3)}"
            for task in GATED_TASKS
        )
        progress(f"[{done}/{len(tasks)}] {profile} {item.scenario_id}: added regret {text} dB ({minutes:.1f} min)")

    # Outcomes finished by an earlier, stopped run first; then the rest.
    pending = []
    for key, task in zip(keys, tasks):
        if key in finished:
            record(key, task, finished.pop(key))
        else:
            pending.append((key, task))
    # Every checkpoint file must belong to one of this run's tasks.
    if finished:
        raise ValueError(f"{checkpoint.folder} holds unknown tasks: {', '.join(sorted(finished))}")

    def finish(key: str, task: tuple, outcome: TaskOutcome) -> None:
        """Keep a new outcome in the checkpoint, then record it."""
        checkpoint.save(key, outcome)
        record(key, task, outcome)

    def arguments(task: tuple) -> tuple:
        """The worker's arguments for one task."""
        kind, profile, item, _, _ = task
        return (kind, profile, item.scenario, item.scenario_id, config, draws)

    if workers == 1:
        # In-process: simplest to debug, and what the tests use.
        for key, task in pending:
            finish(key, task, evaluate(*arguments(task)))
    elif pending:
        # Worker processes; results are matched to their task, so completion order does not matter.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluate, *arguments(task)): (key, task) for key, task in pending}
            for future in as_completed(futures):
                key, task = futures[future]
                finish(key, task, future.result())

    # Rows in task order (never completion order), so a resumed run writes the same bytes.
    choice_rows: list[dict] = []
    measurement_rows: list[dict] = []
    calibration_table: list[dict] = []
    for key, (kind, profile, item, number, index) in zip(keys, tasks):
        outcome = outcomes[key]
        if kind == KIND_CALIBRATION:
            calibration_table += calibration_rows(outcome, catalog_ids)
            continue
        rows, measured = validation_rows(
            outcome, item, labels_of(number, index, profile), catalog, coarse,
            manifest["charged_symbols"][profile], manifest["full_symbols_per_try"],
        )
        choice_rows += rows
        measurement_rows += measured
    # The combined choice's weights, per profile, from the calibration outcomes only.
    weights = {
        profile: calibration_weights([outcomes[key] for key, task in zip(keys, tasks) if task[0] == KIND_CALIBRATION and task[1] == profile])
        for profile in profiles
    }
    check_table: list[dict] = []
    for key, (kind, profile, item, number, index) in zip(keys, tasks):
        if kind == KIND_VALIDATION:
            check_table += check_rows(
                outcomes[key], item, labels_of(number, index, profile), catalog_ids,
                weights[profile]["prediction_weight"], manifest["acquisition_symbols"], manifest["charged_symbols"][profile],
            )

    summary = summarize(choice_rows, check_table, weights, profiles, manifest)
    # The optional check against the Stage 2 selector run.
    summary["selector_check"] = None
    if selector_choices is not None:
        summary["selector_check"] = compare_selector_choices(selector_run, selector_choices, list(outcomes.values()), catalog_ids)
    # Worker time per task, to plan later runs.
    summary["task_seconds"] = stage1a.describe([outcome.seconds for outcome in outcomes.values()])

    # Write the outputs.
    output_dir.mkdir(parents=True, exist_ok=False)
    diag.write_csv(output_dir / "choices.csv", CHOICE_FIELDS, choice_rows)
    diag.write_csv(output_dir / "checks.csv", CHECK_FIELDS, check_table)
    diag.write_csv(output_dir / "calibration.csv", CALIBRATION_FIELDS, calibration_table)
    diag.write_csv(output_dir / "measurements.csv", MEASUREMENT_FIELDS, measurement_rows)
    written_manifest = dict(manifest, selector_check_run=None if selector_run is None else str(selector_run))
    diag.write_json(output_dir / "manifest.json", diag.json_ready(written_manifest))
    diag.write_json(output_dir / "summary.json", diag.json_ready(summary))
    with (output_dir / "report.md").open("x", encoding="utf-8") as stream:
        # json_ready turns NaN and infinity into None, which the report prints as "n/a".
        stream.write(render_report(diag.json_ready(summary), written_manifest))
    # The outputs are complete, so the checkpoint is no longer needed.
    checkpoint.remove()
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Stage 3 diagnostic: the fast evaluator against full-evaluator labels.")
    parser.add_argument("--labels", type=Path, nargs="+", required=True, help="label run folders (Stage 1b diagnostic, Stage 2 labels)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"new output directory, must not exist (required for a full run; default {DEFAULT_QUICK_OUTPUT} with --quick)",
    )
    parser.add_argument(
        "--profiles",
        type=lambda text: diag.parse_names(text.upper(), tuple(RECEIVER_PROFILES), "profiles"),
        default=None,
        help="comma-separated receiver profiles (default P1,P2,P3,P4; P1,P4 with --quick)",
    )
    parser.add_argument("--check-selector", type=Path, default=None, help="Stage 2 selector run: check that the physics top 1 matches it")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="worker processes (default: CPU count minus one)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue a stopped run of the same command from its '<output>.checkpoint' folder",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"{QUICK_SCENARIOS_PER_FAMILY} scenario per family, profiles {','.join(QUICK_PROFILES)}, {QUICK_DRAWS} draw; not for analysis",
    )
    args = parser.parse_args(argv)
    # A full run must name its folder, so its results never land in data/ by accident.
    if args.output is None and not args.quick:
        parser.error("--output is required (a new folder, for example in your scratch space)")
    output = args.output or DEFAULT_QUICK_OUTPUT
    # Profiles: as given, else P1 and P4 in quick mode, else all four.
    profiles = args.profiles or (QUICK_PROFILES if args.quick else tuple(RECEIVER_PROFILES))
    print(f"fast diagnostic: {len(args.labels)} label runs, profiles {','.join(profiles)}, {args.workers} workers -> {output}", flush=True)
    summary = run_fast_diagnostic(
        output,
        args.labels,
        profiles=profiles,
        workers=args.workers,
        quick=args.quick,
        progress=lambda line: print(line, flush=True),
        resume=args.resume,
        selector_run=args.check_selector,
    )
    # Short console summary: the gate per profile and task; the full tables are in report.md.
    gate = summary["gate"]
    for profile, per_task in gate["per_profile"].items():
        text = ", ".join(
            f"{task} {stage1a._fmt(entry['mean_added_regret_db'], 3)} dB -> {'pass' if entry['pass'] else 'fail'}"
            for task, entry in per_task.items()
        )
        print(f"{profile}: added regret {text}")
    print(f"Stage 3 gate: {'PASS' if gate['stage_3_pass'] else 'FAIL'}. Report: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
