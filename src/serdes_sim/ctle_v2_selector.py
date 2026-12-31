"""Stage 2 diagnostic: the physics selector against the full evaluator's labels.

This is the Stage 2 exit gate of docs/design_doc/ML_EQUALIZER_V2_PLAN.md
(section 9): "Mean top-1 regret <= 0.1 dB on validation families; split
conditioning reported".

Inputs are label runs: output folders of the Stage 1b diagnostic
(ctle_v2b_diagnostic: base, extended and stress families) and of the Stage 2
validation labels (ctle_v2_validation_labels: continuous and stress-drift).
For every scenario of those runs:

1. the scenario is rebuilt by the code that declared it, and checked against
   its manifest entry;
2. the reference acquisition is simulated (ctle_physics_v2), once per clock
   rule (P1-P3 lock with Mueller-Muller, P4 with bang-bang);
3. the selector predicts all 1715 candidates for every profile, and picks the
   best prediction;
4. optionally, the oracle figure of merit (the scenario's true pulses and
   noise) does the same, to separate model error from estimation error.

Two selector designs are compared:

* four-setting (the Stage 2 design): references A, A/2, B and C;
* three-setting (the plan's section 5.2): references A, A/2 and B.

Each choice is scored with the labels: its regret is the best label minus the
label of the chosen candidate (dB). Baselines from the same labels: the
reference CTLE, coarse-to-fine (replayed on the labels), and a lookup table
with one CTLE per channel loss, chosen on the Stage 1b extended family (needs
the Stage 1b run among the inputs).

Gate (fixed before the run): every profile's mean regret of the four-setting
design over the validation families (extended, continuous, stress-drift) is
at most 0.1 dB. The base and stress families are reported too; most of their
crosstalk scenarios have aggressors at a fixed phase, where the best label
exploits that phase (the Stage 1b finding), which a physics model of
averaged crosstalk cannot see.

Usage (the output directory must not exist yet):

    python -m serdes_sim.ctle_v2_selector --labels data/ml_equalizer/v2-stage1b-diagnostic \
        data/ml_equalizer/v2-stage2-labels --output <new folder>

Each finished scenario is kept in '<output>.checkpoint'. If the run stops,
repeat the same command with --resume to evaluate only the scenarios still
missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import scipy
from scipy.stats import spearmanr

from . import __version__
from . import ctle_physics_v2 as physics
from . import ctle_v2_analysis as stage1a_analysis
from . import ctle_v2_diagnostic as stage1a
from . import ctle_v2_validation_labels as labels
from . import ctle_v2b_diagnostic as diag
from .ctle_v2_checkpoint import Checkpoint
from .ctle_benchmark_v2 import (
    RECEIVER_PROFILES,
    CandidateEvaluationV2,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
    coarse_to_fine_search_v2,
)

# Version of this diagnostic's metrics and gate.
DIAGNOSTIC_VERSION = "v2-stage2-selector-diagnostic-v1"

# Default quick output (a full run needs --output, so it never lands in data/ by accident).
DEFAULT_QUICK_OUTPUT = Path("data/ml_equalizer/v2-stage2-selector-quick")

# The gate: mean top-1 regret at most this many dB, per profile, on the validation families.
GATE_REGRET_DB = 0.1
GATE_DESIGN = "four-setting"
VALIDATION_FAMILIES = ("extended", "continuous", "stress-drift")
# Families reported with the fixed-phase caveat (see the module docstring).
CAVEAT_FAMILIES = ("base", "stress")
# Report order of every family.
FAMILY_ORDER = ("base", "extended", "stress", "continuous", "stress-drift")

# The two selector designs.
DESIGNS = {
    "four-setting": physics.SelectorSettings(),
    "three-setting": physics.SelectorSettings(noise_reference_ids=(physics.REFERENCE_B_ID,)),
}

# "Physics plus a few measurements": the best label among the top-K predictions.
TOP_K = 5

# Regret thresholds counted in the report (dB): the plan's p95 bar and its failure bar.
REGRET_COUNT_DB = (0.2, 0.5)

# The label runs this diagnostic can read.
LABEL_VERSIONS = (diag.DIAGNOSTIC_VERSION, labels.DIAGNOSTIC_VERSION)

# Quick mode: a few scenarios per family and two profiles, to check the command.
QUICK_SCENARIOS_PER_FAMILY = 1
QUICK_PROFILES = ("P1", "P4")

# Columns of predictions.csv: one row per label run, profile, scenario and design.
PREDICTION_FIELDS = (
    "profile",
    "scenario_id",
    "family",
    "variant",
    "aggressors",
    "loss_db",
    "design",
    "chosen_id",
    "label_best_id",
    "label_best_db",
    "label_chosen_db",
    "predicted_chosen_db",
    "regret_db",
    "top_k_regret_db",
    "spearman",
    "mean_bias_db",
    "lock_error_ui",
    "rlm_estimate",
    "rlm_true",
    "condition_number",
    "relative_residual",
    "input_variance",
    "crosstalk_variance",
    "hf_variance",
    "post_variance",
    "tx_variance",
    "true_input_variance",
    "true_hf_variance",
    "true_post_variance",
    "true_tx_variance",
    "transfer_misfit_b",
    "transfer_misfit_c",
    "acquisition_symbols",
    "oracle_regret_db",
    "oracle_mean_bias_db",
    "reference_regret_db",
    "coarse_to_fine_regret_db",
    "coarse_to_fine_evaluations",
    "loss_table_regret_db",
)


# ------------------------------------------------------------- label runs
@dataclass(frozen=True, eq=False)
class LabelRun:
    """One label run: its rebuilt scenarios, in manifest order, and its label matrices."""

    path: Path  # the run's folder
    manifest: dict  # its manifest.json
    config: CtleBenchmarkV2Config  # the evaluator settings of the labels
    items: tuple  # rebuilt scenarios (Stage1bScenario or LabelScenario), in manifest order
    data: stage1a_analysis.DiagnosticRun  # label matrices (candidates in ID order)


def _json_round_trip(value):
    """The value as it reads back from manifest.json (tuples become lists, NaN becomes None)."""
    return json.loads(json.dumps(diag.json_ready(value), sort_keys=True))


def rebuild_scenarios(manifest: dict) -> tuple[CtleBenchmarkV2Config, tuple]:
    """The evaluator config and the scenarios of a label run, rebuilt by the code that declared them.

    Every rebuilt scenario's metadata must equal its manifest entry, so the
    selector simulates exactly the labeled scenarios.
    """
    version = manifest.get("diagnostic_version")
    if version not in LABEL_VERSIONS:
        raise ValueError(f"diagnostic {version!r} is not a label run this tool reads ({', '.join(LABEL_VERSIONS)})")
    # The labels' evaluator settings, as written by asdict.
    config = CtleBenchmarkV2Config(**manifest["evaluator_config"])
    if version == diag.DIAGNOSTIC_VERSION:
        # Stage 1b: its 72 declared scenarios, and its metadata writer.
        declared = diag.diagnostic_scenarios(config)
        metadata = diag.scenario_metadata
    else:
        # Stage 2 labels: the families, count and seed of the run.
        sampling = manifest["sampling"]
        declared = labels.label_scenarios(config, tuple(sampling["families"]), int(sampling["count"]), int(sampling["seed"]))
        metadata = labels.scenario_metadata
    by_id = {item.scenario_id: item for item in declared}
    items = []
    for entry in manifest["scenarios"]:
        item = by_id.get(entry["scenario_id"])
        # The run may hold a subset (quick mode), but never an unknown scenario.
        if item is None:
            raise ValueError(f"scenario {entry['scenario_id']} is not declared by {version}")
        if _json_round_trip(metadata(item)) != _json_round_trip(entry):
            raise ValueError(f"scenario {entry['scenario_id']} does not match its manifest entry")
        items.append(item)
    return config, tuple(items)


def load_label_run(path: str | Path) -> LabelRun:
    """Read one label run: manifest, rebuilt scenarios and candidate scores."""
    path = Path(path)
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no manifest.json in {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config, items = rebuild_scenarios(manifest)
    # The score matrices of every profile (the Stage 1a loader reads both layouts).
    data = stage1a_analysis.load_run(path)
    catalog_ids = tuple(candidate.candidate_id for candidate in diag.stage1b_catalog(config.shelf_zero))
    if set(data.candidate_ids) != set(catalog_ids):
        raise ValueError(f"{path}: the candidates are not the 1715-candidate Stage 1b catalog")
    return LabelRun(path=path, manifest=manifest, config=config, items=items, data=data)


def aggressor_kind(scenario: CtleScenarioV2) -> str:
    """"none", "fixed" (aggressors at a fixed phase) or "drifting" (aggressor clock offset)."""
    if scenario.crosstalk is None:
        return "none"
    return "fixed" if scenario.crosstalk.frequency_offset_ppm == 0 else "drifting"


# ---------------------------------------------------------- per scenario
@dataclass(frozen=True, eq=False)
class ProfileOutcome:
    """Selector (per design) and oracle predictions for one profile in one scenario."""

    predictions: dict  # design name -> physics.SelectorPrediction
    oracle_db: np.ndarray | None = field(repr=False)  # oracle figure of merit per candidate (catalog order)


@dataclass(frozen=True, eq=False)
class ScenarioOutcome:
    """Everything the worker computes for one scenario."""

    scenario_id: str
    profiles: dict  # profile name -> ProfileOutcome
    seconds: float  # worker time


def evaluate_scenario(
    scenario: CtleScenarioV2,
    scenario_id: str,
    config: CtleBenchmarkV2Config,
    profiles: Sequence[str],
    designs: dict,
    with_oracle: bool,
) -> ScenarioOutcome:
    """Run every design (and the oracle) for every profile of one scenario. Runs in a worker process."""
    start = time.perf_counter()
    catalog = diag.stage1b_catalog(config.shelf_zero)
    by_id = {candidate.candidate_id: candidate for candidate in catalog}
    # The evaluator only prepares the scenario and lends its signal helpers; its profile does not matter.
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES[profiles[0]], config)
    prepared = evaluator.prepare(scenario)
    # The catalog model of every design (cached per process).
    models = {name: physics.build_catalog_model(catalog, config, settings) for name, settings in designs.items()}
    outcomes = {}
    # One acquisition (and one oracle) per clock rule, shared by the profiles with that rule.
    rules = sorted({RECEIVER_PROFILES[name].timing for name in profiles})
    for rule in rules:
        acquisitions = {
            name: physics.simulate_acquisition(evaluator, prepared, by_id, rule, settings)
            for name, settings in designs.items()
        }
        oracle = physics.oracle_inputs(evaluator, prepared, catalog, rule) if with_oracle else None
        for profile_name in profiles:
            profile = RECEIVER_PROFILES[profile_name]
            if profile.timing != rule:
                continue
            predictions = {
                name: physics.run_selector(acquisitions[name], models[name], profile, config, settings)
                for name, settings in designs.items()
            }
            oracle_db = None if oracle is None else physics.oracle_prediction(oracle, profile, config)
            outcomes[profile_name] = ProfileOutcome(predictions, oracle_db)
    return ScenarioOutcome(scenario_id, outcomes, time.perf_counter() - start)


# Signature of the per-scenario function; tests pass a fake one.
Evaluate = Callable[[CtleScenarioV2, str, CtleBenchmarkV2Config, Sequence[str], dict, bool], ScenarioOutcome]


# --------------------------------------------------------------- metrics
def replay_coarse_to_fine(scores: np.ndarray, catalog) -> tuple[int, int]:
    """Coarse-to-fine replayed on stored labels: (chosen column, evaluations).

    scores are in catalog order; an invalid label (-inf) is an invalid evaluation.
    """

    def stored(candidate) -> CandidateEvaluationV2:
        """The label of one candidate as an evaluation result."""
        # The stored label (dB) of this candidate; -inf marks an invalid measurement.
        value = float(scores[index_of[candidate.candidate_id]])
        valid = bool(np.isfinite(value))
        # Only the score and the valid flag matter to the search; the rest are placeholders.
        return CandidateEvaluationV2(
            candidate_id=candidate.candidate_id,
            per_eye_snr_db=(value, value, value) if valid else (float("nan"),) * 3,
            minimum_eye_snr_db=value if valid else float("-inf"),
            training_mse=0.0,
            sampling_offset_ui=0.0,
            timing_locked=True,
            decision_errors=0,
            measured_symbols=0,
            valid=valid,
        )

    # Column of every candidate in `scores` (catalog order).
    index_of = {candidate.candidate_id: k for k, candidate in enumerate(catalog)}
    # The benchmark's own search, with stored labels in place of measurements.
    result = coarse_to_fine_search_v2(stored, tuple(catalog))
    # Its choice as a column, and how many candidates it measured.
    return index_of[result.best.candidate_id], len(result.evaluations)


def loss_table(
    run: LabelRun, profile: str, catalog_order: np.ndarray
) -> list[tuple[float, str, np.ndarray]]:
    """The extended family of a Stage 1b run, per scenario: (loss, scenario ID, scores in catalog order).

    The loss lookup table is built from these rows (one CTLE per loss, best mean score).
    """
    rows = []
    for i, item in enumerate(run.items):
        # Only the extended family (drifting aggressors, every Stage 1b term) builds the table.
        if item.family == "extended":
            # The labels of this scenario, moved from ID order to catalog order.
            scores = run.data.profiles[profile].scores[i][catalog_order]
            rows.append((item.scenario.loss_db, item.scenario_id, scores))
    return rows


def table_choice(table: list[tuple[float, str, np.ndarray]], loss_db: float, scenario_id: str) -> int | None:
    """Column chosen by the loss lookup table for one scenario, leaving the scenario itself out.

    The table entry is the candidate with the best mean label over the table
    rows at the loss nearest to the scenario's loss.
    """
    # Table rows other than the scenario itself (leave-one-out).
    others = [(loss, scores) for loss, other_id, scores in table if other_id != scenario_id]
    if not others:
        return None
    losses = np.array([loss for loss, _ in others])
    # The nearest table loss (the first one on a tie), then all rows at that loss.
    nearest = losses[np.argmin(np.abs(losses - loss_db))]
    members = np.array([scores for loss, scores in others if loss == nearest])
    # The column with the best mean label over those rows (the Stage 1b analysis rule).
    return stage1a_analysis.best_constant_column(members)


def true_variances(scenario: CtleScenarioV2) -> dict[str, float]:
    """The scenario's noise variances in the units of the selector's split (for comparison).

    Crosstalk has no true value in these units (the split fits a flat-coupled
    aggressor), so it is left out.
    """
    transmitter = scenario.transmitter
    # Input and HF-stage noise before their shaping, post-CTLE noise, and TX noise per symbol.
    return {
        "input": scenario.sigma_in**2,
        "hf": scenario.sigma_hf**2,
        "post": scenario.sigma_post**2,
        "tx": 0.0 if transmitter is None else float(transmitter.noise_sigma**2),
    }


def _regret(best: float, value: float) -> float:
    """best - value in dB; +inf when the chosen candidate's label is invalid."""
    return float(best - value) if np.isfinite(value) else float("inf")


def scenario_rows(
    run: LabelRun,
    index: int,
    profile: str,
    outcome: ProfileOutcome,
    catalog,
    catalog_order: np.ndarray,
    table: list | None,
) -> list[dict[str, object]]:
    """predictions.csv rows of one scenario and profile: one per design."""
    item = run.items[index]
    scenario = item.scenario
    data = run.data.profiles[profile]
    # Labels (dB) and the labels' lock offsets (UI), moved from ID order to catalog order.
    scores = data.scores[index][catalog_order]
    label_offsets = data.sampling_offset_ui[index][catalog_order]
    # Valid labels; invalid ones are -inf.
    finite = np.isfinite(scores)
    # The best label: what a search of the whole catalog would find.
    best_column = int(np.argmax(scores))
    best = float(scores[best_column])
    reference_column = [candidate.candidate_id for candidate in catalog].index(physics.REFERENCE_A_ID)
    # Baselines (the same for every design): coarse-to-fine and the loss lookup table.
    ctf_column, ctf_evaluations = replay_coarse_to_fine(scores, catalog)
    table_column = None if table is None else table_choice(table, scenario.loss_db, item.scenario_id)
    # The oracle's choice and bias, when it was computed.
    oracle_regret = oracle_bias = float("nan")
    if outcome.oracle_db is not None:
        oracle_regret = _regret(best, scores[int(np.argmax(outcome.oracle_db))])
        oracle_bias = float(np.mean(outcome.oracle_db[finite] - scores[finite]))
    truth = true_variances(scenario)
    transmitter = scenario.transmitter
    rows = []
    for design, prediction in outcome.predictions.items():
        predicted = prediction.predicted_db
        chosen = prediction.chosen_index
        # The top-K predictions, best first, and the best label among them.
        top = np.argsort(-predicted, kind="stable")[:TOP_K]
        top_best = float(np.max(scores[top]))
        # Candidates with both a valid label and a finite prediction.
        usable = finite & np.isfinite(predicted)
        # Rank agreement of the predictions with the labels (needs three points at least).
        rho = float("nan")
        if usable.sum() > 2:
            rho, _ = spearmanr(predicted[usable], scores[usable])
            rho = float(rho)
        split = prediction.noise
        # One row: the choice, its regret, the model diagnostics and the baselines.
        rows.append(
            {
                "profile": profile,
                "scenario_id": item.scenario_id,
                "family": item.family,
                "variant": item.variant,
                "aggressors": aggressor_kind(scenario),
                "loss_db": scenario.loss_db,
                "design": design,
                "chosen_id": prediction.chosen_id,
                "label_best_id": catalog[best_column].candidate_id,
                "label_best_db": best,
                "label_chosen_db": float(scores[chosen]),
                "predicted_chosen_db": float(predicted[chosen]),
                "regret_db": _regret(best, scores[chosen]),
                "top_k_regret_db": _regret(best, top_best),
                "spearman": rho,
                "mean_bias_db": float(np.mean(predicted[usable] - scores[usable])),
                "lock_error_ui": float(np.mean(np.abs(prediction.sampling_offset_ui[finite] - label_offsets[finite]))),
                "rlm_estimate": prediction.rlm,
                "rlm_true": 1.0 if transmitter is None else transmitter.rlm,
                "condition_number": split.condition_number,
                "relative_residual": split.relative_residual,
                "input_variance": split.variance("input"),
                "crosstalk_variance": split.variance("crosstalk"),
                "hf_variance": split.variance("hf"),
                "post_variance": split.variance("post"),
                "tx_variance": split.variance("tx"),
                "true_input_variance": truth["input"],
                "true_hf_variance": truth["hf"],
                "true_post_variance": truth["post"],
                "true_tx_variance": truth["tx"],
                "transfer_misfit_b": prediction.transfer_misfit.get(physics.SETTING_B, float("nan")),
                "transfer_misfit_c": prediction.transfer_misfit.get(physics.SETTING_C, float("nan")),
                "acquisition_symbols": prediction.acquisition_symbols,
                "oracle_regret_db": oracle_regret,
                "oracle_mean_bias_db": oracle_bias,
                "reference_regret_db": _regret(best, scores[reference_column]),
                "coarse_to_fine_regret_db": _regret(best, scores[ctf_column]),
                "coarse_to_fine_evaluations": ctf_evaluations,
                "loss_table_regret_db": float("nan") if table_column is None else _regret(best, scores[table_column]),
            }
        )
    return rows


def _stats(rows: Sequence[dict], key: str) -> dict[str, object]:
    """describe() of one column over some rows (count, mean, median, p95, min, max of the finite values)."""
    return stage1a.describe([row[key] for row in rows])


def _group_summary(members: Sequence[dict]) -> dict[str, object]:
    """Statistics of one group of predictions.csv rows (one profile, design and family)."""
    regrets = np.array([row["regret_db"] for row in members], dtype=float)
    # RLM estimation error of every row (estimate minus truth).
    rlm_errors = [row["rlm_estimate"] - row["rlm_true"] for row in members]
    return {
        "scenarios": len(members),
        # The gate metric: top-1 regret, and how many scenarios miss the plan's bars.
        "regret_db": _stats(members, "regret_db"),
        "regret_above_db": {f"{limit:g}": int(np.sum(regrets > limit)) for limit in REGRET_COUNT_DB},
        # Physics plus a few measurements.
        "top_k_regret_db": _stats(members, "top_k_regret_db"),
        # How well the predictions follow the labels.
        "spearman": _stats(members, "spearman"),
        "mean_bias_db": _stats(members, "mean_bias_db"),
        "lock_error_ui": _stats(members, "lock_error_ui"),
        # Conditioning of the noise split, and how well its shapes fit the residuals.
        "condition_number": _stats(members, "condition_number"),
        "relative_residual": _stats(members, "relative_residual"),
        "rlm_error": stage1a.describe(rlm_errors),
        # The same figure of merit with the true inputs, and the baselines.
        "oracle_regret_db": _stats(members, "oracle_regret_db"),
        "reference_regret_db": _stats(members, "reference_regret_db"),
        "coarse_to_fine_regret_db": _stats(members, "coarse_to_fine_regret_db"),
        "coarse_to_fine_evaluations": _stats(members, "coarse_to_fine_evaluations"),
        "loss_table_regret_db": _stats(members, "loss_table_regret_db"),
        # The acquisition length is the same for every row of one design.
        "acquisition_symbols": int(members[0]["acquisition_symbols"]),
    }


def summarize(rows: Sequence[dict], profiles: Sequence[str], designs: Sequence[str]) -> dict[str, object]:
    """Per profile, design and family: regret statistics, baselines, model diagnostics; then the gate."""
    # The families present, in report order.
    families = [family for family in FAMILY_ORDER if any(row["family"] == family for row in rows)]
    summary: dict[str, object] = {"profiles": {}, "families": families}
    for profile in profiles:
        per_design = {}
        for design in designs:
            # This profile's and design's rows.
            mine = [row for row in rows if row["profile"] == profile and row["design"] == design]
            # One group per family, plus "validation": the validation families together.
            groups = {family: [row for row in mine if row["family"] == family] for family in families}
            groups["validation"] = [row for row in mine if row["family"] in VALIDATION_FAMILIES]
            # Statistics of every non-empty group.
            per_design[design] = {name: _group_summary(members) for name, members in groups.items() if members}
        summary["profiles"][profile] = per_design
    # The gate: the gate design's mean regret on the validation families, per profile.
    gate = {}
    for profile in profiles:
        validation = summary["profiles"][profile].get(GATE_DESIGN, {}).get("validation")
        mean = None if validation is None else validation["regret_db"]["mean"]
        # describe() leaves out non-finite values; an infinite regret (the chosen
        # candidate's label is invalid) must fail the gate instead of vanishing.
        invalid_choices = 0 if validation is None else validation["regret_db"]["non_finite"]
        passed = mean is not None and mean <= GATE_REGRET_DB and invalid_choices == 0
        gate[profile] = {"mean_regret_db": mean, "invalid_choices": invalid_choices, "pass": passed}
    # Stage 2 passes only if every profile passes.
    summary["gate"] = {
        "design": GATE_DESIGN,
        "families": list(VALIDATION_FAMILIES),
        "threshold_db": GATE_REGRET_DB,
        "per_profile": gate,
        "stage_2_pass": bool(gate) and all(value["pass"] for value in gate.values()),
    }
    return summary


# ---------------------------------------------------------------- report
def render_report(summary: dict, manifest: dict) -> str:
    """report.md: the gate, then regret and diagnostics per profile, design and family."""
    fmt = stage1a._fmt
    gate = summary["gate"]
    lines = [
        "# Stage 2 diagnostic: physics selector",
        "",
        f"Diagnostic `{manifest['diagnostic_version']}`, selector `{manifest['selector_version']}`"
        + (" (**quick run: not for analysis**)" if manifest["quick"] else "")
        + ".",
        "",
        "Label runs: " + ", ".join(f"`{run['path']}` ({run['diagnostic_version']})" for run in manifest["label_runs"]) + ".",
        "",
        "Regret: best label minus the label of the chosen candidate, in dB (lower is better).",
        "",
        "## Gate",
        "",
        f"Mean regret of the `{gate['design']}` design over the validation families "
        f"({', '.join(gate['families'])}) must be at most {gate['threshold_db']:g} dB for every profile, "
        "and no choice may have an invalid label.",
        "",
        "| Profile | Mean regret (dB) | Invalid choices | Pass |",
        "|---|---|---|---|",
    ]
    # One gate row per profile.
    for profile, value in gate["per_profile"].items():
        lines.append(
            f"| {profile} | {fmt(value['mean_regret_db'], 3)} | {value['invalid_choices']} "
            f"| {'yes' if value['pass'] else 'no'} |"
        )
    lines += ["", f"**Stage 2 gate: {'PASS' if gate['stage_2_pass'] else 'FAIL'}.**", ""]
    # What the columns of the tables below mean.
    lines += [
        "## Results per profile",
        "",
        "- **Regret** of each design: mean, 95th percentile, maximum, and scenarios above 0.2 dB. "
        "`Top-5` is the best label among the five best predictions (physics plus five measurements). "
        "`Oracle` is the same figure of merit with the true pulses and noise.",
        "- **Baselines** (the same for both designs): `Reference` (ctle-S0-L2-M2-H2), `C2F` (coarse-to-fine, "
        "replayed on the labels) and `Loss table` (one CTLE per loss from the Stage 1b extended family, leave-one-out).",
        "- **Model diagnostics**: rank correlation and mean bias of the predictions against the labels, lock error, "
        "the noise split's condition number and fit residual, and the RLM estimation error.",
        "",
    ]
    for profile, designs in summary["profiles"].items():
        lines += [f"### {profile}", ""]
        # 1) Regret of every design and family.
        lines += [
            "| Design | Family | Scenarios | Mean | p95 | Max | > 0.2 dB | Top-5 mean | Oracle mean |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for design, families in designs.items():
            for family, row in families.items():
                regret = row["regret_db"]
                lines.append(
                    f"| {design} | {family} | {row['scenarios']} | {fmt(regret['mean'], 3)} | {fmt(regret['p95'], 3)} "
                    f"| {fmt(regret['max'], 3)} | {row['regret_above_db']['0.2']} "
                    f"| {fmt(row['top_k_regret_db']['mean'], 3)} | {fmt(row['oracle_regret_db']['mean'], 3)} |"
                )
        # 2) Baselines, from the gate design's rows (they do not depend on the design).
        lines += [
            "",
            "| Family | Reference | C2F | C2F evaluations | Loss table |",
            "|---|---|---|---|---|",
        ]
        for family, row in designs.get(GATE_DESIGN, {}).items():
            lines.append(
                f"| {family} | {fmt(row['reference_regret_db']['mean'], 3)} | {fmt(row['coarse_to_fine_regret_db']['mean'], 3)} "
                f"| {fmt(row['coarse_to_fine_evaluations']['mean'], 0)} | {fmt(row['loss_table_regret_db']['mean'], 3)} |"
            )
        # 3) Model diagnostics of every design and family.
        lines += [
            "",
            "| Design | Family | Spearman | Bias (dB) | Lock error (UI) | Condition median / max | Residual median | RLM error mean |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for design, families in designs.items():
            for family, row in families.items():
                condition = row["condition_number"]
                lines.append(
                    f"| {design} | {family} | {fmt(row['spearman']['mean'], 3)} | {fmt(row['mean_bias_db']['mean'], 2)} "
                    f"| {fmt(row['lock_error_ui']['mean'], 4)} | {fmt(condition['median'], 0)} / {fmt(condition['max'], 0)} "
                    f"| {fmt(row['relative_residual']['median'], 3)} | {fmt(row['rlm_error']['mean'], 4)} |"
                )
        lines.append("")
    # Acquisition cost of each design, against coarse-to-fine.
    lines += [
        "## Acquisition cost",
        "",
        "Symbols the receiver spends before it chooses (the final verification is the same for every method).",
        "",
        "| Method | Symbols |",
        "|---|---|",
    ]
    # The physics designs record a fixed acquisition; coarse-to-fine measures each of its evaluations.
    for design, symbols in manifest["acquisition_symbols"].items():
        lines.append(f"| physics, {design} | {symbols:,} |")
    lines.append(
        f"| coarse-to-fine | about {manifest['coarse_to_fine_symbols_per_evaluation']:,} per evaluation "
        "(evaluations in the baseline table) |"
    )
    lines += ["", "Per-scenario rows: `predictions.csv`. Every number: `summary.json`.", ""]
    return "\n".join(lines)


def build_manifest(runs: Sequence[LabelRun], profiles, designs: dict, with_oracle: bool, quick: bool) -> dict:
    """Versions, inputs and settings needed to reproduce the diagnostic."""
    # The evaluator settings of the first label run (all runs use the Stage 1b benchmark).
    first = runs[0].config
    catalog_size = len(diag.stage1b_catalog(first.shelf_zero))
    return {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "selector_version": physics.SELECTOR_VERSION,
        "simulator_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "quick": quick,
        "oracle": with_oracle,
        "profiles": list(profiles),
        "label_runs": [
            {
                "path": str(run.path),
                "diagnostic_version": run.manifest["diagnostic_version"],
                "benchmark_id": run.manifest["benchmark_id"],
                "scenarios": len(run.items),
            }
            for run in runs
        ],
        # Every design's settings, acquisition length (symbols) and operation count per profile.
        "designs": {name: asdict(settings) for name, settings in designs.items()},
        "acquisition_symbols": {name: physics.acquisition_symbols(settings) for name, settings in designs.items()},
        "operation_count": {
            name: {
                profile: physics.operation_count(catalog_size, RECEIVER_PROFILES[profile], first, settings)
                for profile in profiles
            }
            for name, settings in designs.items()
        },
        # One coarse-to-fine evaluation trains and measures one candidate.
        "coarse_to_fine_symbols_per_evaluation": first.adaptation_symbols + first.measurement_symbols,
        "gate": {"design": GATE_DESIGN, "families": list(VALIDATION_FAMILIES), "threshold_db": GATE_REGRET_DB},
        "top_k": TOP_K,
    }


# ------------------------------------------------------------------- run
def run_selector_diagnostic(
    output_dir: str | Path,
    label_paths: Sequence[str | Path],
    profiles: Sequence[str] = tuple(RECEIVER_PROFILES),
    designs: dict | None = None,
    with_oracle: bool = True,
    workers: int = 1,
    quick: bool = False,
    evaluate: Evaluate = evaluate_scenario,
    progress: Callable[[str], None] | None = print,
    resume: bool = False,
) -> dict[str, object]:
    """Evaluate the selector on every scenario of the label runs and write the outputs. Returns the summary.

    Outputs: predictions.csv (one row per profile, scenario and design),
    manifest.json, summary.json and report.md.

    Each finished scenario is also kept in '<output_dir>.checkpoint' (see
    ctle_v2_checkpoint). If the run stops, rerun it with resume=True (the
    command's --resume) to evaluate only the scenarios still missing. The
    folder is deleted once the outputs are written.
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
    # The designs to compare; the gate design must be one of them.
    designs = dict(DESIGNS if designs is None else designs)
    if GATE_DESIGN not in designs:
        raise ValueError(f"the designs must include the gate design {GATE_DESIGN!r}")
    if not label_paths:
        raise ValueError("at least one label run is needed")

    # Read every label run (this also rebuilds and checks its scenarios).
    runs = [load_label_run(path) for path in label_paths]
    # Every profile must be labeled in every run.
    for run in runs:
        missing = [name for name in profiles if name not in run.data.profiles]
        if missing:
            raise ValueError(f"{run.path} has no labels for {', '.join(missing)}")
    # One scenario ID may appear in one run only.
    seen = {}
    for run in runs:
        for item in run.items:
            if item.scenario_id in seen:
                raise ValueError(f"scenario {item.scenario_id} appears in {seen[item.scenario_id]} and {run.path}")
            seen[item.scenario_id] = run.path
    # Tasks: (run, row) for every scenario; quick mode keeps the first scenario of each family.
    tasks = []
    for run in runs:
        kept: dict[str, int] = {}
        for index, item in enumerate(run.items):
            if quick and kept.get(item.family, 0) >= QUICK_SCENARIOS_PER_FAMILY:
                continue
            kept[item.family] = kept.get(item.family, 0) + 1
            tasks.append((run, index))

    def catalog_order(run: LabelRun, catalog) -> np.ndarray:
        """Column of every catalog candidate in a run's label matrices (which are sorted by ID)."""
        column_of = {candidate_id: j for j, candidate_id in enumerate(run.data.candidate_ids)}
        return np.array([column_of[candidate.candidate_id] for candidate in catalog])

    # The catalog of every run, and where its candidates sit in the run's label matrices.
    catalogs = [diag.stage1b_catalog(run.config.shelf_zero) for run in runs]
    orders = [catalog_order(run, catalog) for run, catalog in zip(runs, catalogs)]

    # The loss lookup table needs a Stage 1b run with the extended family; its rows are built once per profile.
    tables: dict[str, list] = {}
    for run, order in zip(runs, orders):
        is_stage1b = run.manifest["diagnostic_version"] == diag.DIAGNOSTIC_VERSION
        if is_stage1b and any(item.family == "extended" for item in run.items):
            tables = {profile: loss_table(run, profile, order) for profile in profiles}
            break

    rows: list[dict[str, object]] = []
    start = time.perf_counter()

    # The manifest, plus the scenarios to evaluate, is the run's fingerprint:
    # a checkpoint is resumed only with identical inputs, settings and versions.
    manifest = build_manifest(runs, profiles, designs, with_oracle, quick)
    fingerprint = {"manifest": manifest, "scenarios": [run.items[index].scenario_id for run, index in tasks]}
    checkpoint = Checkpoint.open(output_dir, diag.json_ready(fingerprint), resume)
    # Scenario outcomes finished by an earlier, stopped run (scenario IDs are unique across the runs).
    finished = checkpoint.load()

    def record(done: int, run_number: int, index: int, outcome: ScenarioOutcome) -> None:
        """Score one scenario's outcome against its labels and print a progress line."""
        run = runs[run_number]
        new_rows = []
        for profile in profiles:
            new_rows += scenario_rows(
                run, index, profile, outcome.profiles[profile], catalogs[run_number], orders[run_number], tables.get(profile)
            )
        rows.extend(new_rows)
        if progress is not None:
            # The gate design's regret of every profile, and the time so far.
            gate_rows = [row for row in new_rows if row["design"] == GATE_DESIGN]
            text = ", ".join(f"{row['profile']} {row['regret_db']:.3f}" for row in gate_rows)
            minutes = (time.perf_counter() - start) / 60
            progress(f"[{done}/{len(tasks)}] {run.items[index].scenario_id}: regret {text} dB ({minutes:.1f} min)")

    # The worker's arguments for every task; the run is passed by its number.
    run_numbers = {id(run): number for number, run in enumerate(runs)}
    jobs = []
    for run, index in tasks:
        item = run.items[index]
        jobs.append(((run_numbers[id(run)], index), (item.scenario, item.scenario_id, run.config, profiles, designs, with_oracle)))
    # Score the outcomes finished earlier first (cheap), then evaluate the rest.
    pending = []
    done = 0
    for (run_number, index), arguments in jobs:
        scenario_id = runs[run_number].items[index].scenario_id
        if scenario_id in finished:
            outcome = finished.pop(scenario_id)
            # A damaged checkpoint would give an outcome of another type.
            if not isinstance(outcome, ScenarioOutcome):
                raise ValueError(f"{checkpoint.folder}: task {scenario_id!r} is not a scenario outcome")
            done += 1
            record(done, run_number, index, outcome)
        else:
            pending.append(((run_number, index), arguments))
    # Every checkpoint file must belong to one of this run's scenarios.
    if finished:
        raise ValueError(f"{checkpoint.folder} holds unknown tasks: {', '.join(sorted(finished))}")

    def finish(run_number: int, index: int, outcome: ScenarioOutcome) -> None:
        """Keep a newly evaluated outcome in the checkpoint, then score it."""
        nonlocal done
        checkpoint.save(runs[run_number].items[index].scenario_id, outcome)
        done += 1
        record(done, run_number, index, outcome)

    if workers == 1:
        # In-process: simplest to debug, and what the tests use.
        for (run_number, index), arguments in pending:
            finish(run_number, index, evaluate(*arguments))
    elif pending:
        # Worker processes; results are matched to their task, so completion order does not matter.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluate, *arguments): task for task, arguments in pending}
            for future in as_completed(futures):
                run_number, index = futures[future]
                finish(run_number, index, future.result())

    # Rows in a stable order: profile, scenario (in label-run order), design.
    position = {item.scenario_id: k for k, item in enumerate(item for run in runs for item in run.items)}
    design_names = list(designs)
    rows.sort(key=lambda row: (profiles.index(row["profile"]), position[row["scenario_id"]], design_names.index(row["design"])))
    # Write the four outputs.
    output_dir.mkdir(parents=True, exist_ok=False)
    diag.write_csv(output_dir / "predictions.csv", PREDICTION_FIELDS, rows)
    diag.write_json(output_dir / "manifest.json", diag.json_ready(manifest))
    summary = summarize(rows, profiles, design_names)
    diag.write_json(output_dir / "summary.json", diag.json_ready(summary))
    with (output_dir / "report.md").open("x", encoding="utf-8") as stream:
        # json_ready turns NaN and infinity into None, which the report prints as "n/a".
        stream.write(render_report(diag.json_ready(summary), manifest))
    # The outputs are complete, so the checkpoint is no longer needed.
    checkpoint.remove()
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Stage 2 diagnostic: the physics selector against full-evaluator labels.")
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
    parser.add_argument(
        "--no-oracle",
        action="store_true",
        help="skip the oracle figure of merit (it takes most of the run time)",
    )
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
        help=f"{QUICK_SCENARIOS_PER_FAMILY} scenario per family and profiles {','.join(QUICK_PROFILES)}; not for analysis",
    )
    args = parser.parse_args(argv)
    # A full run must name its folder, so its results never land in data/ by accident.
    if args.output is None and not args.quick:
        parser.error("--output is required (a new folder, for example in your scratch space)")
    output = args.output or DEFAULT_QUICK_OUTPUT
    # Profiles: as given, else P1 and P4 in quick mode, else all four.
    profiles = args.profiles or (QUICK_PROFILES if args.quick else tuple(RECEIVER_PROFILES))
    print(f"selector diagnostic: {len(args.labels)} label runs, profiles {','.join(profiles)}, {args.workers} workers -> {output}", flush=True)
    summary = run_selector_diagnostic(
        output,
        args.labels,
        profiles=profiles,
        with_oracle=not args.no_oracle,
        workers=args.workers,
        quick=args.quick,
        progress=lambda line: print(line, flush=True),
        resume=args.resume,
    )
    # Short console summary: the gate per profile; the full tables are in report.md.
    gate = summary["gate"]
    for profile, value in gate["per_profile"].items():
        mean = value["mean_regret_db"]
        print(f"{profile}: mean regret {stage1a._fmt(mean, 3)} dB on the validation families -> {'pass' if value['pass'] else 'fail'}")
    print(f"Stage 2 gate: {'PASS' if gate['stage_2_pass'] else 'FAIL'}. Report: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
