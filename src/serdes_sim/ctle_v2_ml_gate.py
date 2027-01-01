"""Stage 5 ML gate: is there room for ML? Baud-rate physics against the full evaluator's labels.

Pre-registered in docs/design_doc/ML_EQUALIZER_V2_PLAN.md, section 9.2,
before any Stage 5 run. The plan re-scoped ML to what physics cannot
compute from baud-rate observations alone. This gate measures that room
before any ML data is made:

* **Opponent**: the strongest baud-rate physics (ctle_physics_baud_v2). It
  records the reference CTLEs A, B and C (no A/2) and completes A's T/2
  pulse with a joint fit of its half-UI samples from B's and C's pulses.
  Its priors come only from 64 new links outside the validation scenarios.
* **Gate** (per profile, over the 80 validation scenarios and the stored
  labels): ML stays open for a profile if the mean regret of the
  ``baud-rate`` design is at least 0.1 dB, or if one of its choices has an
  invalid label. Otherwise ML is closed for it.

Four designs are run on every scenario:

| Design | Records | Symbols | Role |
|---|---|---|---|
| baud-rate | A, B, C, 4 x 3 x (100 + 1,366) | 17,592 | decides the gate |
| baud-rate-13200 | A, B, C, 4 x 3 x (100 + 1,000) | 13,200 | reported |
| a-only | the baud-rate records; half-UI samples from A and the prior | 17,592 | weak baseline |
| four-setting | Stage 2: A, A/2, B, C | 17,600 | reference (A/2) |

Also reported: p95, each family, 95% intervals over scenarios, the paired
gap of each design to four-setting (what A/2 is worth), top-5 regret, and,
from the simulator's truth, the errors of the fitted lock offsets and of
the half-UI samples.

Usage (the output directory must not exist yet):

    python -m serdes_sim.ctle_v2_ml_gate --labels data/ml_equalizer/v2-stage1b-diagnostic \\
        data/ml_equalizer/v2-stage2-labels --check-selector data/ml_equalizer/v2-stage2-selector \\
        --output <new folder>

Each finished scenario is kept in '<output>.checkpoint'. If the run stops,
repeat the same command with --resume to evaluate only the scenarios still
missing.
"""

from __future__ import annotations

import argparse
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
from . import ctle_physics_baud_v2 as baud
from . import ctle_physics_v2 as physics
from . import ctle_v2_diagnostic as stage1a
from . import ctle_v2_fast_diagnostic as fd
from . import ctle_v2_selector as selector
from . import ctle_v2b_diagnostic as diag
from .ctle_benchmark_v2 import RECEIVER_PROFILES, CtleBenchmarkV2Config, CtleScenarioV2, CtleV2Evaluator
from .ctle_v2_checkpoint import Checkpoint

# Version of this diagnostic's metrics and gate.
DIAGNOSTIC_VERSION = "v2-stage5-ml-gate-v1"

# Default quick output (a full run needs --output, so it never lands in data/ by accident).
DEFAULT_QUICK_OUTPUT = Path("data/ml_equalizer/v2-stage5-ml-gate-quick")

# The gate: ML stays open for a profile if the gate design's mean regret is at least this (dB).
GATE_LIMIT_DB = 0.1
# The validation families (the 80 scenarios of Stages 2 and 3), in report order.
VALIDATION_FAMILIES = selector.VALIDATION_FAMILIES
# The labels must be the full evaluator with the LS trainer (as in Stages 2 and 3).
LABEL_TRAINER = fd.LABEL_TRAINER

# How a design completes A's T/2 pulse: the A/2 record (the Stage 2 selector), or baud-rate physics.
METHOD_HALF_UI = "half-ui"
DESIGN_METHODS = (METHOD_HALF_UI, baud.METHOD_JOINT, baud.METHOD_A_ONLY)


@dataclass(frozen=True)
class Design:
    """One selector design: its acquisition settings, how it completes the T/2 pulse, and its role."""

    settings: physics.SelectorSettings  # the reference acquisition (with or without A/2)
    method: str  # METHOD_HALF_UI, baud.METHOD_JOINT or baud.METHOD_A_ONLY
    role: str  # what the design is for, for the manifest and the report

    def __post_init__(self) -> None:
        # A known method, matched to its acquisition: the Stage 2 selector needs A/2, baud-rate physics has none.
        if self.method not in DESIGN_METHODS:
            raise ValueError(f"method must be one of {DESIGN_METHODS}")
        if (self.method == METHOD_HALF_UI) != self.settings.half_ui_reference:
            raise ValueError("the half-ui method needs the A/2 record, and the baud-rate methods must not have it")


# The gate's acquisition: A, B and C, 4 rounds x 3 visits x (100 settle + 1,366 recorded) = 17,592 symbols.
GATE_SETTINGS = physics.SelectorSettings(half_ui_reference=False, segment_symbols=1366)
# The four designs of section 9.2, item 3.
DESIGNS = {
    "baud-rate": Design(GATE_SETTINGS, baud.METHOD_JOINT, "decides the gate"),
    "baud-rate-13200": Design(physics.SelectorSettings(half_ui_reference=False), baud.METHOD_JOINT, "reported (13,200 symbols)"),
    "a-only": Design(GATE_SETTINGS, baud.METHOD_A_ONLY, "weak baseline, does not decide"),
    "four-setting": Design(physics.SelectorSettings(), METHOD_HALF_UI, "the Stage 2 selector (A/2), reference"),
}
GATE_DESIGN = "baud-rate"
REFERENCE_DESIGN = "four-setting"

# Physics plus a few measurements: the best label among the top-K predictions.
TOP_K = 5
# Regret thresholds counted in the report (dB): the plan's p95 bar and its failure bar.
REGRET_COUNT_DB = (0.2, 0.5)

# Quick mode: one scenario per family, two profiles and a small prior, to check the command.
QUICK_PROFILES = ("P1", "P4")
QUICK_SCENARIOS_PER_FAMILY = 1
QUICK_PRIOR_COUNT = 4

# Columns of choices.csv: one row per profile, scenario and design.
CHOICE_FIELDS = (
    "profile",
    "scenario_id",
    "family",
    "variant",
    "aggressors",
    "loss_db",
    "design",
    "acquisition_symbols",
    "chosen_id",
    "label_best_id",
    "label_best_db",
    "label_chosen_db",
    "predicted_chosen_db",
    "regret_db",
    "top_k_regret_db",
    "gap_to_reference_db",
    "spearman",
    "mean_bias_db",
    "lock_error_ui",
    "half_sample_error",
    "offset_b_ui",
    "offset_b_true_ui",
    "offset_c_ui",
    "offset_c_true_ui",
    "rlm_estimate",
    "transfer_misfit_b",
    "transfer_misfit_c",
    "reference_regret_db",
)


# ------------------------------------------------------------ per scenario
@dataclass(frozen=True, eq=False)
class DesignResult:
    """One design's prediction for one profile, and the half-UI samples it used."""

    prediction: physics.SelectorPrediction  # predicted eye SNR of every candidate and the choice
    half_samples: np.ndarray = field(repr=False)  # A's half-UI samples: the A/2 fit, or the baud-rate estimate
    offsets: dict  # noise reference name -> fitted lock offset from A, T/2 samples (joint fit only)


@dataclass(frozen=True, eq=False)
class ScenarioOutcome:
    """Everything the worker computes for one scenario."""

    scenario_id: str
    profiles: dict  # profile name -> {design name -> DesignResult}
    truths: dict  # clock rule -> ctle_physics_baud_v2.ReferenceTruth
    oracle_db: dict  # profile name -> oracle figure of merit per candidate (empty without the oracle)
    seconds: float  # worker time


def half_ui_fit(
    acquisition: physics.ReferenceAcquisition, config: CtleBenchmarkV2Config, settings: physics.SelectorSettings
) -> physics.PulseFit:
    """The A/2 record's pulse fit, with the RLM levels, as the Stage 2 selector makes it."""
    rlm = physics.estimate_rlm(acquisition, config, settings)
    sent = physics.rlm_levels(rlm)[acquisition.symbols]
    name = physics.SETTING_A_HALF
    return physics.fit_pulse(acquisition.samples[name], acquisition.rows[name], sent, config, settings)


def evaluate_scenario(
    scenario: CtleScenarioV2,
    scenario_id: str,
    config: CtleBenchmarkV2Config,
    profiles: Sequence[str],
    designs: dict,
    prior: baud.BaudRatePrior,
    with_oracle: bool = False,
) -> ScenarioOutcome:
    """Run every design for every profile of one scenario (and the oracle, if asked). Runs in a worker process."""
    start = time.perf_counter()
    catalog = diag.stage1b_catalog(config.shelf_zero)
    by_id = {candidate.candidate_id: candidate for candidate in catalog}
    # The evaluator only prepares the scenario and lends its signal helpers; its profile does not matter.
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES[profiles[0]], config)
    prepared = evaluator.prepare(scenario)
    # The catalog model of every design (the arrays are cached per process and shared).
    models = {name: physics.build_catalog_model(catalog, config, design.settings) for name, design in designs.items()}
    # Every design uses the same reference CTLEs, so any design's settings give the truth.
    truth_settings = next(iter(designs.values())).settings
    results: dict[str, dict] = {}
    truths = {}
    oracles = {}
    # One acquisition per clock rule and acquisition settings, shared by the profiles and designs that use it.
    for rule in sorted({RECEIVER_PROFILES[name].timing for name in profiles}):
        acquisitions = {}
        for design in designs.values():
            if design.settings not in acquisitions:
                acquisitions[design.settings] = physics.simulate_acquisition(evaluator, prepared, by_id, rule, design.settings)
        # The simulator's truth of the references, for the estimate diagnostics.
        truths[rule] = baud.reference_truth(evaluator, prepared, by_id, truth_settings, rule)
        oracle = physics.oracle_inputs(evaluator, prepared, catalog, rule) if with_oracle else None
        for profile_name in profiles:
            profile = RECEIVER_PROFILES[profile_name]
            if profile.timing != rule:
                continue
            per_design = {}
            for name, design in designs.items():
                acquisition = acquisitions[design.settings]
                if design.method == METHOD_HALF_UI:
                    # The Stage 2 selector, and the A/2 fit it uses as the half-UI samples.
                    prediction = physics.run_selector(acquisition, models[name], profile, config, design.settings)
                    per_design[name] = DesignResult(prediction, half_ui_fit(acquisition, config, design.settings).pulse, {})
                else:
                    # Baud-rate physics: the joint fit or the A-only interpolation.
                    result = baud.run_baud_rate_selector(
                        acquisition, models[name], profile, config, design.settings, prior, design.method
                    )
                    per_design[name] = DesignResult(result.prediction, result.estimate.half_samples, dict(result.estimate.offsets))
            results[profile_name] = per_design
            if oracle is not None:
                oracles[profile_name] = physics.oracle_prediction(oracle, profile, config)
    return ScenarioOutcome(scenario_id, results, truths, oracles, time.perf_counter() - start)


# Signature of the per-scenario function; tests pass a fake one.
Evaluate = Callable[[CtleScenarioV2, str, CtleBenchmarkV2Config, Sequence[str], dict, baud.BaudRatePrior, bool], ScenarioOutcome]


# ----------------------------------------------------------------- metrics
def estimate_columns(result: DesignResult, truth: baud.ReferenceTruth, config: CtleBenchmarkV2Config) -> dict[str, float]:
    """The estimate diagnostics of one design against the truth: half-UI error and lock offsets (UI)."""
    columns = {"half_sample_error": baud.half_sample_error(result.half_samples, truth, config)}
    for name, key in ((physics.SETTING_B, "b"), (physics.SETTING_C, "c")):
        # Fitted offsets exist for the joint fit only; one T/2 sample is half a UI.
        fitted = result.offsets.get(name)
        columns[f"offset_{key}_ui"] = float("nan") if fitted is None else fitted / 2
        true = truth.offsets.get(name)
        columns[f"offset_{key}_true_ui"] = float("nan") if true is None else true / 2
    return columns


def choice_rows(
    outcome: ScenarioOutcome,
    item,
    profile: str,
    scores: np.ndarray,
    label_offsets: np.ndarray,
    catalog_ids: Sequence[str],
    designs: dict,
    config: CtleBenchmarkV2Config,
) -> list[dict[str, object]]:
    """choices.csv rows of one scenario and profile: one per design, scored by the labels (catalog order)."""
    scenario = item.scenario
    # Valid labels, the best one, and the reference CTLE's label.
    finite = np.isfinite(scores)
    best_column = int(np.argmax(scores))
    best = float(scores[best_column])
    reference_column = list(catalog_ids).index(physics.REFERENCE_A_ID)
    truth = outcome.truths[RECEIVER_PROFILES[profile].timing]
    results = outcome.profiles[profile]
    # Regret of the reference design in this scenario, for the paired gap.
    reference_regret = None
    if REFERENCE_DESIGN in results:
        reference_regret = fd.regret_db(scores, results[REFERENCE_DESIGN].prediction.chosen_index)
    rows = []
    for name in designs:
        result = results[name]
        prediction = result.prediction
        predicted = prediction.predicted_db
        chosen = prediction.chosen_index
        regret = fd.regret_db(scores, chosen)
        # The top-K predictions, best first, and the best label among them.
        top = np.argsort(-predicted, kind="stable")[:TOP_K]
        # Candidates with both a valid label and a finite prediction.
        usable = finite & np.isfinite(predicted)
        rho = float("nan")
        if usable.sum() > 2:
            rho = float(spearmanr(predicted[usable], scores[usable])[0])
        # The paired gap to the reference design (zero for the reference itself).
        gap = float("nan")
        if reference_regret is not None and np.isfinite(regret) and np.isfinite(reference_regret):
            gap = regret - reference_regret
        row = {
            "profile": profile,
            "scenario_id": item.scenario_id,
            "family": item.family,
            "variant": item.variant,
            "aggressors": selector.aggressor_kind(scenario),
            "loss_db": scenario.loss_db,
            "design": name,
            "acquisition_symbols": prediction.acquisition_symbols,
            "chosen_id": prediction.chosen_id,
            "label_best_id": catalog_ids[best_column],
            "label_best_db": best,
            "label_chosen_db": float(scores[chosen]),
            "predicted_chosen_db": float(predicted[chosen]),
            "regret_db": regret,
            "top_k_regret_db": fd.regret_db(scores, int(top[int(np.argmax(scores[top]))])),
            "gap_to_reference_db": gap,
            "spearman": rho,
            "mean_bias_db": float(np.mean(predicted[usable] - scores[usable])) if usable.any() else float("nan"),
            "lock_error_ui": float(np.mean(np.abs(prediction.sampling_offset_ui[finite] - label_offsets[finite]))),
            "rlm_estimate": prediction.rlm,
            "transfer_misfit_b": prediction.transfer_misfit.get(physics.SETTING_B, float("nan")),
            "transfer_misfit_c": prediction.transfer_misfit.get(physics.SETTING_C, float("nan")),
            "reference_regret_db": fd.regret_db(scores, reference_column),
        }
        row.update(estimate_columns(result, truth, config))
        rows.append(row)
    return rows


def _stats(rows: Sequence[dict], key: str) -> dict[str, object]:
    """describe() of one column over some rows (count, mean, median, p95, min, max of the finite values)."""
    return stage1a.describe([row[key] for row in rows])


def offset_error_stats(rows: Sequence[dict], key: str) -> dict[str, object]:
    """describe() of |fitted - true| lock offset of one reference (key 'b' or 'c'), in UI."""
    return stage1a.describe([abs(row[f"offset_{key}_ui"] - row[f"offset_{key}_true_ui"]) for row in rows])


def group_summary(members: Sequence[dict]) -> dict[str, object]:
    """Statistics of one group of choices.csv rows (one profile, design and family or all validation)."""
    regrets = np.array([row["regret_db"] for row in members], dtype=float)
    return {
        "scenarios": len(members),
        # The gate metric, its interval over scenarios, and how many scenarios miss the plan's bars.
        "regret_db": _stats(members, "regret_db"),
        "regret_interval": fd.mean_interval(regrets),
        "regret_above_db": {f"{limit:g}": int(np.sum(regrets > limit)) for limit in REGRET_COUNT_DB},
        "top_k_regret_db": _stats(members, "top_k_regret_db"),
        # What A/2 is worth: this design's regret minus the four-setting design's, scenario by scenario.
        "gap_to_reference_db": _stats(members, "gap_to_reference_db"),
        "gap_interval": fd.mean_interval([row["gap_to_reference_db"] for row in members]),
        # How well the predictions follow the labels.
        "spearman": _stats(members, "spearman"),
        "mean_bias_db": _stats(members, "mean_bias_db"),
        "lock_error_ui": _stats(members, "lock_error_ui"),
        # The estimates against the truth.
        "half_sample_error": _stats(members, "half_sample_error"),
        "offset_error_b_ui": offset_error_stats(members, "b"),
        "offset_error_c_ui": offset_error_stats(members, "c"),
        "reference_regret_db": _stats(members, "reference_regret_db"),
        # The acquisition length is the same for every row of one design.
        "acquisition_symbols": int(members[0]["acquisition_symbols"]),
    }


def summarize(rows: Sequence[dict], profiles: Sequence[str], designs: Sequence[str]) -> dict[str, object]:
    """Per profile, design and family: regret, gap and estimate statistics; then the gate."""
    # The families present, in report order.
    families = [family for family in VALIDATION_FAMILIES if any(row["family"] == family for row in rows)]
    summary: dict[str, object] = {"profiles": {}, "families": families}
    for profile in profiles:
        per_design = {}
        for design in designs:
            mine = [row for row in rows if row["profile"] == profile and row["design"] == design]
            # One group per family, plus "validation": all validation scenarios together.
            groups = {family: [row for row in mine if row["family"] == family] for family in families}
            groups["validation"] = mine
            per_design[design] = {name: group_summary(members) for name, members in groups.items() if members}
        summary["profiles"][profile] = per_design
    # The gate, per profile: the gate design's mean regret over the validation scenarios.
    gate = {}
    for profile in profiles:
        validation = summary["profiles"][profile].get(GATE_DESIGN, {}).get("validation")
        mean = None if validation is None else validation["regret_db"]["mean"]
        # describe() leaves out non-finite values; an invalid choice (infinite regret) keeps ML open.
        invalid = 0 if validation is None else validation["regret_db"]["non_finite"]
        ml_open = mean is None or mean >= GATE_LIMIT_DB or invalid > 0
        gate[profile] = {"mean_regret_db": mean, "invalid_choices": invalid, "ml_open": ml_open}
    open_profiles = [profile for profile, value in gate.items() if value["ml_open"]]
    summary["gate"] = {
        "design": GATE_DESIGN,
        "families": list(VALIDATION_FAMILIES),
        "limit_db": GATE_LIMIT_DB,
        "per_profile": gate,
        "open_profiles": open_profiles,
        # Section 9.2, item 5: every profile closed means stop ML.
        "stop_ml": bool(gate) and not open_profiles,
    }
    return summary


def compare_with_stage2(path: str | Path, stage2: dict[tuple[str, str], str], rows: Sequence[dict]) -> dict[str, object]:
    """Compare the four-setting choices with a Stage 2 selector run's (the selector is deterministic, so all must match)."""
    compared = matches = 0
    mismatches = []
    for row in rows:
        key = (row["profile"], row["scenario_id"])
        if row["design"] != REFERENCE_DESIGN or key not in stage2:
            continue
        compared += 1
        if row["chosen_id"] == stage2[key]:
            matches += 1
        else:
            mismatches.append(f"{row['profile']} {row['scenario_id']}")
    return {"path": str(Path(path)), "compared": compared, "matches": matches, "mismatches": mismatches}


# ------------------------------------------------------------------ report
def render_report(summary: dict, manifest: dict) -> str:
    """report.md: the gate and its decision, then regret per design and family, the estimates and the prior."""
    fmt = stage1a._fmt
    interval = fd._interval_text
    gate = summary["gate"]
    lines = [
        "# Stage 5 ML gate: baud-rate physics",
        "",
        f"Diagnostic `{manifest['diagnostic_version']}`, baud-rate selector `{manifest['baud_selector_version']}`, "
        f"Stage 2 selector `{manifest['selector_version']}`"
        + (" (**quick run: not for analysis**)" if manifest["quick"] else "")
        + ". Pre-registration: V2 plan, section 9.2.",
        "",
        "Label runs: " + ", ".join(f"`{run['path']}` ({run['diagnostic_version']})" for run in manifest["label_runs"]) + ".",
        "",
        "Regret: the best stored label minus the label of the chosen candidate, in dB (lower is better). "
        "Intervals: 95% t-intervals over scenarios.",
        "",
        "## Gate",
        "",
        f"ML stays open for a profile if the `{gate['design']}` design's mean regret over the validation scenarios "
        f"({', '.join(gate['families'])}) is at least {gate['limit_db']:g} dB, or if one of its choices has an invalid label.",
        "",
        "| Profile | Mean regret (dB) | p95 (dB) | Invalid choices | ML |",
        "|---|---|---|---|---|",
    ]
    for profile, value in gate["per_profile"].items():
        validation = summary["profiles"][profile][gate["design"]]["validation"]
        lines.append(
            f"| {profile} | {interval(validation['regret_interval'])} | {fmt(validation['regret_db']['p95'], 3)} "
            f"| {value['invalid_choices']} | {'open' if value['ml_open'] else 'closed'} |"
        )
    # The pre-registered decision (section 9.2, item 5).
    if gate["stop_ml"]:
        decision = (
            "**Every profile is closed: stop ML.** Skip Stage 4's training set, go to the fallback (Stage 6) and the "
            "fresh holdout (Stage 7), and correct the claim that physics cannot see aliasing without A/2."
        )
    else:
        decision = (
            f"**ML stays open for {', '.join(gate['open_profiles'])}.** Name the causes (families, estimate errors, "
            "the gap to four-setting below), estimate the Stage 4 label time, and stop before generating any data."
        )
    lines += ["", decision, ""]

    # Every design over all validation scenarios, per profile.
    lines += [
        "## Designs",
        "",
        "`Gap` is the paired difference to `four-setting` (what the A/2 record is worth); `Top-5` is the best label "
        "among the five best predictions.",
        "",
    ]
    for profile, designs in summary["profiles"].items():
        lines += [
            f"### {profile}",
            "",
            "| Design | Symbols | Mean regret | p95 | Max | > 0.2 dB | > 0.5 dB | Top-5 mean | Gap to four-setting |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for design, groups in designs.items():
            row = groups["validation"]
            regret = row["regret_db"]
            lines.append(
                f"| {design} | {row['acquisition_symbols']:,} | {interval(row['regret_interval'])} | {fmt(regret['p95'], 3)} "
                f"| {fmt(regret['max'], 3)} | {row['regret_above_db']['0.2']} | {row['regret_above_db']['0.5']} "
                f"| {fmt(row['top_k_regret_db']['mean'], 3)} | {interval(row['gap_interval'])} |"
            )
        # Mean regret per family.
        lines += ["", "| Design | " + " | ".join(summary["families"]) + " |", "|---|" + "---|" * len(summary["families"])]
        for design, groups in designs.items():
            cells = [fmt(groups[family]["regret_db"]["mean"], 3) if family in groups else "n/a" for family in summary["families"]]
            lines.append(f"| {design} | " + " | ".join(cells) + " |")
        lines.append("")

    # The estimates against the simulator's truth.
    lines += [
        "## Estimates against the truth",
        "",
        "Half-UI error: the squared error of A's half-UI samples over A's cursor squared (for `four-setting`: the A/2 "
        "fit). Offset error: |fitted - true| lock offset of B and C from A, in UI (joint fit only).",
        "",
        "| Profile | Design | Half-UI error median | Half-UI error p95 | Offset error B mean (UI) | Offset error C mean (UI) |",
        "|---|---|---|---|---|---|",
    ]
    for profile, designs in summary["profiles"].items():
        for design, groups in designs.items():
            row = groups["validation"]
            half = row["half_sample_error"]
            lines.append(
                f"| {profile} | {design} | {fmt(half['median'], 6)} | {fmt(half['p95'], 6)} "
                f"| {fmt(row['offset_error_b_ui']['mean'], 4)} | {fmt(row['offset_error_c_ui']['mean'], 4)} |"
            )

    # The priors, from the prior links only.
    prior = manifest["prior"]
    lines += [
        "",
        "## Prior",
        "",
        f"From {prior['links']} continuous links (seed {manifest['prior_seed']}), none of them a validation scenario.",
        "",
        "| Rule | Scale | Offset B mean / std (UI) | Offset C mean / std (UI) | Model error B / C |",
        "|---|---|---|---|---|",
    ]
    for rule, value in prior["rules"].items():
        means, spreads, errors = value["offset_mean_ui"], value["offset_std_ui"], value["model_error"]
        lines.append(
            f"| {rule} | {fmt(value['scale'], 1)} | {fmt(means[0], 4)} / {fmt(spreads[0], 4)} "
            f"| {fmt(means[1], 4)} / {fmt(spreads[1], 4)} | {fmt(errors[0], 8)} / {fmt(errors[1], 8)} |"
        )

    # The check against the Stage 2 selector run.
    check = summary.get("selector_check")
    lines += ["", "## Check against the Stage 2 selector run", ""]
    if check is None:
        lines.append("Not run (no `--check-selector`).")
    else:
        lines.append(f"`four-setting` choices matching `{check['path']}`: {check['matches']} of {check['compared']}.")
        if check["mismatches"]:
            lines.append("Mismatches: " + ", ".join(check["mismatches"]) + ".")
    lines += ["", "Per-scenario rows: `choices.csv`. Every number: `summary.json`. The prior: `prior.json`.", ""]
    return "\n".join(lines)


def build_manifest(runs, profiles: Sequence[str], designs: dict, prior: baud.BaudRatePrior, prior_seed: int, quick: bool) -> dict:
    """Versions, inputs and settings needed to reproduce the gate."""
    return {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "baud_selector_version": baud.BAUD_SELECTOR_VERSION,
        "selector_version": physics.SELECTOR_VERSION,
        "simulator_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "quick": quick,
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
        # Every design's settings, method, role and acquisition length.
        "designs": {
            name: {"settings": asdict(design.settings), "method": design.method, "role": design.role}
            for name, design in designs.items()
        },
        "acquisition_symbols": {name: physics.acquisition_symbols(design.settings) for name, design in designs.items()},
        # The prior's numbers (its spectra are in prior.json) and where its links come from.
        "prior": prior.summary(),
        "prior_seed": prior_seed,
        "gate": {"design": GATE_DESIGN, "families": list(VALIDATION_FAMILIES), "limit_db": GATE_LIMIT_DB},
        "reference_design": REFERENCE_DESIGN,
        "top_k": TOP_K,
    }


# --------------------------------------------------------------------- run
def run_ml_gate(
    output_dir: str | Path,
    label_paths: Sequence[str | Path],
    profiles: Sequence[str] = tuple(RECEIVER_PROFILES),
    workers: int = 1,
    quick: bool = False,
    evaluate: Evaluate = evaluate_scenario,
    progress: Callable[[str], None] | None = print,
    resume: bool = False,
    selector_run: str | Path | None = None,
    prior: baud.BaudRatePrior | None = None,
    designs: dict | None = None,
) -> dict[str, object]:
    """Run the Stage 5 ML gate and write its outputs. Returns the summary.

    Outputs: choices.csv, prior.json, manifest.json, summary.json and
    report.md. The prior is built from the prior links (64; QUICK_PRIOR_COUNT
    in quick mode) unless given (tests pass a small one). Each finished
    scenario is also kept in '<output_dir>.checkpoint'; rerun with
    resume=True (--resume) after a stop.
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
    # The designs; the gate and reference designs must be among them.
    designs = dict(DESIGNS if designs is None else designs)
    for name in (GATE_DESIGN, REFERENCE_DESIGN):
        if name not in designs:
            raise ValueError(f"the designs must include {name!r}")
    if not label_paths:
        raise ValueError("at least one label run is needed")

    # Read every label run (this also rebuilds and checks its scenarios).
    runs = [selector.load_label_run(path) for path in label_paths]
    config = runs[0].config
    for run in runs:
        # Every run labeled for every profile, with one evaluator: the full one, with LS.
        missing = [name for name in profiles if name not in run.data.profiles]
        if missing:
            raise ValueError(f"{run.path} has no labels for {', '.join(missing)}")
        if run.config != config:
            raise ValueError(f"{run.path} was labeled with other evaluator settings than {runs[0].path}")
    if config.trainer != LABEL_TRAINER:
        raise ValueError(f"the labels must use the {LABEL_TRAINER!r} trainer, not {config.trainer!r}")
    # One scenario ID may appear in one run only.
    seen: dict[str, Path] = {}
    for run in runs:
        for item in run.items:
            if item.scenario_id in seen:
                raise ValueError(f"scenario {item.scenario_id} appears in {seen[item.scenario_id]} and {run.path}")
            seen[item.scenario_id] = run.path
    # Tasks: the validation families of every run (quick: the first scenario of each family).
    tasks = []
    for number, run in enumerate(runs):
        kept: dict[str, int] = {}
        for index, item in enumerate(run.items):
            if item.family not in VALIDATION_FAMILIES:
                continue
            if quick and kept.get(item.family, 0) >= QUICK_SCENARIOS_PER_FAMILY:
                continue
            kept[item.family] = kept.get(item.family, 0) + 1
            tasks.append((number, index))
    if not tasks:
        raise ValueError("the label runs hold no scenario of the validation families")
    # The optional Stage 2 selector run: read (and checked) now, compared at the end.
    stage2_choices = None if selector_run is None else fd.read_selector_choices(selector_run)

    # The catalog and its label order in every run.
    catalog = diag.stage1b_catalog(config.shelf_zero)
    catalog_ids = [candidate.candidate_id for candidate in catalog]
    orders = []
    for run in runs:
        column_of = {candidate_id: j for j, candidate_id in enumerate(run.data.candidate_ids)}
        orders.append(np.array([column_of[candidate_id] for candidate_id in catalog_ids]))

    # The priors, from the prior links only (never a labeled scenario).
    prior_seed = baud.PRIOR_SEED
    if prior is None:
        links = baud.prior_links(config, QUICK_PRIOR_COUNT if quick else baud.PRIOR_COUNT, prior_seed)
        clashes = [item.scenario_id for item in links if item.scenario_id in seen]
        if clashes:
            raise ValueError(f"prior link IDs already used by a label run: {', '.join(clashes)}")
        if progress is not None:
            progress(f"building the prior from {len(links)} links (seed {prior_seed})")
        by_id = {candidate.candidate_id: candidate for candidate in catalog}
        prior = baud.build_prior(config, by_id, designs[GATE_DESIGN].settings, links)

    # The manifest plus the task list is the checkpoint's fingerprint.
    manifest = build_manifest(runs, profiles, designs, prior, prior_seed, quick)
    keys = [runs[number].items[index].scenario_id for number, index in tasks]
    checkpoint = Checkpoint.open(output_dir, diag.json_ready({"manifest": manifest, "tasks": keys}), resume)
    finished = checkpoint.load()

    def labels_of(number: int, index: int, profile: str) -> tuple[np.ndarray, np.ndarray]:
        """The labels and the labels' lock offsets of one scenario and profile, in catalog order."""
        data = runs[number].data.profiles[profile]
        return data.scores[index][orders[number]], data.sampling_offset_ui[index][orders[number]]

    outcomes: dict[str, ScenarioOutcome] = {}
    start = time.perf_counter()
    done = 0

    def record(key: str, task: tuple[int, int], outcome: ScenarioOutcome) -> None:
        """Keep one outcome and print its progress line."""
        nonlocal done
        number, index = task
        item = runs[number].items[index]
        # A damaged or foreign checkpoint would give another object or another scenario.
        if not isinstance(outcome, ScenarioOutcome) or outcome.scenario_id != key:
            raise ValueError(f"{checkpoint.folder}: task {key!r} does not hold its own outcome")
        outcomes[key] = outcome
        done += 1
        if progress is None:
            return
        # The gate design's regret of every profile, and the time so far.
        text = []
        for profile in profiles:
            scores, _ = labels_of(number, index, profile)
            regret = fd.regret_db(scores, outcome.profiles[profile][GATE_DESIGN].prediction.chosen_index)
            text.append(f"{profile} {regret:.3f}")
        minutes = (time.perf_counter() - start) / 60
        progress(f"[{done}/{len(tasks)}] {item.scenario_id}: {GATE_DESIGN} regret {', '.join(text)} dB ({minutes:.1f} min)")

    # Outcomes finished by an earlier, stopped run first; then the rest.
    pending = []
    for key, task in zip(keys, tasks):
        if key in finished:
            record(key, task, finished.pop(key))
        else:
            pending.append((key, task))
    # Every checkpoint file must belong to one of this run's scenarios.
    if finished:
        raise ValueError(f"{checkpoint.folder} holds unknown tasks: {', '.join(sorted(finished))}")

    def finish(key: str, task: tuple[int, int], outcome: ScenarioOutcome) -> None:
        """Keep a new outcome in the checkpoint, then record it."""
        checkpoint.save(key, outcome)
        record(key, task, outcome)

    def arguments(task: tuple[int, int]) -> tuple:
        """The worker's arguments for one scenario."""
        number, index = task
        item = runs[number].items[index]
        return (item.scenario, item.scenario_id, config, profiles, designs, prior, False)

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

    # Rows in task order (profile-major, never completion order), so a resumed run writes the same bytes.
    rows: list[dict] = []
    for profile in profiles:
        for key, (number, index) in zip(keys, tasks):
            scores, offsets = labels_of(number, index, profile)
            rows += choice_rows(outcomes[key], runs[number].items[index], profile, scores, offsets, catalog_ids, designs, config)
    summary = summarize(rows, profiles, list(designs))
    # The optional check against the Stage 2 selector run.
    summary["selector_check"] = None if stage2_choices is None else compare_with_stage2(selector_run, stage2_choices, rows)
    # Worker time per scenario, to plan later runs.
    summary["task_seconds"] = stage1a.describe([outcome.seconds for outcome in outcomes.values()])

    # Write the outputs.
    output_dir.mkdir(parents=True, exist_ok=False)
    diag.write_csv(output_dir / "choices.csv", CHOICE_FIELDS, rows)
    diag.write_json(output_dir / "prior.json", diag.json_ready(prior.to_json()))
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
    parser = argparse.ArgumentParser(description="Stage 5 ML gate: baud-rate physics against full-evaluator labels.")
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
    parser.add_argument("--check-selector", type=Path, default=None, help="Stage 2 selector run: check that four-setting matches it")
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
        help=f"{QUICK_SCENARIOS_PER_FAMILY} scenario per family, profiles {','.join(QUICK_PROFILES)}, "
        f"a prior from {QUICK_PRIOR_COUNT} links; not for analysis",
    )
    args = parser.parse_args(argv)
    # A full run must name its folder, so its results never land in data/ by accident.
    if args.output is None and not args.quick:
        parser.error("--output is required (a new folder, for example in your scratch space)")
    output = args.output or DEFAULT_QUICK_OUTPUT
    # Profiles: as given, else P1 and P4 in quick mode, else all four.
    profiles = args.profiles or (QUICK_PROFILES if args.quick else tuple(RECEIVER_PROFILES))
    print(f"ML gate: {len(args.labels)} label runs, profiles {','.join(profiles)}, {args.workers} workers -> {output}", flush=True)
    summary = run_ml_gate(
        output,
        args.labels,
        profiles=profiles,
        workers=args.workers,
        quick=args.quick,
        progress=lambda line: print(line, flush=True),
        resume=args.resume,
        selector_run=args.check_selector,
    )
    # Short console summary: the gate per profile; the full tables are in report.md.
    gate = summary["gate"]
    for profile, value in gate["per_profile"].items():
        print(f"{profile}: mean regret {stage1a._fmt(value['mean_regret_db'], 3)} dB -> ML {'open' if value['ml_open'] else 'closed'}")
    verdict = "stop ML (every profile closed)" if gate["stop_ml"] else f"ML open for {', '.join(gate['open_profiles'])}"
    print(f"Stage 5 ML gate: {verdict}. Report: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
