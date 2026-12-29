"""Catalog-range probe: would CTLE stages with more peaking than the v2 catalog help?

Why this probe exists. In the Stage 1a diagnostic the best candidate mostly
uses code 0 of the low stage: the lowest zero of the catalog, so the strongest
peaking. For P1 and P4, moving one code inward from that edge loses about
0.2-0.3 dB on average (ctle_v2_analysis, section 6). A score that still rises
at the edge of the catalog suggests that a setting beyond the edge would be
better. This probe measures how much better.

What it measures:

* Every stage (low, mid, high) gets extra codes below code 0. The stage's zero
  ladder continues downward with its average step (a quarter of the v1 range),
  with the same two poles: code -1 is one step below code 0, code -2 two steps.
  A lower zero gives more peaking. Codes 0..4 are the unchanged v1 settings,
  so the 625 candidates of the v2 catalog are part of the probe catalog. The
  shelf is not extended.
* With the default 2 extra codes the probe catalog has 5 x 7 x 7 x 7 = 1715
  candidates. The v2 evaluator measures every one of them for the chosen
  profiles (default P1 and P4, the two with the largest edge steps) in the 24
  declared scenarios of the Stage 1a diagnostic, with the same random streams.
* Range gain, per scenario: the best score of the extended catalog minus the
  best score of the 625-candidate catalog. The catalogs are nested, so the
  gain is never negative.

Decision rule, fixed before the run: if the mean range gain with all extra
codes reaches 0.2 dB for at least one profile, Stage 1b widens the stages
(codes 0..4 stay identical to v1; the new codes go below them). Otherwise the
catalog stays as it is and the limit is recorded.

Outputs, in a new directory:

* candidate_scores.csv and manifest.json, in the Stage 1a format, so
  serdes_sim.ctle_v2_analysis can analyze a probe run too;
* probe_summary.json: range gains, codes of the best candidates, the decision
  and the optional consistency check;
* report.md: the same as tables. Read this first.

Usage (the output directory must not exist yet):

    python -m serdes_sim.ctle_v2_range_probe --output data/ml_equalizer/v2-catalog-range-probe \
        --check-against data/ml_equalizer/v2-stage1a-diagnostic

--check-against compares the 625 shared candidates with a Stage 1a run made
with the same settings. Equal scores show that the probe measured exactly what
Stage 1a measured, so the two runs can be read together.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import ctle_v2_diagnostic as diagnostic
from .ctle_benchmark_v2 import (
    RECEIVER_PROFILES,
    CandidateEvaluationV2,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    CtleV2Evaluator,
)
from .ctle_cascade import CtleStageSetting, ThreeStageCtle
from .ctle_cascade_v2 import DEFAULT_SHELF_ZERO, CtleV2Candidate, ctle_v2_catalog
from .ctle_v2_analysis import (
    CONTROL_NAMES,
    DEFAULT_OPERATIONAL_FLOOR_DB,
    DiagnosticRun,
    edge_steps,
    finite_difference,
    finite_mean,
    json_ready,
    load_run,
    oracle_columns,
)
from .ctle_v2_diagnostic import describe

# Version of this probe's catalog extension, metrics and decision rule. Change it
# whenever one of them changes, so results from different definitions cannot be mixed.
PROBE_VERSION = "v2-catalog-range-probe-v1"

# Default output folders (both under data/, which is not committed).
DEFAULT_OUTPUT = Path("data/ml_equalizer/v2-catalog-range-probe")
DEFAULT_QUICK_OUTPUT = Path("data/ml_equalizer/v2-catalog-range-probe-quick")

# P1 and P4 lost the most when moving inward from the strong-peaking edge in Stage 1a.
DEFAULT_PROFILES = ("P1", "P4")

# Stronger codes added below code 0 in every stage: codes -1 and -2.
DEFAULT_EXTRA_CODES = 2

# Decision threshold on the mean range gain, fixed before the run (see the module docstring).
RANGE_GAIN_THRESHOLD_DB = 0.2

# The consistency check accepts score differences up to this size: floating-point
# noise only. The evaluator is deterministic, so equal settings give equal scores.
CHECK_TOLERANCE_DB = 1e-6

# The stages that get extra codes, in the order of the candidate codes; the shelf
# (CONTROL_NAMES[0]) keeps its five codes.
STAGE_NAMES = CONTROL_NAMES[1:]

# Output files written besides candidate_scores.csv and manifest.json.
SUMMARY_NAME = "probe_summary.json"
REPORT_NAME = "report.md"

# Signature of the function that measures one profile in one scenario: profile
# name, scenario, evaluator settings and the number of extra codes. It returns
# one evaluation per probe candidate, in catalog order. Tests pass a fake one.
Measure = Callable[[str, CtleScenarioV2, CtleBenchmarkV2Config, int], Sequence[CandidateEvaluationV2]]


@dataclass(frozen=True)
class ExtendedStageSetting(CtleStageSetting):
    """A stage setting below code 0: more peaking than any v1 setting of that stage.

    The same fields as CtleStageSetting (code, zero and two poles, in
    cycles/UI), but the code is negative: -1 is one zero step below code 0,
    -2 two steps. Because it is a subclass, the v2 receiver response and the
    candidate IDs (for example ctle-S1-L-2-M0-H3) work without any change.
    """

    def __post_init__(self) -> None:
        # Only negative codes: codes 0..4 are the v1 settings, which stay CtleStageSetting
        # objects. (The parent check is replaced, because it rejects every negative code.)
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index >= 0:
            raise ValueError("an extended stage setting needs a negative integer code")
        # NaN or infinite frequencies would silently break the filters.
        if not np.isfinite((self.fz, self.fp1, self.fp2)).all():
            raise ValueError("CTLE frequencies must be finite")
        # The zero comes first, then the two poles: that shape gives peaking. A ladder
        # extended too far would push the zero to 0 Hz or below, which this rejects.
        if not 0 < self.fz < self.fp1 < self.fp2:
            raise ValueError("CTLE frequencies must satisfy 0 < fz < fp1 < fp2")


# ------------------------------------------------------------------- catalog
def v2_settings(shelf_zero: float = DEFAULT_SHELF_ZERO) -> dict[str, tuple]:
    """The settings of each control in the v2 catalog, by code from 0 up: shelf, low, mid, high.

    Taken from ctle_v2_catalog itself, so the probe can never drift from it.
    """
    catalog = ctle_v2_catalog(shelf_zero)
    settings = {}
    for position, name in enumerate(CONTROL_NAMES):
        # Every distinct setting of this control, keyed by its code.
        by_code = {}
        for candidate in catalog:
            # The candidate's four settings, in the order of CONTROL_NAMES.
            parts = (candidate.shelf, candidate.ctle.low, candidate.ctle.mid, candidate.ctle.high)
            by_code[parts[position].index] = parts[position]
        # Sorted by code: 0, 1, 2, 3, 4.
        settings[name] = tuple(by_code[code] for code in sorted(by_code))
    return settings


def extended_stage_settings(settings: Sequence[CtleStageSetting], extra_codes: int) -> tuple[CtleStageSetting, ...]:
    """One stage's settings with `extra_codes` stronger settings added below code 0.

    The new zeros continue the v1 ladder downward with its average step,
    (last zero - first zero) / (number of steps); the poles stay the same.
    Returned from the strongest code (-extra_codes) to the weakest one (4).
    """
    # At least one extra code; booleans would pass as 0 or 1, so they are rejected.
    if isinstance(extra_codes, bool) or not isinstance(extra_codes, int) or extra_codes < 1:
        raise ValueError("extra_codes must be a positive integer")
    settings = tuple(settings)
    # The ladder must be one stage's codes 0, 1, 2, ... in order, with at least one step.
    if len(settings) < 2 or [setting.index for setting in settings] != list(range(len(settings))):
        raise ValueError("settings must be the codes 0, 1, 2, ... of one stage, in order")
    first = settings[0]
    # Average zero step of the ladder in cycles/UI (0.0075 for the v1 low stage).
    step = (settings[-1].fz - first.fz) / (len(settings) - 1)
    # Code -k sits k steps below code 0, with code 0's poles; the strongest code comes first.
    extension = tuple(
        ExtendedStageSetting(-k, first.fz - k * step, first.fp1, first.fp2) for k in range(extra_codes, 0, -1)
    )
    # The unchanged settings follow, so codes 0..4 are the exact v1 objects.
    return extension + settings


def range_probe_catalog(
    shelf_zero: float = DEFAULT_SHELF_ZERO,
    extra_codes: int = DEFAULT_EXTRA_CODES,
) -> tuple[CtleV2Candidate, ...]:
    """Every shelf setting with every extended low, mid and high setting.

    Order: shelf code first, then low, mid and high, each from its strongest
    code to its weakest. That is 5 x (5 + extra_codes)**3 candidates, 1715 with
    2 extra codes. The candidates with no stage below code 0 are the v2
    catalog, in the v2 catalog's own order.
    """
    settings = v2_settings(shelf_zero)
    # The three stages, each extended below code 0.
    stages = [extended_stage_settings(settings[name], extra_codes) for name in STAGE_NAMES]
    # Every combination; the shelf changes slowest, the high stage fastest.
    return tuple(
        CtleV2Candidate(shelf, ThreeStageCtle(low, mid, high))
        for shelf, low, mid, high in product(settings["shelf"], *stages)
    )


def is_v2_candidate(candidate: CtleV2Candidate) -> bool:
    """True if no stage uses an extra code, i.e. the candidate is in the 625-candidate v2 catalog."""
    # indices = (shelf, low, mid, high); the shelf codes are 0..4 in both catalogs.
    return min(candidate.indices[1:]) >= 0


def stage_ladders(shelf_zero: float = DEFAULT_SHELF_ZERO, extra_codes: int = DEFAULT_EXTRA_CODES) -> dict:
    """Code, zero and poles of every setting of each stage, strongest code first (for manifest.json)."""
    settings = v2_settings(shelf_zero)
    return {
        # asdict gives {"index": code, "fz": ..., "fp1": ..., "fp2": ...} per setting.
        stage: [asdict(setting) for setting in extended_stage_settings(settings[stage], extra_codes)]
        for stage in STAGE_NAMES
    }


def measure_scenario(
    profile_name: str,
    scenario: CtleScenarioV2,
    config: CtleBenchmarkV2Config,
    extra_codes: int = DEFAULT_EXTRA_CODES,
) -> tuple[CandidateEvaluationV2, ...]:
    """Measure every probe candidate for one profile in one scenario.

    Runs inside a worker process, so it builds its own evaluator. The results
    are in catalog order.
    """
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES[profile_name], config)
    # Channel, crosstalk sources and random streams, shared by all candidates.
    prepared = evaluator.prepare(scenario)
    catalog = range_probe_catalog(config.shelf_zero, extra_codes)
    return tuple(evaluator.evaluate(prepared, candidate) for candidate in catalog)


# ------------------------------------------------------------------ analysis
def decision_rule(threshold_db: float, extra_codes: int) -> str:
    """The decision rule as one sentence, for the summary, the manifest and the report."""
    # "1 extra code" or "2 extra codes".
    codes = f"{extra_codes} extra code{'' if extra_codes == 1 else 's'}"
    return (
        f"Widen the stages in Stage 1b if at least one profile's mean range gain with {codes} per stage is "
        f"{threshold_db:g} dB or more (codes 0..4 stay identical to v1, the new codes go below them); "
        "otherwise keep the catalog and record the limit"
    )


def profile_range(
    run: DiagnosticRun,
    profile: str,
    strongest: np.ndarray,
    extra_codes: int,
    floor_db: float = DEFAULT_OPERATIONAL_FLOOR_DB,
) -> dict:
    """Range gains, best-candidate codes and edges of one profile.

    strongest[j] is candidate j's lowest stage code (-extra_codes .. 4), so
    strongest >= 0 marks the v2 catalog and strongest >= -k the catalog with k
    extra codes per stage.
    """
    scores = run.profiles[profile].scores
    codes = run.codes
    # The 625-candidate v2 catalog and its best score in every scenario.
    in_v2 = strongest >= 0
    best_v2 = scores[:, in_v2].max(axis=1)
    # Best score with up to k extra codes in every stage, for k = 1 .. extra_codes.
    best_k = {k: scores[:, strongest >= -k].max(axis=1) for k in range(1, extra_codes + 1)}
    # Range gain per scenario (NaN where a catalog has no valid candidate).
    gains = {k: finite_difference(best_k[k], best_v2) for k in best_k}
    # Best of the whole probe catalog.
    best_all = best_k[extra_codes]

    # Only one stage extended: the other two stages keep codes 0..4.
    stage_codes = codes[:, 1:]
    one_stage = {}
    for position, stage in enumerate(STAGE_NAMES):
        # Candidates whose other two stages are both inside 0..4.
        others_in_range = np.delete(stage_codes, position, axis=1).min(axis=1) >= 0
        one_stage[stage] = finite_difference(scores[:, others_in_range].max(axis=1), best_v2)

    # Headroom over the v1 reference candidate, with the v2 catalog and with the probe catalog.
    reference = scores[:, run.reference_index]
    headroom_v2 = finite_difference(best_v2, reference)
    headroom_all = finite_difference(best_all, reference)

    # Column of the best candidate of the probe catalog (-1 without a valid candidate).
    oracle_col = oracle_columns(scores)
    has_best = oracle_col >= 0
    best_cols = oracle_col[has_best]
    # Column of the best v2 candidate: the best among the v2 columns, mapped back.
    v2_columns = np.flatnonzero(in_v2)
    v2_local = oracle_columns(scores[:, in_v2])
    v2_col = np.where(v2_local >= 0, v2_columns[np.maximum(v2_local, 0)], -1)

    # Codes of the best candidates, counted per stage, from the strongest code up.
    oracle_codes = {
        stage: {str(int(code)): int(np.sum(codes[best_cols, d] == code)) for code in np.unique(codes[:, d])}
        for d, stage in enumerate(STAGE_NAMES, start=1)
    }
    # Edges of the probe catalog; the first code of each stage is now -extra_codes.
    edges = edge_steps(scores, codes, oracle_col)

    # Links near the operational floor: kept if the v2 catalog already reaches it,
    # "rescued" if only the probe catalog does.
    operational = np.isfinite(best_v2) & (best_v2 >= floor_db)
    rescued = ~operational & np.isfinite(best_all) & (best_all >= floor_db)

    # Means per loss level, in the grid's own order.
    losses = list(dict.fromkeys(level["loss"] for level in run.levels))
    by_loss = {}
    for loss in losses:
        # The scenarios at this loss level.
        at_loss = np.array([level["loss"] == loss for level in run.levels])
        by_loss[loss] = {
            "scenarios": int(at_loss.sum()),
            "range_gain_db": {str(k): finite_mean(gains[k][at_loss]) for k in gains},
            "headroom_v2_db": finite_mean(headroom_v2[at_loss]),
            "headroom_extended_db": finite_mean(headroom_all[at_loss]),
        }

    # One record per scenario, for further analysis from probe_summary.json.
    scenarios = []
    for i, scenario_id in enumerate(run.scenario_ids):
        scenarios.append(
            {
                "scenario_id": scenario_id,
                **run.levels[i],
                "best_v2_id": run.candidate_ids[v2_col[i]] if v2_col[i] >= 0 else None,
                "best_v2_db": best_v2[i],
                "best_id": run.candidate_ids[oracle_col[i]] if oracle_col[i] >= 0 else None,
                "best_db": best_all[i],
                "range_gain_db": {str(k): gains[k][i] for k in gains},
                "range_gain_one_stage_db": {stage: one_stage[stage][i] for stage in STAGE_NAMES},
            }
        )

    return {
        "range_gain_db": {str(k): describe(gains[k]) for k in gains},
        "range_gain_one_stage_db": {stage: describe(one_stage[stage]) for stage in STAGE_NAMES},
        "headroom_v2_db": describe(headroom_v2),
        "headroom_extended_db": describe(headroom_all),
        "scenarios_with_a_best": int(has_best.sum()),
        # Best candidates that use a code below 0 in at least one stage.
        "best_uses_extension": int(np.sum(strongest[best_cols] < 0)),
        "oracle_codes": oracle_codes,
        "edges": {stage: edges[stage] for stage in STAGE_NAMES},
        "operational": {
            "floor_db": float(floor_db),
            "scenarios": int(operational.sum()),
            "range_gain_db": describe(gains[extra_codes][operational]),
            "reach_floor_only_with_extension": int(rescued.sum()),
        },
        "by_loss": by_loss,
        "scenarios": scenarios,
    }


def range_summary(
    run: DiagnosticRun,
    threshold_db: float = RANGE_GAIN_THRESHOLD_DB,
    floor_db: float = DEFAULT_OPERATIONAL_FLOOR_DB,
) -> dict:
    """Everything probe_summary.json holds except the consistency check, as plain JSON values."""
    # The lowest stage code of every candidate; the shelf (column 0) is not extended.
    strongest = run.codes[:, 1:].min(axis=1)
    # Number of extra codes in this catalog: the depth of its lowest code below 0.
    extra_codes = int(-strongest.min())
    if extra_codes < 1:
        raise ValueError(f"{run.path}: no stage has a code below 0, so this is not a range-probe run")
    profiles = {name: profile_range(run, name, strongest, extra_codes, floor_db) for name in run.profiles}
    # The decision uses the mean gain with all extra codes, per profile.
    means = {name: item["range_gain_db"][str(extra_codes)]["mean"] for name, item in profiles.items()}
    widen = any(value is not None and value >= threshold_db for value in means.values())
    return json_ready(
        {
            "probe_version": PROBE_VERSION,
            "run": {
                "path": str(run.path),
                "benchmark_id": run.manifest["benchmark_id"],
                "trainer": run.manifest["evaluator_config"]["trainer"],
                "quick": bool(run.manifest["quick"]),
                "scenarios": len(run.scenario_ids),
                "profiles": list(run.profiles),
                "reference_id": run.manifest["catalog"]["reference_id"],
            },
            "extra_codes": extra_codes,
            "candidates": len(run.candidate_ids),
            "v2_candidates": int(np.sum(strongest >= 0)),
            "decision": {
                "rule": decision_rule(threshold_db, extra_codes),
                "threshold_db": float(threshold_db),
                "mean_range_gain_db": means,
                "widen": widen,
            },
            "profiles": profiles,
        }
    )


def consistency_check(run: DiagnosticRun, main: DiagnosticRun, tolerance_db: float = CHECK_TOLERANCE_DB) -> dict:
    """Compare the candidates the probe shares with a Stage 1a run (normally all 625 of the v2 catalog).

    With the same benchmark, evaluator settings, receiver profiles and
    scenarios, every shared candidate must score the same in both runs: the
    evaluator is deterministic and all candidates of a scenario use the same
    streams. The check is skipped when one of those differs (for example a
    quick probe against the full Stage 1a run), because the scores then
    differ by design.
    """
    result = {"path": str(main.path), "tolerance_db": float(tolerance_db)}
    # What the two runs have in common.
    profiles = [name for name in run.profiles if name in main.profiles]
    scenario_ids = [scenario_id for scenario_id in run.scenario_ids if scenario_id in main.scenario_ids]
    main_column = {candidate_id: k for k, candidate_id in enumerate(main.candidate_ids)}
    # (column here, column there) of every shared candidate.
    shared = [(j, main_column[c]) for j, c in enumerate(run.candidate_ids) if c in main_column]
    if not (profiles and scenario_ids and shared):
        return {**result, "status": "skipped", "reason": "the runs share no profile, scenario or candidate"}

    # Settings that must agree, or the scores differ by design.
    differences = []
    if run.manifest["benchmark_id"] != main.manifest["benchmark_id"]:
        differences.append("benchmark")
    if run.manifest["evaluator_config"] != main.manifest["evaluator_config"]:
        differences.append("evaluator settings")
    if any(run.manifest["profiles"][name] != main.manifest["profiles"][name] for name in profiles):
        differences.append("receiver profiles")
    # Scenario definitions (levels, noise, crosstalk, seed) by ID.
    here_defs = {item["scenario_id"]: item for item in run.manifest["scenarios"]}
    main_defs = {item["scenario_id"]: item for item in main.manifest["scenarios"]}
    if any(here_defs[scenario_id] != main_defs[scenario_id] for scenario_id in scenario_ids):
        differences.append("scenario definitions")
    if differences:
        return {**result, "status": "skipped", "reason": "the runs differ in: " + ", ".join(differences)}

    # Rows and columns of the shared cells in both runs.
    rows_here = [run.scenario_ids.index(scenario_id) for scenario_id in scenario_ids]
    rows_main = [main.scenario_ids.index(scenario_id) for scenario_id in scenario_ids]
    columns_here = [j for j, _ in shared]
    columns_main = [k for _, k in shared]
    largest = 0.0
    differing = 0
    validity_mismatches = 0
    for name in profiles:
        # The shared scores of this profile, as two equal-shaped matrices.
        here = run.profiles[name].scores[np.ix_(rows_here, columns_here)]
        there = main.profiles[name].scores[np.ix_(rows_main, columns_main)]
        # A candidate that is valid in one run and invalid in the other is a mismatch too.
        validity_mismatches += int(np.count_nonzero(np.isfinite(here) != np.isfinite(there)))
        # Size of every difference between two valid scores.
        delta = np.abs(finite_difference(here, there))
        delta = delta[np.isfinite(delta)]
        if delta.size:
            largest = max(largest, float(delta.max()))
            differing += int(np.count_nonzero(delta > tolerance_db))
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


# ------------------------------------------------------------------- output
def probe_manifest(
    profiles: Sequence[str],
    scenarios: Sequence[diagnostic.DiagnosticScenario],
    config: CtleBenchmarkV2Config,
    catalog: Sequence[CtleV2Candidate],
    extra_codes: int,
    quick: bool,
    threshold_db: float = RANGE_GAIN_THRESHOLD_DB,
) -> dict:
    """manifest.json of a probe run: the Stage 1a manifest, with the probe's catalog and rule."""
    manifest = diagnostic.build_manifest(profiles, scenarios, config, catalog, quick)
    # A probe run must never be mistaken for a Stage 1a run.
    manifest["diagnostic_version"] = PROBE_VERSION
    # build_manifest counts every shelf-off candidate as v1; here the stages must also be in 0..4.
    in_v2 = [is_v2_candidate(candidate) for candidate in catalog]
    manifest["catalog"]["v1_candidates"] = sum(
        1 for candidate, inside in zip(catalog, in_v2) if inside and candidate.shelf.index == 0
    )
    manifest["catalog"]["v2_candidates"] = sum(in_v2)
    # How the stages were extended, and the rule the results are judged by.
    manifest["probe"] = {
        "extra_codes": extra_codes,
        "extension": (
            "each stage's zero ladder continues below code 0 with the stage's average step; the poles stay the same"
        ),
        "stages": stage_ladders(config.shelf_zero, extra_codes),
        "range_gain_threshold_db": threshold_db,
        "decision_rule": decision_rule(threshold_db, extra_codes),
    }
    # The probe's own metric definitions replace the diagnostic's gate and search notes.
    manifest["metrics"] = {
        "range_gain": "best score of the extended catalog minus best score of the 625-candidate v2 catalog, per scenario",
        "range_gain_one_stage": "the same with only one stage extended; the other two keep codes 0..4",
        "operational_floor_db": DEFAULT_OPERATIONAL_FLOOR_DB,
    }
    return manifest


def _fmt(value, digits: int = 2) -> str:
    """A number for the report, or "n/a" if it is missing."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    text = f"{value:.{digits}f}"
    # A tiny negative value would print as "-0.00"; show it as "0.00".
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def _triple(stats: dict, keys: Sequence[str]) -> str:
    """Several statistics of one describe() result, joined with " / "."""
    return " / ".join(_fmt(stats[key]) for key in keys)


def render_report(summary: dict, manifest: dict) -> str:
    """report.md: the decision first, then the tables behind it."""
    config = manifest["evaluator_config"]
    extra = summary["extra_codes"]
    decision = summary["decision"]
    profiles = summary["profiles"]
    names = list(profiles)
    reference_id = summary["run"]["reference_id"]
    # Extra-code counts 1 .. extra, as they appear in the JSON keys.
    counts = [str(k) for k in range(1, extra + 1)]
    # First and last code of every stage, e.g. -2 and 4.
    ladder = manifest["probe"]["stages"][STAGE_NAMES[0]]
    first, last = ladder[0]["index"], ladder[-1]["index"]
    floor = profiles[names[0]]["operational"]["floor_db"]

    lines = [
        "# Catalog-range probe: would stronger CTLE peaking help?",
        "",
        f"Benchmark `{manifest['benchmark_id']}`, probe `{manifest['diagnostic_version']}`, trainer "
        f"`{config['trainer']}`, {config['adaptation_symbols']:,} training and {config['measurement_symbols']:,} "
        f"measurement symbols per candidate, {len(manifest['scenarios'])} scenarios, {summary['candidates']} "
        f"candidates ({summary['v2_candidates']} of them form the v2 catalog), profiles {', '.join(names)}.",
        "",
    ]
    # Quick runs only check the command; say so at the top.
    if manifest["quick"]:
        lines += [
            "**Quick run:** few scenarios and short streams, to check that the command works. "
            "Do not use these numbers for the decision.",
            "",
        ]

    # The extension codes.
    lines += [
        "## Extension codes",
        "",
        "Each stage's zero ladder continues below code 0 with the stage's average step; the two poles stay the "
        "same. A lower zero gives more peaking. Codes 0..4 are the unchanged v1 settings, and the shelf keeps its "
        "five codes.",
        "",
        f"| Stage | Poles (cycles/UI) | Zero per code, {first} to {last} (cycles/UI) |",
        "|---|---|---|",
    ]
    for stage in STAGE_NAMES:
        settings = manifest["probe"]["stages"][stage]
        poles = f"{settings[0]['fp1']:g}, {settings[0]['fp2']:g}"
        zeros = " / ".join(f"{item['fz']:.4f}" for item in settings)
        lines.append(f"| {stage.capitalize()} | {poles} | {zeros} |")

    # The decision.
    lines += [
        "",
        "## Decision",
        "",
        "Range gain: the best score of the extended catalog minus the best score of the 625-candidate v2 catalog, "
        "per scenario. It is never negative, because the v2 catalog is part of the extended one.",
        "",
        decision["rule"] + ".",
        "",
        "| Profile | "
        + " | ".join(f"Range gain, {k} extra code{'' if k == '1' else 's'}: mean / p95 / max (dB)" for k in counts)
        + f" | Headroom over `{reference_id}`, 625 / extended, mean (dB) |",
        "|---|" + "---|" * len(counts) + "---|",
    ]
    for name in names:
        item = profiles[name]
        gains = " | ".join(_triple(item["range_gain_db"][k], ("mean", "p95", "max")) for k in counts)
        headroom = f"{_fmt(item['headroom_v2_db']['mean'])} / {_fmt(item['headroom_extended_db']['mean'])}"
        lines.append(f"| {name} | {gains} | {headroom} |")
    verdict = "widen the stages in Stage 1b" if decision["widen"] else "keep the catalog and record the limit"
    lines += ["", f"**Decision: {verdict}.**", ""]

    # Which stage needs the range.
    lines += [
        "## Which stage needs the range",
        "",
        f"Range gain with only one stage extended ({extra} extra codes), the other two kept in codes 0..4, "
        "mean / max (dB). The gains of single stages do not add up, because the stages interact.",
        "",
        "| Profile | " + " | ".join(stage.capitalize() for stage in STAGE_NAMES) + " |",
        "|---|" + "---|" * len(STAGE_NAMES),
    ]
    for name in names:
        one_stage = profiles[name]["range_gain_one_stage_db"]
        lines.append(f"| {name} | " + " | ".join(_triple(one_stage[stage], ("mean", "max")) for stage in STAGE_NAMES) + " |")

    # By channel loss.
    lines += [
        "",
        "## By channel loss",
        "",
        "Means over the scenarios at each loss level (dB).",
        "",
        "| Profile | Loss (dB) | "
        + " | ".join(f"Range gain, {k} extra" for k in counts)
        + " | Headroom, 625 | Headroom, extended |",
        "|---|---|" + "---|" * len(counts) + "---|---|",
    ]
    for name in names:
        for loss, item in profiles[name]["by_loss"].items():
            gains = " | ".join(_fmt(item["range_gain_db"][k]) for k in counts)
            lines.append(
                f"| {name} | {loss} | {gains} | {_fmt(item['headroom_v2_db'])} | {_fmt(item['headroom_extended_db'])} |"
            )

    # Where the best candidates sit.
    lines += [
        "",
        "## Where the best candidates of the extended catalog sit",
        "",
        f"Number of scenarios with each code, from code {first} to {last}.",
        "",
        "| Profile | Best uses a code below 0 | "
        + " | ".join(f"{stage.capitalize()} ({first}..{last})" for stage in STAGE_NAMES)
        + " |",
        "|---|---|" + "---|" * len(STAGE_NAMES),
    ]
    for name in names:
        item = profiles[name]
        cells = " | ".join(" / ".join(str(n) for n in item["oracle_codes"][stage].values()) for stage in STAGE_NAMES)
        lines.append(f"| {name} | {item['best_uses_extension']} / {item['scenarios_with_a_best']} | {cells} |")
    lines += [
        "",
        f"At the new edge (code {first}): the number of scenarios whose best candidate uses it, and the mean eye "
        "SNR lost by moving that stage one code inward (dB). A large step means the score is still rising at the "
        "new edge, so even more peaking might help.",
        "",
        "| Profile | " + " | ".join(stage.capitalize() for stage in STAGE_NAMES) + " |",
        "|---|" + "---|" * len(STAGE_NAMES),
    ]
    for name in names:
        edges = profiles[name]["edges"]
        cells = " | ".join(
            f"{edges[stage]['first']['count']}, {_fmt(edges[stage]['first']['mean_step_db'])}" for stage in STAGE_NAMES
        )
        lines.append(f"| {name} | {cells} |")

    # Links near the operational floor.
    lines += [
        "",
        "## Links near the operational floor",
        "",
        f"With Gaussian noise, an eye SNR of {DEFAULT_OPERATIONAL_FLOOR_DB:g} dB is a pre-FEC BER of about 1.5e-4 "
        "(the KP4 FEC limit is 2.4e-4).",
        "",
        f"| Profile | Scenarios at or above {floor:g} dB with the 625 catalog | Range gain over those, mean / max (dB) "
        f"| Scenarios that reach {floor:g} dB only with the extension |",
        "|---|---|---|---|",
    ]
    for name in names:
        item = profiles[name]["operational"]
        lines.append(
            f"| {name} | {item['scenarios']} / {summary['run']['scenarios']} | "
            f"{_triple(item['range_gain_db'], ('mean', 'max'))} | {item['reach_floor_only_with_extension']} |"
        )

    # Consistency with the Stage 1a run.
    check = summary.get("consistency")
    lines += ["", "## Consistency with the Stage 1a run", ""]
    if check is None:
        lines.append("Not run (no `--check-against`).")
    elif check["status"] == "skipped":
        lines.append(f"Skipped: {check['reason']} (`{check['path']}`).")
    else:
        lines.append(
            f"**{check['status']}**: {check['candidates']} shared candidates in {check['scenarios']} scenarios for "
            f"{', '.join(check['profiles'])}, compared with `{check['path']}`. Largest score difference "
            # ":.2g" prints 0 as "0" and small values as, for example, "3e-07".
            f"{check['max_abs_delta_db']:.2g} dB; {check['differing_scores']} scores differ by more than "
            f"{check['tolerance_db']:g} dB; {check['validity_mismatches']} candidates are valid in one run only."
        )

    lines += [
        "",
        "## Notes",
        "",
        "- All candidates of a scenario share its random streams (common random numbers), so the range gain "
        "compares candidates on identical data.",
        "- Choosing the best of more candidates favors one whose score came out high by chance (the winner's "
        "curse). The sampling error of one score is a few hundredths of a dB at 50,000 measurement symbols, and "
        "the shared streams make the errors of neighboring candidates largely common, so this bias is far below "
        "the threshold.",
        "- `python -m serdes_sim.ctle_v2_analysis <this directory>` analyzes the probe catalog like a Stage 1a run. "
        "Its `--compare` needs the same catalog in both runs; use this command's `--check-against` to compare "
        "with Stage 1a instead.",
        "- Per-scenario values are in `probe_summary.json`; every candidate is in `candidate_scores.csv`.",
        "",
    ]
    return "\n".join(lines)


def _csv_cell(value):
    """Write NaN and infinities as empty cells, like the Stage 1a candidate_scores.csv."""
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return ""
    return value


def write_candidate_scores(path: Path, rows: Sequence[dict]) -> None:
    """candidate_scores.csv with the Stage 1a columns; mode "x" refuses to overwrite."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=diagnostic.CANDIDATE_FIELDS)
        writer.writeheader()
        writer.writerows({field: _csv_cell(row[field]) for field in diagnostic.CANDIDATE_FIELDS} for row in rows)


def write_json(path: Path, content, sort_keys: bool = False) -> None:
    """One JSON file; allow_nan=False makes sure no NaN slips into it."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, sort_keys=sort_keys, allow_nan=False)
        stream.write("\n")


# ---------------------------------------------------------------------- run
def run_range_probe(
    output_dir: str | Path,
    profiles: Sequence[str] = DEFAULT_PROFILES,
    config: CtleBenchmarkV2Config = CtleBenchmarkV2Config(trainer="ls"),
    scenarios: Sequence[diagnostic.DiagnosticScenario] | None = None,
    extra_codes: int = DEFAULT_EXTRA_CODES,
    workers: int = 1,
    quick: bool = False,
    check_against: str | Path | None = None,
    threshold_db: float = RANGE_GAIN_THRESHOLD_DB,
    measure: Measure = measure_scenario,
    progress: Callable[[str], None] | None = print,
) -> dict:
    """Measure the probe catalog for every profile and scenario, write the outputs, return the summary."""
    output_dir = Path(output_dir)
    # Fail before any work if the results could not be written.
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    # Profiles must be known and listed once.
    profiles = tuple(profiles)
    if not profiles or len(set(profiles)) != len(profiles) or any(p not in RECEIVER_PROFILES for p in profiles):
        raise ValueError(f"profiles must be distinct names from {tuple(RECEIVER_PROFILES)}")
    # Default to the Stage 1a grid; scenario IDs must be unique.
    scenarios = diagnostic.diagnostic_scenarios(config) if scenarios is None else tuple(scenarios)
    if not scenarios or len({item.scenario_id for item in scenarios}) != len(scenarios):
        raise ValueError("scenarios must be non-empty with unique IDs")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    # The run to check against must exist now, not after the measurements.
    if check_against is not None and not (Path(check_against) / "manifest.json").is_file():
        raise FileNotFoundError(f"no diagnostic run at {check_against} (manifest.json not found)")

    # The probe catalog; building it also checks extra_codes.
    catalog = range_probe_catalog(config.shelf_zero, extra_codes)
    catalog_ids = tuple(candidate.candidate_id for candidate in catalog)
    # Which candidates form the v2 catalog, for the progress lines.
    in_v2 = np.array([is_v2_candidate(candidate) for candidate in catalog])
    # One task per profile and scenario; each measures the whole probe catalog.
    tasks = [(profile, item) for profile in profiles for item in scenarios]
    results: dict[tuple[str, str], tuple[CandidateEvaluationV2, ...]] = {}
    start = time.perf_counter()

    def record(done: int, profile: str, item: diagnostic.DiagnosticScenario, evaluations) -> None:
        # The worker must return the whole probe catalog, in catalog order.
        evaluations = tuple(evaluations)
        if tuple(result.candidate_id for result in evaluations) != catalog_ids:
            raise RuntimeError(f"{profile} {item.scenario_id}: results do not match the probe catalog")
        results[(profile, item.scenario_id)] = evaluations
        if progress is None:
            return
        # One progress line: the best candidate and its gain over the v2 catalog.
        scores = diagnostic.candidate_scores({r.candidate_id: r for r in evaluations}, catalog_ids)
        best = diagnostic.best_index(scores, catalog_ids)
        if best is None:
            text = "no valid candidate"
        else:
            gain = float(finite_difference(scores[best], scores[in_v2].max()))
            text = f"best {catalog_ids[best]} {scores[best]:.2f} dB, {gain:+.2f} dB over the 625 catalog"
        minutes = (time.perf_counter() - start) / 60
        progress(f"[{done}/{len(tasks)}] {profile} {item.scenario_id}: {text} ({minutes:.1f} min)")

    if workers == 1:
        # In-process: simplest to debug, and what the tests use.
        for done, (profile, item) in enumerate(tasks, start=1):
            record(done, profile, item, measure(profile, item.scenario, config, extra_codes))
    else:
        # Worker processes; results are stored by key, so completion order does not matter.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(measure, profile, item.scenario, config, extra_codes): (profile, item)
                for profile, item in tasks
            }
            for done, future in enumerate(as_completed(futures), start=1):
                profile, item = futures[future]
                record(done, profile, item, future.result())

    # The measurements first: they are the expensive part, so they are kept even
    # if a later step fails.
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = diagnostic.candidate_rows(results, profiles, scenarios, catalog)
    for row in rows:
        # candidate_rows marks every shelf-off row as v1; the stages must also be in 0..4.
        row["in_v1_catalog"] = row["shelf_code"] == 0 and min(row["low_code"], row["mid_code"], row["high_code"]) >= 0
    write_candidate_scores(output_dir / "candidate_scores.csv", rows)
    manifest = probe_manifest(profiles, scenarios, config, catalog, extra_codes, quick, threshold_db)
    # Sorted keys, like the Stage 1a manifest.json.
    write_json(output_dir / "manifest.json", manifest, sort_keys=True)

    # Analyze what was written, with the same loader as ctle_v2_analysis.
    run = load_run(output_dir)
    summary = range_summary(run, threshold_db)
    # The optional check against a Stage 1a run (None when not asked for).
    summary["consistency"] = None if check_against is None else json_ready(consistency_check(run, load_run(check_against)))
    write_json(output_dir / SUMMARY_NAME, summary)
    with (output_dir / REPORT_NAME).open("x", encoding="utf-8") as stream:
        stream.write(render_report(summary, manifest))
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Catalog-range probe of benchmark ml-equalizer-3stage-sim-v2: would CTLE stages with more "
            "peaking than the 625-candidate catalog help?"
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"new output directory, must not exist (default {DEFAULT_OUTPUT}, or {DEFAULT_QUICK_OUTPUT} with --quick)",
    )
    parser.add_argument(
        "--profiles",
        type=diagnostic.parse_profiles,
        default=DEFAULT_PROFILES,
        help="comma-separated receiver profiles (default P1,P4)",
    )
    parser.add_argument(
        "--extra-codes",
        type=int,
        default=DEFAULT_EXTRA_CODES,
        help=f"stronger codes added below code 0 in every stage (default {DEFAULT_EXTRA_CODES}: 1715 candidates)",
    )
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
        help="a Stage 1a run with the same settings; the candidates both runs share must have equal scores",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            f"{len(diagnostic.QUICK_SCENARIO_IDS)} scenarios and {diagnostic.QUICK_SYMBOLS:,} symbols, "
            "to check the command; not for the decision"
        ),
    )
    args = parser.parse_args(argv)

    # The Stage 1a settings: least-squares training and the benchmark's symbol
    # counts, or short streams in quick mode (exactly as ctle_v2_diagnostic does).
    symbols = diagnostic.QUICK_SYMBOLS if args.quick else CtleBenchmarkV2Config().adaptation_symbols
    config = CtleBenchmarkV2Config(trainer="ls", adaptation_symbols=symbols, measurement_symbols=symbols)
    # The Stage 1a grid, or its quick subset.
    scenarios = diagnostic.diagnostic_scenarios(config)
    if args.quick:
        scenarios = tuple(item for item in scenarios if item.scenario_id in diagnostic.QUICK_SCENARIO_IDS)
    output = args.output or (DEFAULT_QUICK_OUTPUT if args.quick else DEFAULT_OUTPUT)
    # Catalog size for the first console line (this also checks --extra-codes).
    size = len(range_probe_catalog(config.shelf_zero, args.extra_codes))

    print(
        f"{len(args.profiles)} profiles x {len(scenarios)} scenarios x {size} candidates, "
        f"trainer {config.trainer}, {args.workers} workers -> {output}",
        flush=True,
    )
    summary = run_range_probe(
        output,
        profiles=args.profiles,
        config=config,
        scenarios=scenarios,
        extra_codes=args.extra_codes,
        workers=args.workers,
        quick=args.quick,
        check_against=args.check_against,
        # Looked up here, not bound as a default, so tests can replace it.
        measure=measure_scenario,
        progress=lambda line: print(line, flush=True),
    )
    # Short result on the console; the tables are in report.md.
    for name, item in summary["profiles"].items():
        gains = ", ".join(
            f"{_fmt(item['range_gain_db'][str(k)]['mean'])} dB with {k} extra code{'' if k == 1 else 's'}"
            for k in range(1, summary["extra_codes"] + 1)
        )
        print(f"{name}: mean range gain {gains}")
    decision = summary["decision"]
    verdict = "widen the stages" if decision["widen"] else "keep the catalog"
    print(f"Decision: {verdict} (threshold {decision['threshold_db']:g} dB).")
    check = summary["consistency"]
    if check is not None:
        reason = f" ({check['reason']})" if check["status"] == "skipped" else ""
        print(f"Consistency with {check['path']}: {check['status']}{reason}.")
    print(f"Report: {output / REPORT_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
