"""Analysis of a Stage 1a diagnostic run (the output of ctle_v2_diagnostic).

The diagnostic's own report.md answers the gate question: does the CTLE
choice matter? This tool reads the same output directory and answers the
questions that come next:

1. Eye SNR levels: how good the links are in absolute terms.
2. Links that fail anyway: headroom and best-constant regret without the
   scenarios whose best candidate stays below an operational floor.
3. What drives the result: headroom, regret and shelf benefit per level of
   each scenario factor (loss, skin share, noise, crosstalk).
4. Constant policies: the regret of one CTLE for all links, and of lookup
   tables keyed by scenario factors, in-sample and leave-one-out.
5. Shelf: the regret with the shelf fixed at one code, the best score per
   shelf code, and the shelf code of the best candidate per channel.
6. Catalog position: the codes of the best candidates, and whether they sit
   at a catalog edge where a setting beyond the catalog might be better.
7. Score landscape: how many candidates come close to the best one, and how
   often noise and crosstalk change the best candidate of a channel.
8. Measurement health: invalid candidates, clock lock, LTP censoring,
   decision errors and sampling offsets.
9. Optional: a candidate-by-candidate comparison with a second run of the
   same grid, for example the NLMS run against the LS run.

Only candidate_scores.csv and manifest.json are read; nothing is measured
again. The results go to analysis.md (tables) and analysis.json (all numbers,
including one record per profile and scenario).

Usage:

    python -m serdes_sim.ctle_v2_analysis data/ml_equalizer/v2-stage1a-diagnostic
    python -m serdes_sim.ctle_v2_analysis data/ml_equalizer/v2-stage1a-diagnostic \
        --compare data/ml_equalizer/v2-stage1a-diagnostic-nlms
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import stats

from .ctle_v2_diagnostic import describe
from .eye import histogram_ltp

# Version of this analysis. Change it whenever a metric changes, so analysis
# files made with different definitions cannot be mixed.
ANALYSIS_VERSION = "v2-stage1a-analysis-v1"

# The four CTLE controls, in the order of the candidate codes
# (ctle-S{shelf}-L{low}-M{mid}-H{high}), and their candidate_scores.csv columns.
CONTROL_NAMES = ("shelf", "low", "mid", "high")
CODE_COLUMNS = ("shelf_code", "low_code", "mid_code", "high_code")

# Scenario factors as this analysis names them (see scenario_levels).
FACTOR_NAMES = ("loss", "skin", "noise", "crosstalk")

# Lookup-table policies: a short key, a title, and the factors that form the
# table key. No factor means one CTLE for every link (report.md's best constant).
POLICIES = (
    ("global", "One CTLE for all links", ()),
    ("loss", "Lookup by loss", ("loss",)),
    ("loss+skin", "Lookup by loss and skin share", ("loss", "skin")),
    ("loss+noise", "Lookup by loss and noise", ("loss", "noise")),
    ("loss+crosstalk", "Lookup by loss and crosstalk", ("loss", "crosstalk")),
)

# Operational floor on the best candidate's eye SNR. With Gaussian noise, a
# CMIS eye SNR of 11 dB gives a PAM4 pre-FEC BER of about 1.5e-4, just inside
# the KP4 FEC limit of 2.4e-4; a link below it fails with any CTLE.
DEFAULT_OPERATIONAL_FLOOR_DB = 11.0

# Distances below the best candidate (dB) for the near-optimal shares.
NEAR_OPTIMAL_DB = (0.25, 0.5, 1.0)

# The comparison also correlates the ranks of this run's best TOP_RANK candidates,
# because that is where a selection is decided.
TOP_RANK = 50

# How many of the largest score drops the comparison lists.
LARGEST_DROPS = 3

# The LTP is capped at this value when an eye's histogram valley is empty (an
# open eye). Read from histogram_ltp's default so the two always agree.
LTP_CAP_DB = float(inspect.signature(histogram_ltp).parameters["max_ltp_db"].default)

# Output file names.
MARKDOWN_NAME = "analysis.md"
JSON_NAME = "analysis.json"


@dataclass(frozen=True)
class ProfileData:
    """Every measurement of one receiver profile in one run, as matrices.

    Entry [i, j] of every matrix belongs to scenario i and candidate j, in the
    order of DiagnosticRun.scenario_ids and DiagnosticRun.candidate_ids.
    """

    scores: np.ndarray  # minimum eye SNR in dB; -inf where the measurement is invalid
    decision_errors: np.ndarray  # slicer decision errors in the measurement stream
    measured_symbols: np.ndarray  # symbols in the measurement stream
    sampling_offset_ui: np.ndarray  # clock-recovery sampling instant minus the pulse peak, in UI
    timing_locked: np.ndarray  # True where the clock recovery locked
    ltp_db: np.ndarray  # worst-eye LTP in dB; NaN where it is missing
    ltp_valid: np.ndarray  # True where the LTP histogram was valid


@dataclass(frozen=True)
class DiagnosticRun:
    """One diagnostic output directory, loaded into matrices."""

    path: Path  # the output directory
    manifest: dict  # manifest.json as written by the diagnostic
    scenario_ids: tuple[str, ...]  # matrix rows, in manifest order
    candidate_ids: tuple[str, ...]  # matrix columns, in ID order
    codes: np.ndarray  # (candidates, 4) integer codes: shelf, low, mid, high
    levels: tuple[dict[str, str], ...]  # factor levels of every row, e.g. {"loss": "12", ...}
    profiles: dict[str, ProfileData]  # per receiver profile, in manifest order

    @property
    def reference_index(self) -> int:
        """Column of the v1 reference candidate (ctle-S0-L2-M2-H2)."""
        return self.candidate_ids.index(self.manifest["catalog"]["reference_id"])


# ------------------------------------------------------------------- loading
def scenario_levels(item: dict) -> dict[str, str]:
    """Factor levels of one manifest scenario as short text, e.g. {"loss": "12", "skin": "0.35", ...}."""
    return {
        # ":g" drops trailing zeros, so 12.0 becomes "12" and 0.35 stays "0.35".
        "loss": f"{float(item['loss_db']):g}",
        "skin": f"{float(item['skin_fraction']):g}",
        "noise": str(item["noise"]),
        "crosstalk": str(item["crosstalk"]),
    }


def _number(text: str) -> float:
    """A CSV cell as a float. The diagnostic writes NaN and infinities as empty cells."""
    return float(text) if text != "" else np.nan


def load_run(path: str | Path) -> DiagnosticRun:
    """Read candidate_scores.csv and manifest.json of one diagnostic output directory."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    # Rows: the declared scenarios, in the manifest's order.
    scenario_ids = tuple(item["scenario_id"] for item in manifest["scenarios"])
    # Columns: the catalog sorted by ID. np.argmax then returns the smallest ID
    # among equal scores, which is the diagnostic's tie rule.
    candidate_ids = tuple(sorted(manifest["catalog"]["candidate_ids"]))
    # Positions of every scenario and candidate, to place each CSV row.
    row_of = {scenario_id: i for i, scenario_id in enumerate(scenario_ids)}
    column_of = {candidate_id: j for j, candidate_id in enumerate(candidate_ids)}
    shape = (len(scenario_ids), len(candidate_ids))
    profile_names = tuple(manifest["profiles"])
    # Without a profile there are no rows, so nothing to analyze.
    if not profile_names:
        raise ValueError(f"{path}: the manifest lists no receiver profile")
    # Empty matrices per profile; every cell must be filled from the CSV.
    matrices = {
        name: {
            "scores": np.full(shape, -np.inf),
            "decision_errors": np.zeros(shape, dtype=int),
            "measured_symbols": np.zeros(shape, dtype=int),
            "sampling_offset_ui": np.full(shape, np.nan),
            "timing_locked": np.zeros(shape, dtype=bool),
            "ltp_db": np.full(shape, np.nan),
            "ltp_valid": np.zeros(shape, dtype=bool),
        }
        for name in profile_names
    }
    # Which cells were filled, to detect missing rows.
    filled = {name: np.zeros(shape, dtype=bool) for name in profile_names}
    # The four codes of every candidate, read from its rows. Every candidate has
    # rows (checked below), so no candidate keeps these initial zeros. (Codes can
    # be negative: the catalog-range probe adds codes below 0.)
    codes = np.zeros((len(candidate_ids), len(CODE_COLUMNS)), dtype=int)

    with (path / "candidate_scores.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            profile = row["profile"]
            # Every row must belong to a declared profile, scenario and candidate.
            if profile not in matrices:
                raise ValueError(f"{path}: profile {profile} is not in the manifest")
            if row["scenario_id"] not in row_of or row["candidate_id"] not in column_of:
                raise ValueError(f"{path}: unknown scenario or candidate in row {row['scenario_id']} {row['candidate_id']}")
            i = row_of[row["scenario_id"]]
            j = column_of[row["candidate_id"]]
            cells = matrices[profile]
            # The selection score; an invalid measurement can never be chosen.
            score = _number(row["minimum_eye_snr_db"])
            valid = row["valid"] == "True" and np.isfinite(score)
            cells["scores"][i, j] = score if valid else -np.inf
            # The other per-candidate measurements.
            cells["decision_errors"][i, j] = int(row["decision_errors"])
            cells["measured_symbols"][i, j] = int(row["measured_symbols"])
            cells["sampling_offset_ui"][i, j] = _number(row["sampling_offset_ui"])
            cells["timing_locked"][i, j] = row["timing_locked"] == "True"
            cells["ltp_db"][i, j] = _number(row["ltp_minimum_eye_db"])
            cells["ltp_valid"][i, j] = row["ltp_valid"] == "True"
            filled[profile][i, j] = True
            # The codes are the same in every row of a candidate.
            codes[j] = [int(row[column]) for column in CODE_COLUMNS]

    # Every profile must have one row per scenario and candidate.
    for name in profile_names:
        missing = int(np.count_nonzero(~filled[name]))
        if missing:
            raise ValueError(f"{path}: profile {name} is missing {missing} of {filled[name].size} candidate rows")

    return DiagnosticRun(
        path=path,
        manifest=manifest,
        scenario_ids=scenario_ids,
        candidate_ids=candidate_ids,
        codes=codes,
        levels=tuple(scenario_levels(item) for item in manifest["scenarios"]),
        profiles={name: ProfileData(**matrices[name]) for name in profile_names},
    )


# ---------------------------------------------------------- basic operations
# finite_difference and finite_mean are public because ctle_v2_range_probe uses them too.
def finite_difference(a, b) -> np.ndarray:
    """a - b where both are finite and NaN elsewhere (no warnings for infinities)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    # Both operands must be finite for a meaningful difference.
    ok = np.isfinite(a) & np.isfinite(b)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    # Subtract only where ok; the other cells keep their NaN.
    np.subtract(a, b, out=out, where=ok)
    return out


def finite_mean(values) -> float | None:
    """Mean of the finite values, or None if there is none."""
    array = np.asarray(values, dtype=float)
    # NaN (undefined) and infinite (invalid) entries do not take part.
    finite = array[np.isfinite(array)]
    return float(finite.mean()) if finite.size else None


def _first_appearance(values) -> list:
    """The distinct values in the order they first appear (keeps the grid's natural order)."""
    return list(dict.fromkeys(values))


def oracle_columns(scores: np.ndarray) -> np.ndarray:
    """Column of the best candidate in every row; -1 where no candidate is valid.

    np.argmax returns the first maximum; with columns in ID order that is the
    smallest ID among equal scores, the same tie rule as the diagnostic.
    """
    # Column of the highest score in every row.
    best = np.argmax(scores, axis=1)
    # A row whose highest score is -inf has no valid candidate at all.
    return np.where(np.isfinite(scores.max(axis=1)), best, -1)


def factor_groups(levels: Sequence[dict[str, str]], keys: Sequence[str]) -> list[list[int]]:
    """For every scenario, the scenarios that share its levels of `keys` (itself included).

    With no keys, every scenario is in one group.
    """
    # The table key of every scenario, e.g. ("12", "0.35") for keys ("loss", "skin").
    signatures = [tuple(level[key] for key in keys) for level in levels]
    return [[j for j, other in enumerate(signatures) if other == own] for own in signatures]


def best_constant_column(scores: np.ndarray) -> int | None:
    """The candidate with the highest mean score over all rows, or None.

    A candidate invalid in any row has a mean of -inf and is never chosen.
    """
    # No rows: nothing to choose from.
    if scores.shape[0] == 0:
        return None
    # Mean score of every candidate over the rows.
    mean = scores.mean(axis=0)
    # Every candidate failed somewhere: no choice is possible.
    if not np.isfinite(mean).any():
        return None
    # First maximum: the smallest ID among equal means.
    return int(np.argmax(mean))


def lookup_policy_regret(scores: np.ndarray, groups: Sequence[Sequence[int]], leave_one_out: bool) -> np.ndarray:
    """Regret of a lookup-table policy in every scenario (row), in dB.

    The table entry for scenario i is the candidate with the highest mean
    score over the scenarios in groups[i]. In-sample, scenario i helps choose
    its own entry, which is optimistic. With leave_one_out, scenario i is
    removed from its group first, so its entry is chosen without seeing it:
    the honest estimate. NaN where no entry can be chosen (an empty group, or
    no candidate valid in all members) or the scenario has no valid candidate.
    """
    oracle = scores.max(axis=1)
    regrets = np.full(scores.shape[0], np.nan)
    for i, group in enumerate(groups):
        # The scenarios that choose this scenario's entry.
        members = [j for j in group if not (leave_one_out and j == i)]
        choice = best_constant_column(scores[members])
        if choice is None:
            continue
        # Best possible score minus the score of the entry, in this scenario.
        regrets[i] = float(finite_difference(oracle[i], scores[i, choice]))
    return regrets


def best_with_code_fixed(scores: np.ndarray, codes: np.ndarray, control: int) -> tuple[np.ndarray, np.ndarray]:
    """Best score per scenario with one control fixed at each of its codes, the others free.

    Returns (codes present, matrix); matrix[i, k] is the best score of
    scenario i over the candidates whose `control` code is the k-th code.
    """
    # The codes this control takes in the catalog, sorted.
    present = np.unique(codes[:, control])
    # One column per code: the row-wise best over the candidates with that code.
    best = np.column_stack([scores[:, codes[:, control] == code].max(axis=1) for code in present])
    return present, best


def edge_steps(scores: np.ndarray, codes: np.ndarray, oracle: np.ndarray) -> dict[str, dict | None]:
    """How often the best candidate uses the first or last code of each control.

    For those scenarios, the "step" is the score lost by moving that one
    control a single code inward, the other codes unchanged. A step near zero
    means the score is flat at the edge; a large step means it was still
    rising, so a setting beyond the catalog might be better. None for a
    control with a single code.
    """
    # Column of every code combination, to find a candidate's inward neighbor.
    column_of = {tuple(row): j for j, row in enumerate(codes.tolist())}
    result: dict[str, dict | None] = {}
    for control, name in enumerate(CONTROL_NAMES):
        # The codes this control takes in the catalog, sorted.
        present = np.unique(codes[:, control])
        # A control with a single code has no edge to speak of.
        if present.size < 2:
            result[name] = None
            continue
        entry = {}
        # The first code steps inward to the second one, the last to the one before it.
        for side, edge, inward in (("first", present[0], present[1]), ("last", present[-1], present[-2])):
            count = 0
            steps = []
            for i, j in enumerate(oracle):
                # Skip scenarios without a valid candidate and best candidates not at this edge.
                if j < 0 or codes[j, control] != edge:
                    continue
                count += 1
                # The same codes with this control moved one code inward.
                neighbor = codes[j].copy()
                neighbor[control] = inward
                k = column_of.get(tuple(neighbor.tolist()))
                # A partial catalog may lack the neighbor, or its measurement may be invalid.
                if k is not None and np.isfinite(scores[i, k]):
                    steps.append(scores[i, j] - scores[i, k])
            entry[side] = {"code": int(edge), "count": count, "mean_step_db": finite_mean(steps)}
        result[name] = entry
    return result


def near_optimal_share(scores: np.ndarray, thresholds: Sequence[float] = NEAR_OPTIMAL_DB) -> dict[str, float | None]:
    """Mean share of the candidates within each threshold (dB) of their scenario's best one."""
    oracle = scores.max(axis=1)
    # Only scenarios with at least one valid candidate count.
    rows = np.isfinite(oracle)
    if not rows.any():
        return {f"{threshold:g}": None for threshold in thresholds}
    # Distance to the best; invalid candidates are infinitely far and never count.
    gap = oracle[rows, None] - scores[rows]
    return {f"{threshold:g}": float(np.mean(gap <= threshold)) for threshold in thresholds}


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (ties get average ranks); NaN if a side is constant or too short."""
    # A constant side has no ranking, and fewer than two points have no correlation.
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    # Spearman's rho is Pearson's correlation of the ranks.
    return float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])


def _channel_label(level: dict[str, str]) -> str:
    """Name of the channel a scenario uses: its loss and skin share."""
    return f"loss {level['loss']} dB, skin {level['skin']}"


# ------------------------------------------------------------------ analysis
def analyze_profile(run: DiagnosticRun, profile: str, floor_db: float = DEFAULT_OPERATIONAL_FLOOR_DB) -> dict:
    """Every analysis of one receiver profile, as a JSON-ready dictionary."""
    data = run.profiles[profile]
    scores = data.scores
    codes = run.codes
    n_scenarios = scores.shape[0]

    # Per-scenario basics. The oracle is the best candidate of each scenario.
    oracle = scores.max(axis=1)
    oracle_col = oracle_columns(scores)
    # The v1 reference candidate and the headroom over it.
    reference = scores[:, run.reference_index]
    headroom = finite_difference(oracle, reference)
    # Shelf benefit: the oracle minus the best candidate with the shelf off (shelf code 0).
    shelf_off = codes[:, 0] == 0
    best_shelf_off = scores[:, shelf_off].max(axis=1) if shelf_off.any() else np.full(n_scenarios, np.nan)
    shelf_benefit = finite_difference(oracle, best_shelf_off)

    # Lookup policies, in-sample and leave-one-out, one regret per scenario.
    policy_regrets = {}
    for key, _title, factors in POLICIES:
        groups = factor_groups(run.levels, factors)
        policy_regrets[key] = (
            lookup_policy_regret(scores, groups, leave_one_out=False),
            lookup_policy_regret(scores, groups, leave_one_out=True),
        )
    # The in-sample global policy is report.md's best constant.
    constant_regret = policy_regrets["global"][0]
    constant_col = best_constant_column(scores)

    # 1) Absolute eye SNR of the oracle and of the reference.
    snr_levels = {
        "oracle_snr_db": describe(oracle[np.isfinite(oracle)]),
        "reference_snr_db": describe(reference[np.isfinite(reference)]),
    }

    # 2) Without links that fail with any CTLE: keep scenarios whose oracle reaches the floor.
    keep = np.isfinite(oracle) & (oracle >= floor_db)
    kept = scores[keep]
    # The best constant is chosen again on the kept scenarios only.
    kept_col = best_constant_column(kept)
    everyone_kept = [list(range(kept.shape[0]))] * kept.shape[0]
    operational = {
        "floor_db": float(floor_db),
        "scenarios_kept": int(keep.sum()),
        "scenarios": int(n_scenarios),
        "headroom_db": describe(headroom[keep]),
        "best_constant_id": None if kept_col is None else run.candidate_ids[kept_col],
        "best_constant_regret_db": describe(lookup_policy_regret(kept, everyone_kept, leave_one_out=False)),
    }

    # 3) Means per level of each factor (levels in the grid's own order).
    factors = {}
    for name in FACTOR_NAMES:
        factors[name] = {}
        for value in _first_appearance(level[name] for level in run.levels):
            # The scenarios at this level.
            at_level = np.array([level[name] == value for level in run.levels])
            factors[name][value] = {
                "scenarios": int(at_level.sum()),
                "headroom_db": finite_mean(headroom[at_level]),
                "best_constant_regret_db": finite_mean(constant_regret[at_level]),
                "shelf_benefit_db": finite_mean(shelf_benefit[at_level]),
            }

    # 4) Lookup policies.
    policies = [
        {
            "policy": key,
            "title": title,
            "factors": list(keys),
            "in_sample_db": describe(policy_regrets[key][0]),
            "leave_one_out_db": describe(policy_regrets[key][1]),
        }
        for key, title, keys in POLICIES
    ]

    # 5) Shelf. Best score per scenario with the shelf fixed at each code.
    shelf_codes, best_fixed = best_with_code_fixed(scores, codes, 0)
    # The same, relative to the first shelf code (code 0: shelf off).
    relative = finite_difference(best_fixed, best_fixed[:, :1])
    # Loss levels and channels (loss and skin share) in the grid's own order.
    losses = _first_appearance(level["loss"] for level in run.levels)
    channels = _first_appearance(_channel_label(level) for level in run.levels)
    # Shelf code of every scenario's best candidate (None without a valid candidate).
    oracle_shelf = [int(codes[j, 0]) if j >= 0 else None for j in oracle_col]
    shelf = {
        # Regret against the whole catalog when the shelf is fixed at one code.
        "fixed_code_regret_db": {
            str(int(code)): describe(finite_difference(oracle, best_fixed[:, k])) for k, code in enumerate(shelf_codes)
        },
        # Mean, per loss level, of the best score per shelf code minus the shelf-off best.
        "best_by_code_vs_off_db": {
            loss: {
                str(int(code)): finite_mean(relative[np.array([level["loss"] == loss for level in run.levels]), k])
                for k, code in enumerate(shelf_codes)
            }
            for loss in losses
        },
        # How many scenarios of each channel have their best candidate at each shelf code.
        "oracle_code_by_channel": {
            channel: {
                str(int(code)): sum(
                    1
                    for level, best in zip(run.levels, oracle_shelf)
                    if _channel_label(level) == channel and best == int(code)
                )
                for code in shelf_codes
            }
            for channel in channels
        },
    }

    # 6) Codes of the best candidates, counted per control and code.
    valid_oracle = oracle_col[oracle_col >= 0]
    oracle_codes = {
        name: {str(int(code)): int(np.sum(codes[valid_oracle, d] == code)) for code in np.unique(codes[:, d])}
        for d, name in enumerate(CONTROL_NAMES)
    }

    # 7) Distinct best candidates among the scenarios of each channel (noise and crosstalk differ).
    variety = {
        channel: len({int(j) for level, j in zip(run.levels, oracle_col) if _channel_label(level) == channel and j >= 0})
        for channel in channels
    }

    # 8) Measurement health. Rows and columns of the scenarios' best candidates.
    scored_rows = np.flatnonzero(oracle_col >= 0)
    best_cols = oracle_col[scored_rows]
    best_errors = data.decision_errors[scored_rows, best_cols]
    best_symbols = data.measured_symbols[scored_rows, best_cols]
    health = {
        # Number of candidate measurements (scenarios x candidates).
        "measurements": int(scores.size),
        "invalid": int(np.count_nonzero(~np.isfinite(scores))),
        "unlocked": int(np.count_nonzero(~data.timing_locked)),
        # LTP: an open eye reaches the cap; a finite value means the valley is not empty.
        "ltp_open_eye": int(np.count_nonzero(data.ltp_valid & (data.ltp_db >= LTP_CAP_DB))),
        "ltp_finite": int(np.count_nonzero(data.ltp_valid & (data.ltp_db < LTP_CAP_DB))),
        "ltp_not_valid": int(np.count_nonzero(~data.ltp_valid)),
        "with_decision_errors": int(np.count_nonzero(data.decision_errors > 0)),
        # Symbol error ratio of the best candidate; the worst one over scenarios.
        "best_candidate_worst_symbol_error_ratio": (
            float(np.max(best_errors / np.maximum(best_symbols, 1))) if scored_rows.size else None
        ),
        "best_candidate_sampling_offset_ui": describe(data.sampling_offset_ui[scored_rows, best_cols]),
    }

    # One record per scenario, for further analysis from analysis.json.
    scenarios = []
    for i, scenario_id in enumerate(run.scenario_ids):
        scenarios.append(
            {
                "scenario_id": scenario_id,
                **run.levels[i],
                "oracle_id": run.candidate_ids[oracle_col[i]] if oracle_col[i] >= 0 else None,
                "oracle_snr_db": oracle[i],
                "reference_snr_db": reference[i],
                "headroom_db": headroom[i],
                "shelf_benefit_db": shelf_benefit[i],
                "regret_db": {
                    key: {"in_sample": policy_regrets[key][0][i], "leave_one_out": policy_regrets[key][1][i]}
                    for key, _title, _keys in POLICIES
                },
            }
        )

    return {
        "best_constant_id": None if constant_col is None else run.candidate_ids[constant_col],
        "snr_levels": snr_levels,
        "operational": operational,
        "factors": factors,
        "policies": policies,
        "shelf": shelf,
        "oracle_codes": oracle_codes,
        "distinct_oracles": int(len(set(valid_oracle.tolist()))),
        "edges": edge_steps(scores, codes, oracle_col),
        "near_optimal_share": near_optimal_share(scores),
        "distinct_oracles_per_channel": variety,
        "health": health,
        "scenarios": scenarios,
    }


def _delta_stats(values: np.ndarray) -> dict[str, float | int | None]:
    """Count, mean, 5th and 95th percentile, min and max of score differences."""
    # Only differences between two valid measurements count.
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"count": 0, "mean": None, "p5": None, "p95": None, "min": None, "max": None}
    return {
        "count": int(finite.size),
        "mean": float(finite.mean()),
        "p5": float(np.percentile(finite, 5)),
        "p95": float(np.percentile(finite, 95)),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def compare_profile(run: DiagnosticRun, other: DiagnosticRun, profile: str, top: int = TOP_RANK) -> dict:
    """Candidate-by-candidate comparison of one profile: `other` minus `run`."""
    mine = run.profiles[profile].scores
    theirs = other.profiles[profile].scores
    # Only candidates valid in both runs can be compared.
    both = np.isfinite(mine) & np.isfinite(theirs)
    delta = finite_difference(theirs, mine)

    # Rank agreement per scenario, over all candidates and over this run's best `top`.
    rho_all, rho_top = [], []
    for i in range(mine.shape[0]):
        columns = np.flatnonzero(both[i])
        rho_all.append(_spearman(mine[i, columns], theirs[i, columns]))
        # This run's best `top` candidates; a stable sort keeps ID order among ties.
        best = columns[np.argsort(-mine[i, columns], kind="stable")[:top]]
        rho_top.append(_spearman(mine[i, best], theirs[i, best]))

    # Best candidate of each run, in the scenarios where both runs have one.
    best_mine, best_theirs = oracle_columns(mine), oracle_columns(theirs)
    rows = np.flatnonzero((best_mine >= 0) & (best_theirs >= 0))
    # What choosing the other run's best costs, measured in this run and in the other one.
    regret_here = finite_difference(mine[rows, best_mine[rows]], mine[rows, best_theirs[rows]])
    regret_there = finite_difference(theirs[rows, best_theirs[rows]], theirs[rows, best_mine[rows]])

    # The largest drops: the most negative differences. NaN cells sort last as +inf.
    order = np.argsort(np.where(np.isfinite(delta), delta, np.inf), axis=None)[:LARGEST_DROPS]
    drops = []
    for flat_index in order:
        # Back from the flat index to (scenario, candidate).
        i, j = np.unravel_index(flat_index, delta.shape)
        # Fewer valid differences than LARGEST_DROPS: stop at the first NaN.
        if not np.isfinite(delta[i, j]):
            break
        drops.append(
            {
                "scenario_id": run.scenario_ids[i],
                "candidate_id": run.candidate_ids[j],
                "score_db": mine[i, j],
                "other_score_db": theirs[i, j],
                "oracle_db": mine[i].max(),
            }
        )

    return {
        "delta_db": _delta_stats(delta[both]),
        "rank_correlation_all": describe(rho_all),
        "rank_correlation_top": describe(rho_top),
        "scenarios_compared": int(rows.size),
        "same_best_candidate": int(np.count_nonzero(best_mine[rows] == best_theirs[rows])),
        "regret_of_other_pick_db": describe(regret_here),
        "other_regret_of_this_pick_db": describe(regret_there),
        "mean_delta_by_shelf_code_db": {
            str(int(code)): finite_mean(delta[:, run.codes[:, 0] == code]) for code in np.unique(run.codes[:, 0])
        },
        "largest_drops": drops,
    }


def compare_runs(run: DiagnosticRun, other: DiagnosticRun, top: int = TOP_RANK) -> dict:
    """Compare every common profile of two runs of the same grid (`other` minus `run`)."""
    # Differences are only meaningful on identical scenarios and candidates.
    if run.scenario_ids != other.scenario_ids or run.candidate_ids != other.candidate_ids:
        raise ValueError("the two runs must use the same scenarios and the same catalog")
    common = [profile for profile in run.profiles if profile in other.profiles]
    if not common:
        raise ValueError("the two runs have no receiver profile in common")
    return {
        "path": str(other.path),
        "trainer": other.manifest["evaluator_config"]["trainer"],
        "benchmark_id": other.manifest["benchmark_id"],
        "diagnostic_version": other.manifest["diagnostic_version"],
        "top_rank": top,
        "profiles": {profile: compare_profile(run, other, profile, top) for profile in common},
    }


def analyze(
    run: DiagnosticRun,
    compare: DiagnosticRun | None = None,
    floor_db: float = DEFAULT_OPERATIONAL_FLOOR_DB,
) -> dict:
    """The whole analysis of one run, optionally compared with a second run."""
    analysis = {
        "analysis_version": ANALYSIS_VERSION,
        "run": {
            "path": str(run.path),
            "benchmark_id": run.manifest["benchmark_id"],
            "diagnostic_version": run.manifest["diagnostic_version"],
            "trainer": run.manifest["evaluator_config"]["trainer"],
            "quick": bool(run.manifest["quick"]),
            "scenarios": len(run.scenario_ids),
            "candidates": len(run.candidate_ids),
            "profiles": list(run.profiles),
            "reference_id": run.manifest["catalog"]["reference_id"],
        },
        "operational_floor_db": float(floor_db),
        "profiles": {profile: analyze_profile(run, profile, floor_db) for profile in run.profiles},
    }
    if compare is not None:
        analysis["comparison"] = compare_runs(run, compare)
    return analysis


# ------------------------------------------------------------------- output
def json_ready(value):
    """Convert numpy values to plain Python and NaN or infinities to None, recursively."""
    # Containers: convert every item; JSON object keys must be text.
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    # Booleans first: Python's bool is also an int.
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    # JSON has no NaN or infinity; a missing number becomes null.
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    # Text and None pass unchanged.
    return value


def _fmt(value, digits: int = 2) -> str:
    """A number for the tables, or "n/a" if it is missing."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    text = f"{value:.{digits}f}"
    # A tiny negative value would print as "-0.00"; show it as "0.00".
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def _triple(stats_: dict, keys: Sequence[str], digits: int = 2) -> str:
    """Several statistics of one describe() result, joined with " / "."""
    return " / ".join(_fmt(stats_[key], digits) for key in keys)


def _percent(value) -> str:
    """A share as a percentage, or "n/a"."""
    return "n/a" if value is None else f"{100 * value:.1f}%"


def render_markdown(analysis: dict) -> str:
    """analysis.md: the tables of every section, with a short explanation each."""
    run = analysis["run"]
    floor = analysis["operational_floor_db"]
    profiles = analysis["profiles"]
    names = list(profiles)
    lines = [
        f"# Stage 1a analysis of `{run['path']}`",
        "",
        f"Benchmark `{run['benchmark_id']}`, diagnostic `{run['diagnostic_version']}`, trainer `{run['trainer']}`, "
        f"{run['scenarios']} scenarios, {run['candidates']} candidates, profiles {', '.join(names)}. "
        f"Reference candidate `{run['reference_id']}`. Analysis `{analysis['analysis_version']}`.",
        "",
        "The run's own `report.md` has its headline results (for a Stage 1a run: the gate, the coarse-to-fine "
        "search and the tables per loss). This file adds the checks below, computed from `candidate_scores.csv` "
        "and `manifest.json`; "
        "nothing is measured again. Scores are the minimum eye SNR of the three PAM4 eyes.",
        "",
    ]
    # Quick runs only check the command; say so at the top.
    if run["quick"]:
        lines += ["**Quick run:** few scenarios and short streams. Do not use these numbers.", ""]

    # 1) Levels.
    lines += [
        "## 1. Eye SNR levels",
        "",
        "Best candidate (oracle) and reference, over scenarios.",
        "",
        "| Profile | Oracle min / median / max (dB) | Reference min / median / max (dB) |",
        "|---|---|---|",
    ]
    for name in names:
        levels = profiles[name]["snr_levels"]
        lines.append(
            f"| {name} | {_triple(levels['oracle_snr_db'], ('min', 'median', 'max'))} "
            f"| {_triple(levels['reference_snr_db'], ('min', 'median', 'max'))} |"
        )

    # 2) Operational subset.
    lines += [
        "",
        "## 2. Without links that fail anyway",
        "",
        f"Scenarios whose best candidate stays below {floor:g} dB are left out: they fail with any CTLE "
        "(with Gaussian noise, an eye SNR of 11 dB is a pre-FEC BER of about 1.5e-4; the KP4 FEC limit is 2.4e-4). "
        "The best constant is chosen again on the scenarios kept.",
        "",
        "| Profile | Scenarios kept | Headroom mean / min (dB) | Best constant | Best-constant regret mean / p95 (dB) |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        item = profiles[name]["operational"]
        lines.append(
            f"| {name} | {item['scenarios_kept']} / {item['scenarios']} | {_triple(item['headroom_db'], ('mean', 'min'))} "
            f"| `{item['best_constant_id']}` | {_triple(item['best_constant_regret_db'], ('mean', 'p95'))} |"
        )

    # 3) Factors.
    lines += [
        "",
        "## 3. What drives the result",
        "",
        "Means over the scenarios at each level, as headroom / best-constant regret / shelf benefit (dB). "
        "Headroom is the best candidate minus the reference. Best-constant regret uses one candidate for all "
        "scenarios, as in `report.md`. Shelf benefit is the best candidate minus the best one with the shelf off.",
    ]
    titles = {"loss": "Loss (dB)", "skin": "Skin-effect share of the loss", "noise": "Noise", "crosstalk": "Crosstalk"}
    for factor in FACTOR_NAMES:
        values = list(profiles[names[0]]["factors"][factor])
        lines += ["", f"### {titles[factor]}", "", "| Profile | " + " | ".join(values) + " |"]
        lines.append("|---|" + "---|" * len(values))
        for name in names:
            cells = []
            for value in values:
                item = profiles[name]["factors"][factor][value]
                cells.append(
                    f"{_fmt(item['headroom_db'])} / {_fmt(item['best_constant_regret_db'])} / {_fmt(item['shelf_benefit_db'])}"
                )
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    # 4) Policies.
    lines += [
        "",
        "## 4. Constant policies",
        "",
        "A lookup table stores one candidate per key (for example per loss level): the candidate with the best "
        "mean score over the scenarios with that key. In-sample, the scored scenario helps choose its own entry "
        "(optimistic). Leave-one-out chooses the entry without it (honest). A table keyed by scenario factors "
        "only works if the receiver knows or estimates them.",
        "",
        "| Profile | Policy | In-sample mean / p95 (dB) | Leave-one-out mean / p95 / max (dB) |",
        "|---|---|---|---|",
    ]
    for name in names:
        for item in profiles[name]["policies"]:
            lines.append(
                f"| {name} | {item['title']} | {_triple(item['in_sample_db'], ('mean', 'p95'))} "
                f"| {_triple(item['leave_one_out_db'], ('mean', 'p95', 'max'))} |"
            )

    # 5) Shelf.
    shelf_codes = list(profiles[names[0]]["shelf"]["fixed_code_regret_db"])
    code_header = " | ".join(f"S{code}" for code in shelf_codes)
    lines += [
        "",
        "## 5. Shelf",
        "",
        "### Shelf fixed at one code, other stages free",
        "",
        "Regret against the best of the whole catalog, mean / max (dB).",
        "",
        f"| Profile | {code_header} |",
        "|---|" + "---|" * len(shelf_codes),
    ]
    for name in names:
        fixed = profiles[name]["shelf"]["fixed_code_regret_db"]
        lines.append(f"| {name} | " + " | ".join(_triple(fixed[code], ("mean", "max")) for code in shelf_codes) + " |")
    lines += [
        "",
        "### Best score per shelf code minus the best with the shelf off",
        "",
        "Mean per loss level (dB).",
        "",
        f"| Profile | Loss (dB) | {code_header} |",
        "|---|---|" + "---|" * len(shelf_codes),
    ]
    for name in names:
        for loss, by_code in profiles[name]["shelf"]["best_by_code_vs_off_db"].items():
            lines.append(f"| {name} | {loss} | " + " | ".join(f"{_fmt(by_code[code])}" for code in shelf_codes) + " |")
    channels = list(profiles[names[0]]["shelf"]["oracle_code_by_channel"])
    lines += [
        "",
        "### Shelf code of the best candidate per channel",
        "",
        f"Number of scenarios with each shelf code ({' / '.join(f'S{code}' for code in shelf_codes)}).",
        "",
        "| Channel | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for channel in channels:
        cells = []
        for name in names:
            counts = profiles[name]["shelf"]["oracle_code_by_channel"][channel]
            cells.append(" / ".join(str(counts[code]) for code in shelf_codes))
        lines.append(f"| {channel} | " + " | ".join(cells) + " |")

    # 6) Catalog position. Each control's codes, from the first to the last; the
    #    controls can have different code ranges (the range probe extends the stages).
    control_codes = {control: list(profiles[names[0]]["oracle_codes"][control]) for control in CONTROL_NAMES}
    # Column titles such as "Low (0..4)", or "Low (-2..4)" in a range-probe run.
    code_titles = [f"{control.capitalize()} ({present[0]}..{present[-1]})" for control, present in control_codes.items()]
    lines += [
        "",
        "## 6. Where the best candidates sit in the catalog",
        "",
        "Shelf: code 0 is off and the last code is the deepest. Low, mid and high stages: the first code has the "
        "lowest zero and the most peaking, the last code the least. Codes below 0 exist only in a catalog-range "
        "probe run (`ctle_v2_range_probe`).",
        "",
        "### Codes of the best candidates",
        "",
        "Number of scenarios with each code, from the first code of the control to the last.",
        "",
        "| Profile | " + " | ".join(code_titles) + " | Distinct best candidates |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        item = profiles[name]
        cells = [" / ".join(str(count) for count in item["oracle_codes"][control].values()) for control in CONTROL_NAMES]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {item['distinct_oracles']} |")
    lines += [
        "",
        "### Catalog edges",
        "",
        "Count: scenarios whose best candidate uses the first or the last code of a control. Step: the mean "
        "eye SNR lost by moving that control one code inward. A small step means the score is flat at the edge; "
        "a large one means it was still rising, so a setting beyond the catalog might be better.",
        "",
        "| Profile | Control | First code: count, step (dB) | Last code: count, step (dB) |",
        "|---|---|---|---|",
    ]
    for name in names:
        for control in CONTROL_NAMES:
            entry = profiles[name]["edges"][control]
            if entry is None:
                continue
            cells = [f"{entry[side]['count']}, {_fmt(entry[side]['mean_step_db'])}" for side in ("first", "last")]
            lines.append(f"| {name} | {control} | " + " | ".join(cells) + " |")

    # 7) Landscape.
    thresholds = list(profiles[names[0]]["near_optimal_share"])
    lines += [
        "",
        "## 7. Score landscape",
        "",
        "Share of candidates within each distance of the best one (mean over scenarios), and the number of "
        "distinct best candidates among the scenarios of each channel, in channel order "
        f"({'; '.join(channels)}). Those scenarios differ only in noise and crosstalk.",
        "",
        "| Profile | " + " | ".join(f"Within {threshold} dB" for threshold in thresholds) + " | Distinct best per channel |",
        "|---|" + "---|" * len(thresholds) + "---|",
    ]
    for name in names:
        item = profiles[name]
        shares = " | ".join(_percent(item["near_optimal_share"][threshold]) for threshold in thresholds)
        variety = ", ".join(str(count) for count in item["distinct_oracles_per_channel"].values())
        lines.append(f"| {name} | {shares} | {variety} |")

    # 8) Health.
    lines += [
        "",
        "## 8. Measurement health",
        "",
        f"LTP: open eyes reach the {LTP_CAP_DB:g} dB cap; a finite value means the histogram valley is not empty. "
        "Symbol error ratio: decision errors over measured symbols of the best candidate, worst scenario.",
        "",
        "| Profile | Measurements | Invalid | Unlocked | LTP open / finite / not valid | With decision errors "
        "| Worst symbol error ratio of a best candidate | Best candidate's sampling offset min / median / max (UI) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        item = profiles[name]["health"]
        lines.append(
            f"| {name} | {item['measurements']} | {item['invalid']} | {item['unlocked']} "
            f"| {item['ltp_open_eye']} / {item['ltp_finite']} / {item['ltp_not_valid']} "
            f"| {item['with_decision_errors']} | {_fmt(item['best_candidate_worst_symbol_error_ratio'], 4)} "
            f"| {_triple(item['best_candidate_sampling_offset_ui'], ('min', 'median', 'max'), 3)} |"
        )

    # 9) Optional comparison.
    comparison = analysis.get("comparison")
    if comparison is not None:
        compared = list(comparison["profiles"])
        lines += [
            "",
            f"## 9. Comparison with `{comparison['path']}` (trainer `{comparison['trainer']}`)",
            "",
            "Delta: the compared run minus this run, candidate by candidate, on the same scenarios and streams. "
            f"Rank correlation: Spearman, per scenario, over all candidates and over this run's best "
            f"{comparison['top_rank']}. Regret of a pick: the loss, in one run, of choosing the other run's best "
            "candidate.",
            "",
            "| Profile | Delta mean / p5 / p95 (dB) | Delta min / max (dB) | Rank correlation all, mean / min "
            "| Rank correlation top, mean / min | Same best candidate | Regret here of their pick, mean / max (dB) "
            "| Regret there of our pick, mean / max (dB) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name in compared:
            item = comparison["profiles"][name]
            lines.append(
                f"| {name} | {_triple(item['delta_db'], ('mean', 'p5', 'p95'), 3)} "
                f"| {_triple(item['delta_db'], ('min', 'max'), 3)} "
                f"| {_triple(item['rank_correlation_all'], ('mean', 'min'), 4)} "
                f"| {_triple(item['rank_correlation_top'], ('mean', 'min'), 3)} "
                f"| {item['same_best_candidate']} / {item['scenarios_compared']} "
                f"| {_triple(item['regret_of_other_pick_db'], ('mean', 'max'), 3)} "
                f"| {_triple(item['other_regret_of_this_pick_db'], ('mean', 'max'), 3)} |"
            )
        lines += ["", "Mean delta by shelf code (dB):", ""]
        for name in compared:
            by_code = comparison["profiles"][name]["mean_delta_by_shelf_code_db"]
            lines.append(f"- {name}: " + ", ".join(f"S{code} {_fmt(value, 3)}" for code, value in by_code.items()))
        lines += ["", "Largest drops (this run's score, the compared run's score, this run's best in that scenario):", ""]
        for name in compared:
            for drop in comparison["profiles"][name]["largest_drops"]:
                lines.append(
                    f"- {name} `{drop['scenario_id']}` `{drop['candidate_id']}`: {_fmt(drop['score_db'])} dB, "
                    f"{_fmt(drop['other_score_db'])} dB, best {_fmt(drop['oracle_db'])} dB"
                )
    lines.append("")
    return "\n".join(lines)


def write_analysis(output_dir: str | Path, analysis: dict) -> tuple[Path, Path]:
    """Write analysis.md and analysis.json; earlier analysis files are replaced, nothing else is touched."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / MARKDOWN_NAME
    json_path = output_dir / JSON_NAME
    markdown_path.write_text(render_markdown(analysis), encoding="utf-8")
    # allow_nan=False makes sure no NaN slips into the JSON file.
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(json_ready(analysis), stream, indent=2, allow_nan=False)
        stream.write("\n")
    return markdown_path, json_path


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze a Stage 1a diagnostic run (the output directory of serdes_sim.ctle_v2_diagnostic)."
    )
    parser.add_argument("run", type=Path, help="diagnostic output directory with candidate_scores.csv and manifest.json")
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="a second run of the same grid (for example the NLMS run), compared candidate by candidate",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"directory for {MARKDOWN_NAME} and {JSON_NAME} (default: the run directory; earlier analysis files are replaced)",
    )
    parser.add_argument(
        "--operational-floor-db",
        type=float,
        default=DEFAULT_OPERATIONAL_FLOOR_DB,
        help=f"leave out scenarios whose best eye SNR is below this value in section 2 (default {DEFAULT_OPERATIONAL_FLOOR_DB:g})",
    )
    args = parser.parse_args(argv)

    run = load_run(args.run)
    compare = None if args.compare is None else load_run(args.compare)
    analysis = analyze(run, compare, args.operational_floor_db)
    markdown_path, json_path = write_analysis(args.output or args.run, analysis)
    print(f"Wrote {markdown_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
