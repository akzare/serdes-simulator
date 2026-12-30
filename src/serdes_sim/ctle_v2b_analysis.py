"""Analysis of a Stage 1b diagnostic run (the output of ctle_v2b_diagnostic).

The diagnostic's own report.md answers the Stage 1b gate question: does the
CTLE choice still matter on the extended profile? This tool reads the same
output directory, or the two directories of a run split by profile, and
answers the questions that come next:

1. Gate recap: the gate's mean headroom, recomputed from the candidate scores
   (for a split run, over both directories at once).
2. Pass or fail: how often the CTLE choice decides whether a link reaches an
   operational floor on the eye SNR (11 dB by default).
3. Timing shifts: how often the best candidate samples far from the pulse
   peak. With crosstalk at a fixed phase, a Mueller-Mueller profile can win by
   choosing a CTLE that moves its sampling instant to a quiet aggressor phase.
4. Stale choice: the regret of keeping the candidate that was best before a
   Stage 1b term appeared (each extended scenario against its base scenario,
   each stress variant against its center).
5. Catalog edges: how often the best candidate uses the first or last code of
   a control, and how much that code adds over the rest of the catalog.
6. Score surface: how many candidates come close to the best one, and how far
   apart their codes are.
7. Fixed settings: one CTLE for all links and a lookup table by loss, in
   sample and leave-one-out, and both chosen on the base family and then used
   in every family.
8. Coarse-to-fine: its regret against the quality bar of the V2 plan
   (section 8: mean at most 0.05 dB, 95th percentile at most 0.2 dB).
9. Extended minus base: the paired changes, by loss and by crosstalk.

Only manifest.json, candidate_scores.csv and scenario_summary.csv are read;
nothing is measured again. Scores are the minimum eye SNR of the three PAM4
eyes, in dB; sampling offsets are in UI. Unless a table says otherwise, the
full 1,715-candidate catalog is used. The results go to analysis.md (tables)
and analysis.json (every number, plus one record per profile and scenario).

Usage:

    python -m serdes_sim.ctle_v2b_analysis data/ml_equalizer/v2-stage1b-diagnostic
    python -m serdes_sim.ctle_v2b_analysis data/ml_equalizer/v2-stage1b-diagnostic-p1p2 \
        data/ml_equalizer/v2-stage1b-diagnostic-p3p4 --output data/ml_equalizer/v2-stage1b-analysis
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from . import ctle_v2_analysis as stage1a_analysis
from . import ctle_v2b_diagnostic as diag
from .ctle_benchmark_v2 import RECEIVER_PROFILES
from .ctle_v2_diagnostic import describe

# Version of this analysis. Change it whenever a metric changes, so analysis
# files made with different definitions cannot be mixed.
ANALYSIS_VERSION = "v2-stage1b-analysis-v1"

# The four CTLE controls, in the order of the candidate codes
# (ctle-S{shelf}-L{low}-M{mid}-H{high}).
CONTROL_NAMES = stage1a_analysis.CONTROL_NAMES

# The full Stage 1b catalog ("1715"), used by every table unless it says otherwise.
FULL_CATALOG = diag.CATALOG_NAMES[-1]

# Operational floor on the best eye SNR (dB): with Gaussian noise, 11 dB gives
# a PAM4 pre-FEC BER of about 1.5e-4, just inside the KP4 FEC limit.
DEFAULT_OPERATIONAL_FLOOR_DB = stage1a_analysis.DEFAULT_OPERATIONAL_FLOOR_DB

# Distances below the best candidate (dB) at which the close candidates are counted.
DEFAULT_TIE_WIDTHS_DB = (0.05, 0.1, 0.25, 0.5, 1.0)

# Distance below the best candidate (dB) inside which the code spread is measured.
DEFAULT_SPREAD_WIDTH_DB = 0.1

# A best candidate whose sampling instant is more than this far from the pulse
# peak (UI) counts as timing-shifted. Without crosstalk, the best candidates
# sample within about 0.05 UI of the peak; the shifted ones sit near 0.25 UI.
DEFAULT_TIMING_SHIFT_UI = 0.15

# The V2 plan's quality bar (section 8): mean regret at most 0.05 dB and 95th
# percentile at most 0.2 dB.
PLAN_MEAN_REGRET_DB = 0.05
PLAN_P95_REGRET_DB = 0.2

# Input and output file names.
SCENARIO_SUMMARY_NAME = "scenario_summary.csv"
MARKDOWN_NAME = "analysis.md"
JSON_NAME = "analysis.json"


@dataclass(frozen=True)
class AnalysisSettings:
    """Thresholds of the analysis.

    operational_floor_db: eye SNR (dB) a link needs to pass.
    tie_widths_db: distances below the best candidate (dB) at which close
        candidates are counted; positive and increasing.
    spread_width_db: distance below the best candidate (dB) inside which the
        spread of every control's codes is measured.
    timing_shift_ui: sampling offset from the pulse peak (UI) above which a
        best candidate counts as timing-shifted; below half a UI.
    mean_regret_limit_db, p95_regret_limit_db: the quality bar applied to
        coarse-to-fine (dB).
    """

    operational_floor_db: float = DEFAULT_OPERATIONAL_FLOOR_DB
    tie_widths_db: tuple[float, ...] = DEFAULT_TIE_WIDTHS_DB
    spread_width_db: float = DEFAULT_SPREAD_WIDTH_DB
    timing_shift_ui: float = DEFAULT_TIMING_SHIFT_UI
    mean_regret_limit_db: float = PLAN_MEAN_REGRET_DB
    p95_regret_limit_db: float = PLAN_P95_REGRET_DB

    def __post_init__(self) -> None:
        # Store the widths as a tuple, so a list given by the caller cannot change later.
        object.__setattr__(self, "tie_widths_db", tuple(self.tie_widths_db))
        values = (
            self.operational_floor_db,
            self.spread_width_db,
            self.timing_shift_ui,
            self.mean_regret_limit_db,
            self.p95_regret_limit_db,
            *self.tie_widths_db,
        )
        # Every setting is a real number; bool is an int in Python, so reject it by name.
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError("analysis settings must be numbers")
        # NaN or infinity would make every comparison meaningless.
        if not np.isfinite(values).all():
            raise ValueError("analysis settings must be finite")
        # The widths must be positive, distinct and in increasing order.
        widths = self.tie_widths_db
        if not widths or widths[0] <= 0 or any(b <= a for a, b in zip(widths, widths[1:])):
            raise ValueError("tie_widths_db must be positive and strictly increasing")
        # The other widths and limits must be positive.
        if min(self.spread_width_db, self.timing_shift_ui, self.mean_regret_limit_db, self.p95_regret_limit_db) <= 0:
            raise ValueError("spread_width_db, timing_shift_ui and the regret limits must be positive")
        # An offset of half a UI or more is already the next symbol's neighborhood.
        if self.timing_shift_ui >= 0.5:
            raise ValueError("timing_shift_ui must be below 0.5 UI")


@dataclass(frozen=True)
class Stage1bRun:
    """One Stage 1b run (or several runs of the same scenarios with different profiles), as matrices.

    Entry [i, j] of every matrix belongs to scenario i and candidate j, in the
    order of scenario_ids and candidate_ids. Candidates are sorted by ID, so
    np.argmax picks the smallest ID among equal scores: the diagnostic's tie rule.
    """

    paths: tuple[Path, ...]  # the output directories that were read
    manifest: dict  # manifest.json of the first directory
    scenario_ids: tuple[str, ...]  # matrix rows, in manifest order
    candidate_ids: tuple[str, ...]  # matrix columns, in ID order
    codes: np.ndarray  # (candidates, 4) integer codes: shelf, low, mid, high
    scenarios: tuple[dict, ...]  # the manifest's scenario definitions, one per row
    levels: tuple[dict[str, str], ...]  # factor levels of every row as text, e.g. {"loss": "12", ...}
    profiles: dict[str, stage1a_analysis.ProfileData]  # per receiver profile
    coarse_to_fine_regret_db: dict[str, np.ndarray]  # per profile: coarse-to-fine regret per row (full catalog)
    coarse_to_fine_evaluations: dict[str, np.ndarray]  # per profile: candidates it measured per row
    catalog_masks: dict[str, np.ndarray]  # "125" / "625" / "1715": True for the columns in that catalog
    reference_index: int  # column of the reference candidate ctle-S0-L2-M2-H2


# ------------------------------------------------------------------- loading
def _cell(text: str) -> float:
    """A CSV cell as a float. The diagnostic writes NaN and infinities as empty cells."""
    return float(text) if text != "" else np.nan


def _profile_rank(name: str) -> int:
    """Position of a profile in the declared order P1, P2, P3, P4 (unknown names last)."""
    names = list(RECEIVER_PROFILES)
    return names.index(name) if name in names else len(names)


def load_stage1b_run(path: str | Path) -> Stage1bRun:
    """Read one Stage 1b output directory: manifest.json, candidate_scores.csv and scenario_summary.csv."""
    path = Path(path)
    # Check the manifest first, so a wrong directory fails with a clear message
    # before the large candidate file is read.
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no manifest.json in {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Only the diagnostic version whose outputs this analysis was written for.
    if manifest.get("diagnostic_version") != diag.DIAGNOSTIC_VERSION:
        raise ValueError(
            f"{path}: diagnostic {manifest.get('diagnostic_version')!r} is not a Stage 1b run "
            f"of {diag.DIAGNOSTIC_VERSION}"
        )
    # The score matrices of every profile. The Stage 1a loader reads only the
    # columns that both diagnostics write, and checks that no row is missing.
    run = stage1a_analysis.load_run(path)

    # The three nested catalogs, as column masks, from the diagnostic's own definition.
    shelf_zero = float(manifest["evaluator_config"]["shelf_zero"])
    subsets = diag.catalog_subsets(diag.stage1b_catalog(shelf_zero))
    masks = {}
    for name, subset in subsets.items():
        # IDs of this catalog, then True for every column that belongs to it.
        subset_ids = {candidate.candidate_id for candidate in subset}
        masks[name] = np.array([candidate_id in subset_ids for candidate_id in run.candidate_ids])
    # The run must hold exactly the full Stage 1b catalog.
    if len(subsets[FULL_CATALOG]) != len(run.candidate_ids) or not masks[FULL_CATALOG].all():
        raise ValueError(f"{path}: the candidates are not the {FULL_CATALOG}-candidate Stage 1b catalog")

    # Coarse-to-fine results on the full catalog, from scenario_summary.csv.
    row_of = {scenario_id: i for i, scenario_id in enumerate(run.scenario_ids)}
    regret = {name: np.full(len(row_of), np.nan) for name in run.profiles}
    evaluations = {name: np.full(len(row_of), np.nan) for name in run.profiles}
    seen = {name: np.zeros(len(row_of), dtype=bool) for name in run.profiles}
    with (path / SCENARIO_SUMMARY_NAME).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            # One row per profile, scenario and catalog; keep the full catalog's rows.
            if row["catalog"] != FULL_CATALOG:
                continue
            # Every row must belong to a profile and scenario of the manifest.
            if row["profile"] not in regret or row["scenario_id"] not in row_of:
                raise ValueError(f"{path}: unknown profile or scenario in {SCENARIO_SUMMARY_NAME}: {row['profile']} {row['scenario_id']}")
            i = row_of[row["scenario_id"]]
            regret[row["profile"]][i] = _cell(row["coarse_to_fine_regret_db"])
            evaluations[row["profile"]][i] = _cell(row["coarse_to_fine_evaluations"])
            seen[row["profile"]][i] = True
    # Every profile needs a row for every scenario.
    for name, filled in seen.items():
        if not filled.all():
            raise ValueError(f"{path}: {SCENARIO_SUMMARY_NAME} lacks {int((~filled).sum())} scenarios of profile {name}")

    return Stage1bRun(
        paths=(path,),
        manifest=manifest,
        scenario_ids=run.scenario_ids,
        candidate_ids=run.candidate_ids,
        codes=run.codes,
        scenarios=tuple(manifest["scenarios"]),
        levels=run.levels,
        profiles=dict(run.profiles),
        coarse_to_fine_regret_db=regret,
        coarse_to_fine_evaluations=evaluations,
        catalog_masks=masks,
        reference_index=run.reference_index,
    )


def load_stage1b_runs(paths: Sequence[str | Path]) -> Stage1bRun:
    """Load one run, or several runs of the same scenarios and settings with different profiles, as one run.

    A run split by profile (for example --profiles P1,P2 and --profiles P3,P4)
    is analyzed as if it had been one run.
    """
    if not paths:
        raise ValueError("at least one run directory is needed")
    runs = [load_stage1b_run(path) for path in paths]
    first = runs[0]
    # Start from the first run and add the profiles of the others.
    profiles = dict(first.profiles)
    regret = dict(first.coarse_to_fine_regret_db)
    evaluations = dict(first.coarse_to_fine_evaluations)
    for other in runs[1:]:
        # The runs must measure the same thing: benchmark, evaluator settings and scenarios.
        for key in ("benchmark_id", "evaluator_config", "scenarios"):
            if other.manifest.get(key) != first.manifest.get(key):
                raise ValueError(
                    f"{other.paths[0]} and {first.paths[0]} differ in {key}; "
                    "only runs of the same scenarios and settings can be combined"
                )
        # A profile in two runs would be ambiguous.
        repeated = sorted(set(other.profiles) & set(profiles))
        if repeated:
            raise ValueError(f"profile {', '.join(repeated)} appears in more than one run")
        profiles.update(other.profiles)
        regret.update(other.coarse_to_fine_regret_db)
        evaluations.update(other.coarse_to_fine_evaluations)
    # Profiles in their declared order, whatever the order of the directories.
    order = sorted(profiles, key=_profile_rank)
    return replace(
        first,
        paths=tuple(path for run in runs for path in run.paths),
        profiles={name: profiles[name] for name in order},
        coarse_to_fine_regret_db={name: regret[name] for name in order},
        coarse_to_fine_evaluations={name: evaluations[name] for name in order},
    )


# --------------------------------------------------------------- scenario sets
def family_rows(run: Stage1bRun, family: str) -> list[int]:
    """Rows of one scenario family, in manifest order (empty if the run has none)."""
    return [i for i, item in enumerate(run.scenarios) if item["family"] == family]


def paired_rows(run: Stage1bRun, family: str) -> list[tuple[int, int]]:
    """(row, base row) pairs: each scenario of the family and the scenario it was built from.

    For the extended family the base row is its base scenario, for the stress
    family its center. Scenarios whose base is not in the run are left out.
    """
    row_of = {scenario_id: i for i, scenario_id in enumerate(run.scenario_ids)}
    pairs = []
    for i, item in enumerate(run.scenarios):
        # Only this family, and never a scenario paired with itself (the base family).
        if item["family"] != family or item["base_id"] == item["scenario_id"]:
            continue
        # A partial run may lack the base scenario.
        if item["base_id"] in row_of:
            pairs.append((i, row_of[item["base_id"]]))
    return pairs


def _losses(levels: Sequence[dict[str, str]], rows: Sequence[int]) -> list[str]:
    """The loss levels of the rows, as text, in increasing order (e.g. ["12", "20", "28"])."""
    return sorted({levels[i]["loss"] for i in rows}, key=float)


def _crosstalk_levels(levels: Sequence[dict[str, str]], rows: Sequence[int]) -> list[str]:
    """The crosstalk levels of the rows (e.g. ["none", "icn3"]), in the order they first appear."""
    return list(dict.fromkeys(levels[i]["crosstalk"] for i in rows))


# ----------------------------------------------------------- basic metrics
def masked_oracle(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Best score (dB) of every scenario over the candidates in mask; -inf if none of them is valid."""
    # Candidates outside the mask can never be the best one.
    return np.where(mask[None, :], scores, -np.inf).max(axis=1)


def best_offsets(offsets: np.ndarray, best: np.ndarray) -> np.ndarray:
    """Sampling offset (UI) of every scenario's best candidate; NaN where there is none.

    offsets is the (scenarios, candidates) offset matrix, best the best column
    of every row (-1 where no candidate is valid).
    """
    values = np.full(best.size, np.nan)
    # Rows that have a best candidate.
    has_best = best >= 0
    values[has_best] = offsets[np.flatnonzero(has_best), best[has_best]]
    return values


def floor_counts(reference: np.ndarray, oracles: dict[str, np.ndarray], rows: Sequence[int], floor_db: float) -> dict:
    """How often the CTLE choice decides pass or fail at floor_db.

    reference: the reference candidate's score per row (dB); oracles: the best
    score per row for each catalog (dB, the full catalog last). Returns the
    count of scenarios where the reference passes, where it fails but the best
    candidate of each catalog passes ("rescued"), and where even the best
    candidate of the full catalog fails ("fails anyway").
    """
    rows = list(rows)
    ref = reference[rows]
    # The reference passes; an invalid reference (-inf) fails.
    reference_passes = int(np.sum(ref >= floor_db))
    # Rescued: the reference fails, the catalog's best candidate passes.
    rescued = {name: int(np.sum((ref < floor_db) & (best[rows] >= floor_db))) for name, best in oracles.items()}
    # Fails anyway: no candidate of the full catalog reaches the floor.
    fails_anyway = int(np.sum(oracles[FULL_CATALOG][rows] < floor_db))
    return {"scenarios": len(rows), "reference_passes": reference_passes, "rescued": rescued, "fails_anyway": fails_anyway}


def mean_by_level(values: np.ndarray, levels: Sequence[dict[str, str]], rows: Sequence[int], factor: str) -> dict[str, float | None]:
    """Mean of the finite values per level of one factor (e.g. per loss), over the given rows."""
    result = {}
    # The factor's levels in their natural order (numeric for loss).
    names = _losses(levels, rows) if factor == "loss" else list(dict.fromkeys(levels[i][factor] for i in rows))
    for name in names:
        members = [i for i in rows if levels[i][factor] == name]
        result[name] = stage1a_analysis.finite_mean(values[members])
    return result


def timing_shift_counts(offsets: np.ndarray, rows: Sequence[int], threshold_ui: float) -> dict:
    """How many of the rows' best candidates sample more than threshold_ui from the pulse peak.

    offsets: the best candidate's sampling offset per row (UI, NaN if none).
    Returns the number of rows, the number shifted and the mean offset (UI).
    """
    values = offsets[list(rows)]
    finite = values[np.isfinite(values)]
    return {
        "scenarios": len(values),
        "shifted": int(np.sum(np.abs(finite) > threshold_ui)),
        "mean_offset_ui": stage1a_analysis.finite_mean(finite),
    }


def stale_regrets(scores: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """Regret (dB) of keeping the old scenario's best candidate in the new one, for every (new, old) pair.

    The regret is the new scenario's best score minus the new scenario's score
    of the candidate that was best in the old scenario. NaN where the old
    scenario has no valid candidate or the kept candidate is invalid now.
    """
    oracle = scores.max(axis=1)
    # Best column of every row (smallest ID among ties; -1 if none is valid).
    best = stage1a_analysis.oracle_columns(scores)
    regrets = np.full(len(pairs), np.nan)
    for k, (new, old) in enumerate(pairs):
        kept = best[old]
        if kept < 0:
            continue
        # finite_difference gives NaN if either score is invalid.
        regrets[k] = float(stage1a_analysis.finite_difference(oracle[new], scores[new, kept]))
    return regrets


def edge_gains(scores: np.ndarray, codes: np.ndarray, rows: Sequence[int]) -> dict[str, dict | None]:
    """How often the best candidate uses the first or last code of each control, and what that code adds.

    For each such scenario the gain (dB) is the best score of the catalog minus
    the best score without that code (every other code free). A gain near
    zero means the edge code adds nothing; a large gain means the score was
    still rising at the edge, so a code beyond it might help. None for a
    control with a single code.
    """
    oracle = scores.max(axis=1)
    best = stage1a_analysis.oracle_columns(scores)
    result: dict[str, dict | None] = {}
    for control, name in enumerate(CONTROL_NAMES):
        # The codes this control takes, sorted; a single code has no edge.
        present = np.unique(codes[:, control])
        if present.size < 2:
            result[name] = None
            continue
        entry = {}
        for side, edge in (("first", present[0]), ("last", present[-1])):
            # Columns that use this edge code.
            at_edge = codes[:, control] == edge
            gains = []
            for i in rows:
                # Only scenarios whose best candidate uses the edge code.
                if best[i] < 0 or codes[best[i], control] != edge:
                    continue
                # Best score of the catalog without the edge code.
                inner = np.where(~at_edge, scores[i], -np.inf).max()
                gains.append(float(stage1a_analysis.finite_difference(oracle[i], inner)))
            finite = [gain for gain in gains if np.isfinite(gain)]
            entry[side] = {
                "code": int(edge),
                "count": len(gains),
                "mean_gain_db": stage1a_analysis.finite_mean(finite),
                "max_gain_db": max(finite) if finite else None,
            }
        result[name] = entry
    return result


def surface_shape(
    scores: np.ndarray, codes: np.ndarray, rows: Sequence[int], widths_db: Sequence[float], spread_width_db: float
) -> dict:
    """Shape of the score surface near each scenario's best candidate.

    Returns, as medians over the rows: the number of candidates within each
    width of the best one (the best one included), and the spread (largest
    minus smallest code) of every control among the candidates within
    spread_width_db. Also the number of distinct best candidates.
    """
    counts: dict[float, list[int]] = {width: [] for width in widths_db}
    spreads: dict[str, list[int]] = {name: [] for name in CONTROL_NAMES}
    winners = set()
    best = stage1a_analysis.oracle_columns(scores)
    for i in rows:
        top = scores[i].max()
        # A scenario without a valid candidate has no surface to describe.
        if not np.isfinite(top):
            continue
        winners.add(int(best[i]))
        # Candidates within each width of the best; invalid ones (-inf) never count.
        for width in widths_db:
            counts[width].append(int(np.sum(scores[i] >= top - width)))
        # The codes of the close candidates, per control.
        near = scores[i] >= top - spread_width_db
        for control, name in enumerate(CONTROL_NAMES):
            chosen = codes[near, control]
            spreads[name].append(int(chosen.max() - chosen.min()))
    used = len(counts[widths_db[0]]) if widths_db else 0

    def median(values: list[int]) -> float | None:
        """Median of a list, or None if it is empty."""
        return float(np.median(values)) if values else None

    return {
        "scenarios": used,
        "median_within": {f"{width:g}": median(counts[width]) for width in widths_db},
        "median_code_spread": {name: median(spreads[name]) for name in CONTROL_NAMES},
        "distinct_best": len(winners),
    }


def fixed_setting_regrets(
    scores: np.ndarray,
    levels: Sequence[dict[str, str]],
    rows: Sequence[int],
    base_rows: Sequence[int],
    reference_index: int,
    candidate_ids: Sequence[str],
) -> dict:
    """Regret (dB) of fixed CTLE settings on the given rows, each against the rows' best candidate.

    * in_sample_constant: the one candidate with the highest mean score over
      these rows (the report's best constant; optimistic);
    * loo_constant: the same, chosen on the other rows (leave-one-out);
    * loo_loss_table: one candidate per loss level, chosen on the other rows
      of the same loss (leave-one-out; NaN when a loss has a single row);
    * base_constant and base_loss_table: both chosen on all base-family rows,
      then used here (a setting picked under nominal conditions);
    * reference: the reference candidate (its regret is the headroom).

    Each entry is a describe() result; the chosen IDs are listed too.
    """
    rows = list(rows)
    base_rows = list(base_rows)
    family = scores[rows]
    family_levels = [levels[i] for i in rows]
    oracle = family.max(axis=1)
    nan = np.full(len(rows), np.nan)
    # In-sample constant: chosen on these very rows.
    constant = stage1a_analysis.best_constant_column(family)
    in_sample = nan if constant is None else stage1a_analysis.finite_difference(oracle, family[:, constant])
    # Leave-one-out constant and loss table (lookup_policy_regret leaves each row out of its own group).
    loo = stage1a_analysis.lookup_policy_regret(family, stage1a_analysis.factor_groups(family_levels, ()), leave_one_out=True)
    loo_loss = stage1a_analysis.lookup_policy_regret(
        family, stage1a_analysis.factor_groups(family_levels, ("loss",)), leave_one_out=True
    )
    # Choices made on the base family.
    base = scores[base_rows]
    base_constant = stage1a_analysis.best_constant_column(base)
    base_constant_regret = nan if base_constant is None else stage1a_analysis.finite_difference(oracle, family[:, base_constant])
    # One base-family choice per loss level.
    table = {}
    for loss in _losses(levels, base_rows):
        members = [k for k, i in enumerate(base_rows) if levels[i]["loss"] == loss]
        table[loss] = stage1a_analysis.best_constant_column(base[members])
    base_table_regret = np.full(len(rows), np.nan)
    for k, level in enumerate(family_levels):
        choice = table.get(level["loss"])
        # A loss level without base rows has no table entry.
        if choice is not None:
            base_table_regret[k] = float(stage1a_analysis.finite_difference(oracle[k], family[k, choice]))
    # The reference candidate's regret is its headroom.
    reference = stage1a_analysis.finite_difference(oracle, family[:, reference_index])

    def name_of(column: int | None) -> str | None:
        """Candidate ID of a column, or None."""
        return None if column is None else candidate_ids[column]

    return {
        "in_sample_constant": describe(in_sample),
        "loo_constant": describe(loo),
        "loo_loss_table": describe(loo_loss),
        "base_constant": describe(base_constant_regret),
        "base_loss_table": describe(base_table_regret),
        "reference": describe(reference),
        "in_sample_constant_id": name_of(constant),
        "base_constant_id": name_of(base_constant),
        "base_loss_table_ids": {loss: name_of(column) for loss, column in table.items()},
    }


def coarse_to_fine_quality(regrets: np.ndarray, evaluations: np.ndarray, mean_limit_db: float, p95_limit_db: float) -> dict:
    """Coarse-to-fine regret (dB) against a quality bar: mean at most mean_limit_db, p95 at most p95_limit_db."""
    stats = describe(regrets)
    finite = regrets[np.isfinite(regrets)]
    # Shares of scenarios above each limit (None without a finite regret).
    over_mean = float(np.mean(finite > mean_limit_db)) if finite.size else None
    over_p95 = float(np.mean(finite > p95_limit_db)) if finite.size else None
    # The bar holds when both statistics are within their limits.
    meets = stats["mean"] is not None and stats["mean"] <= mean_limit_db and stats["p95"] <= p95_limit_db
    return {
        "regret_db": stats,
        "share_over_mean_limit": over_mean,
        "share_over_p95_limit": over_p95,
        "mean_evaluations": stage1a_analysis.finite_mean(evaluations),
        "meets_bar": bool(meets),
    }


def paired_changes(scores: np.ndarray, reference_index: int, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """(best change, reference change, headroom change) in dB for every (new, old) row pair.

    Each change is the new scenario minus the old one; the headroom change is
    the best change minus the reference change. NaN where a score is invalid.
    """
    oracle = scores.max(axis=1)
    reference = scores[:, reference_index]
    changes = np.full((len(pairs), 3), np.nan)
    for k, (new, old) in enumerate(pairs):
        best_change = float(stage1a_analysis.finite_difference(oracle[new], oracle[old]))
        reference_change = float(stage1a_analysis.finite_difference(reference[new], reference[old]))
        changes[k] = (best_change, reference_change, best_change - reference_change)
    return changes


def _group_means(changes: np.ndarray, keys: Sequence[str]) -> dict[str, dict]:
    """Mean of every change column per group key, with the group's size."""
    result = {}
    for key in dict.fromkeys(keys):
        members = [k for k, other in enumerate(keys) if other == key]
        block = changes[members]
        result[key] = {
            "scenarios": len(members),
            "best_change_db": stage1a_analysis.finite_mean(block[:, 0]),
            "reference_change_db": stage1a_analysis.finite_mean(block[:, 1]),
            "headroom_change_db": stage1a_analysis.finite_mean(block[:, 2]),
        }
    return result


# ------------------------------------------------------------------ analysis
def analyze_profile(run: Stage1bRun, profile: str, settings: AnalysisSettings) -> dict:
    """Every analysis of one receiver profile (see the module docstring for the list)."""
    data = run.profiles[profile]
    scores = data.scores
    levels = run.levels
    # Best score per row for each catalog, and the full catalog's best column and its sampling offset.
    oracles = {name: masked_oracle(scores, mask) for name, mask in run.catalog_masks.items()}
    best = stage1a_analysis.oracle_columns(scores)
    offsets = best_offsets(data.sampling_offset_ui, best)
    reference = scores[:, run.reference_index]
    base_rows = family_rows(run, "base")
    metrics = run.manifest["metrics"]

    # 1. Gate recap: mean headroom over the reference in the gate family, per catalog.
    gate_rows = family_rows(run, metrics["gate_family"])
    gate_headroom = {
        name: stage1a_analysis.finite_mean(stage1a_analysis.finite_difference(oracles[name][gate_rows], reference[gate_rows]))
        for name in run.catalog_masks
    }
    gate_value = gate_headroom.get(metrics["gate_catalog"])
    gate = {
        "mean_headroom_db": gate_headroom,
        "pass": None if gate_value is None else bool(gate_value >= metrics["gate_threshold_db"]),
    }

    # Sections 2, 3 and 5 to 8, per family present in the run.
    families = {}
    for family in diag.FAMILIES:
        rows = family_rows(run, family)
        if not rows:
            continue
        # Timing shifts per crosstalk level and loss.
        timing = {}
        for crosstalk in _crosstalk_levels(levels, rows):
            members = [i for i in rows if levels[i]["crosstalk"] == crosstalk]
            timing[crosstalk] = {
                loss: timing_shift_counts(offsets, [i for i in members if levels[i]["loss"] == loss], settings.timing_shift_ui)
                for loss in _losses(levels, members)
            }
        families[family] = {
            "floor": floor_counts(reference, oracles, rows, settings.operational_floor_db),
            "best_snr_by_loss_db": mean_by_level(oracles[FULL_CATALOG], levels, rows, "loss"),
            "timing": timing,
            "edges": edge_gains(scores, run.codes, rows),
            "surface": surface_shape(scores, run.codes, rows, settings.tie_widths_db, settings.spread_width_db),
            "fixed_settings": fixed_setting_regrets(
                scores, levels, rows, base_rows, run.reference_index, run.candidate_ids
            ),
            "coarse_to_fine": coarse_to_fine_quality(
                run.coarse_to_fine_regret_db[profile][rows],
                run.coarse_to_fine_evaluations[profile][rows],
                settings.mean_regret_limit_db,
                settings.p95_regret_limit_db,
            ),
        }

    # 4. Stale choice, extended family: per crosstalk level and loss.
    extended_pairs = paired_rows(run, "extended")
    extended_stale = stale_regrets(scores, extended_pairs)
    stale_groups = {}
    for crosstalk in _crosstalk_levels(levels, [new for new, _ in extended_pairs]):
        group = {}
        for loss in _losses(levels, [new for new, _ in extended_pairs]):
            members = [k for k, (new, _) in enumerate(extended_pairs) if levels[new]["crosstalk"] == crosstalk and levels[new]["loss"] == loss]
            if members:
                group[loss] = describe(extended_stale[members])
        stale_groups[crosstalk] = group

    # 4. Stale choice, stress family: per variant and center loss, and whether
    # the center's best candidate was timing-shifted.
    stress_pairs = paired_rows(run, "stress")
    stress_stale = stale_regrets(scores, stress_pairs)
    stress = {}
    for k, (new, old) in enumerate(stress_pairs):
        variant = run.scenarios[new]["variant"]
        stress.setdefault(variant, {})[levels[new]["loss"]] = {
            "regret_db": stress_stale[k],
            "center_shifted": bool(np.isfinite(offsets[old]) and abs(offsets[old]) > settings.timing_shift_ui),
        }

    # 9. Extended minus base, by loss and by crosstalk.
    changes = paired_changes(scores, run.reference_index, extended_pairs)
    by_loss = _group_means(changes, [f"{levels[new]['loss']}" for new, _ in extended_pairs])
    by_crosstalk = _group_means(changes, [levels[new]["crosstalk"] for new, _ in extended_pairs])
    # Losses in increasing order.
    by_loss = {loss: by_loss[loss] for loss in sorted(by_loss, key=float)}

    # One record per scenario, for drill-down in analysis.json.
    stale_of = {new: value for (new, _), value in zip(extended_pairs + stress_pairs, np.concatenate([extended_stale, stress_stale]))}
    records = []
    for i, item in enumerate(run.scenarios):
        records.append(
            {
                "scenario_id": item["scenario_id"],
                "family": item["family"],
                "variant": item["variant"],
                "base_id": item["base_id"],
                "oracle_id": run.candidate_ids[best[i]] if best[i] >= 0 else None,
                "oracle_snr_db": oracles[FULL_CATALOG][i],
                "reference_snr_db": reference[i],
                "headroom_db": float(stage1a_analysis.finite_difference(oracles[FULL_CATALOG][i], reference[i])),
                "oracle_sampling_offset_ui": offsets[i],
                "timing_shifted": bool(np.isfinite(offsets[i]) and abs(offsets[i]) > settings.timing_shift_ui),
                "stale_regret_db": stale_of.get(i),
                "coarse_to_fine_regret_db": run.coarse_to_fine_regret_db[profile][i],
            }
        )

    return {
        "gate": gate,
        "families": families,
        "stale_extended": {"all": describe(extended_stale), "by_crosstalk_and_loss": stale_groups},
        "stale_stress": stress,
        "extended_minus_base": {"by_loss": by_loss, "by_crosstalk": by_crosstalk},
        "scenarios": records,
    }


def analyze(run: Stage1bRun, settings: AnalysisSettings = AnalysisSettings()) -> dict:
    """The full analysis of a run: run information, settings, and every profile's results."""
    manifest = run.manifest
    config = manifest["evaluator_config"]
    return {
        "analysis_version": ANALYSIS_VERSION,
        "run": {
            "paths": [str(path) for path in run.paths],
            "benchmark_id": manifest["benchmark_id"],
            "diagnostic_version": manifest["diagnostic_version"],
            "trainer": config["trainer"],
            "measurement_symbols": config["measurement_symbols"],
            "quick": manifest.get("quick"),
            "scenarios": len(run.scenario_ids),
            "family_sizes": {family: len(family_rows(run, family)) for family in diag.FAMILIES},
            "candidates": len(run.candidate_ids),
            "reference_id": run.candidate_ids[run.reference_index],
            "gate": {key: manifest["metrics"][key] for key in ("gate_family", "gate_catalog", "gate_threshold_db")},
            "stress_variants": [variant["name"] for variant in manifest["families"].get("stress", {}).get("variants", [])],
        },
        "settings": asdict(settings),
        "profiles": {name: analyze_profile(run, name, settings) for name in run.profiles},
    }


# ------------------------------------------------------------------- output
def _fmt(value, digits: int = 2) -> str:
    """A number for the tables, or "n/a" if it is missing (shared with the Stage 1a analysis)."""
    return stage1a_analysis._fmt(value, digits)


def _percent(value) -> str:
    """A share as a whole percentage, or "n/a"."""
    return "n/a" if value is None else f"{100 * value:.0f}%"


def _median_text(value) -> str:
    """A median count without rounding: 8 stays "8", 7.5 stays "7.5"; "n/a" if missing."""
    return "n/a" if value is None else f"{value:g}"


def render_markdown(analysis: dict) -> str:
    """analysis.md: the tables of every section, with a short explanation each."""
    run = analysis["run"]
    settings = analysis["settings"]
    profiles = analysis["profiles"]
    names = list(profiles)
    floor = settings["operational_floor_db"]
    sizes = ", ".join(f"{family} {count}" for family, count in run["family_sizes"].items())
    lines = [
        f"# Stage 1b analysis of {', '.join(f'`{path}`' for path in run['paths'])}",
        "",
        f"Benchmark `{run['benchmark_id']}`, diagnostic `{run['diagnostic_version']}`, trainer `{run['trainer']}`, "
        f"{run['scenarios']} scenarios ({sizes}), {run['candidates']} candidates, profiles {', '.join(names)}. "
        f"Reference candidate `{run['reference_id']}`. Analysis `{analysis['analysis_version']}`.",
        "",
        "The run's own `report.md` has the gate, the consistency check and the main tables. This file adds the "
        "checks below, computed from `candidate_scores.csv`, `scenario_summary.csv` and `manifest.json`; nothing "
        "is measured again. Scores are the minimum eye SNR of the three PAM4 eyes; every table uses the "
        f"{FULL_CATALOG}-candidate catalog unless it says otherwise.",
        "",
    ]

    # 1. Gate recap.
    gate = run["gate"]
    lines += [
        "## 1. Gate recap",
        "",
        f"Mean headroom over `{run['reference_id']}` in the `{gate['gate_family']}` family, recomputed from the "
        f"candidate scores. The gate needs at least {_fmt(gate['gate_threshold_db'])} dB with {gate['gate_catalog']} "
        "candidates for at least one profile.",
        "",
        "| Profile | Mean headroom: " + " / ".join(diag.CATALOG_NAMES) + " candidates (dB) | Gate |",
        "|---|---|---|",
    ]
    for name in names:
        entry = profiles[name]["gate"]
        values = " / ".join(_fmt(entry["mean_headroom_db"].get(catalog)) for catalog in diag.CATALOG_NAMES)
        verdict = "n/a" if entry["pass"] is None else ("pass" if entry["pass"] else "fail")
        lines.append(f"| {name} | {values} | {verdict} |")
    lines.append("")

    # 2. Pass or fail at the floor.
    lines += [
        f"## 2. Pass or fail at {_fmt(floor, 1)} dB",
        "",
        f"Rescued: the reference is below {_fmt(floor, 1)} dB and the best candidate of the catalog reaches it, so "
        "the CTLE choice decides pass or fail. Fails anyway: even the best of all candidates stays below it.",
        "",
        "| Profile | Family | Reference passes | Rescued by " + " / ".join(diag.CATALOG_NAMES) + " | Fails anyway | Best SNR per loss (dB) |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        for family, entry in profiles[name]["families"].items():
            counts = entry["floor"]
            rescued = " / ".join(str(counts["rescued"][catalog]) for catalog in diag.CATALOG_NAMES)
            by_loss = ", ".join(f"{loss} dB: {_fmt(value, 1)}" for loss, value in entry["best_snr_by_loss_db"].items())
            lines.append(
                f"| {name} | {family} | {counts['reference_passes']} of {counts['scenarios']} | {rescued} | "
                f"{counts['fails_anyway']} | {by_loss} |"
            )
    lines.append("")

    # 3. Timing shifts.
    shift = settings["timing_shift_ui"]
    lines += [
        "## 3. Timing shifts of the best candidate",
        "",
        f"Scenarios whose best candidate samples more than {_fmt(shift)} UI from the pulse peak, out of all, with the "
        "mean offset of the best candidates (UI). With crosstalk at a fixed phase (base and stress families), a "
        "Mueller-Mueller profile can win by choosing a CTLE that moves its sampling instant to a quiet aggressor "
        "phase. Such a choice is fragile: it fails when the aggressor clock drifts (the extended family and the "
        "`xt-drift` variant).",
        "",
        "| Profile | Family | Crosstalk | Per loss: shifted of all (mean offset) |",
        "|---|---|---|---|",
    ]
    for name in names:
        for family, entry in profiles[name]["families"].items():
            for crosstalk, by_loss in entry["timing"].items():
                cells = ", ".join(
                    f"{loss} dB: {counts['shifted']} of {counts['scenarios']} ({_fmt(counts['mean_offset_ui'], 3)})"
                    for loss, counts in by_loss.items()
                )
                lines.append(f"| {name} | {family} | {crosstalk} | {cells} |")
    lines.append("")

    # 4. Stale choice.
    lines += [
        "## 4. Stale choice: keeping the CTLE picked before a term appeared",
        "",
        "Stale regret is the new scenario's best score minus the new scenario's score of the candidate that was "
        "best before. Extended family: the base scenario's best, kept in its extended version.",
        "",
        "| Profile | All: mean / p95 / max (dB) | Per crosstalk and loss: mean / max (dB) |",
        "|---|---|---|",
    ]
    for name in names:
        entry = profiles[name]["stale_extended"]
        overall = " / ".join(_fmt(entry["all"][key]) for key in ("mean", "p95", "max"))
        groups = "; ".join(
            f"{crosstalk} " + ", ".join(f"{loss} dB: {_fmt(stats['mean'])} / {_fmt(stats['max'])}" for loss, stats in by_loss.items())
            for crosstalk, by_loss in entry["by_crosstalk_and_loss"].items()
        )
        lines.append(f"| {name} | {overall} | {groups or 'n/a'} |")
    lines.append("")
    # Stress: one row per variant, one column per profile, the center losses inside each cell.
    variants = [variant for variant in run["stress_variants"] if any(variant in profiles[name]["stale_stress"] for name in names)]
    if variants:
        lines += [
            "Stress family: the center's best, kept in the variant (dB, per center loss). A star marks a center "
            f"whose best candidate is timing-shifted (section 3), so the value includes the loss of its quiet phase. "
            "Variant definitions are in the run's `report.md`.",
            "",
            "| Variant | " + " | ".join(names) + " | Mean |",
            "|---|" + "---|" * (len(names) + 1),
        ]
        for variant in variants:
            cells = []
            values = []
            for name in names:
                by_loss = profiles[name]["stale_stress"].get(variant, {})
                parts = []
                for loss in sorted(by_loss, key=float):
                    value = by_loss[loss]
                    parts.append(f"{loss} dB: {_fmt(value['regret_db'])}{'*' if value['center_shifted'] else ''}")
                    values.append(value["regret_db"])
                cells.append(", ".join(parts) or "n/a")
            lines.append(f"| `{variant}` | " + " | ".join(cells) + f" | {_fmt(stage1a_analysis.finite_mean(values))} |")
        lines.append("")

    # 5. Catalog edges.
    first_profile = profiles[names[0]]
    sample = next(iter(first_profile["families"].values()))["edges"]
    columns = [(control, side) for control in CONTROL_NAMES if sample[control] is not None for side in ("first", "last")]
    header = " | ".join(f"{control} {sample[control][side]['code']}" for control, side in columns)
    lines += [
        "## 5. Catalog edges",
        "",
        "For each control and edge code: the number of scenarios whose best candidate uses that code, then the gain "
        "of that code (best of all minus best without it, every other code free) as mean / max in dB. A small gain "
        "means the edge does not limit the catalog. Stage code -2 and shelf code 4 give the most peaking.",
        "",
        f"| Profile | Family | {header} |",
        "|---|---|" + "---|" * len(columns),
    ]
    for name in names:
        for family, entry in profiles[name]["families"].items():
            cells = []
            for control, side in columns:
                edge = entry["edges"][control][side]
                cells.append(
                    f"{edge['count']}: {_fmt(edge['mean_gain_db'])} / {_fmt(edge['max_gain_db'])}" if edge["count"] else "0"
                )
            lines.append(f"| {name} | {family} | " + " | ".join(cells) + " |")
    lines.append("")

    # 6. Score surface.
    widths = settings["tie_widths_db"]
    lines += [
        "## 6. Score surface near the best candidate",
        "",
        "Median number of candidates within each distance of the best one (the best one included), the median "
        f"spread of each control's codes among the candidates within {_fmt(settings['spread_width_db'])} dB "
        "(largest minus smallest code), and the number of distinct best candidates. Large counts and spreads mean "
        "a flat top: many settings are almost as good, so a selector is judged by its regret, not by finding the "
        "exact best candidate.",
        "",
        "| Profile | Family | " + " | ".join(f"{width:g} dB" for width in widths) + " | Spread: " + " / ".join(CONTROL_NAMES) + " | Distinct best |",
        "|---|---|" + "---|" * len(widths) + "---|---|",
    ]
    for name in names:
        for family, entry in profiles[name]["families"].items():
            surface = entry["surface"]
            counts = " | ".join(_median_text(surface["median_within"][f"{width:g}"]) for width in widths)
            spread = " / ".join(_median_text(surface["median_code_spread"][control]) for control in CONTROL_NAMES)
            lines.append(f"| {name} | {family} | {counts} | {spread} | {surface['distinct_best']} of {surface['scenarios']} |")
    lines.append("")

    # 7. Fixed settings.
    lines += [
        "## 7. Fixed settings: mean regret against the best candidate (dB)",
        "",
        "In sample: one CTLE chosen on the family's own scenarios (the report's best constant; optimistic). "
        "Leave-one-out: chosen without the scenario it is scored on. Loss table: one CTLE per loss level "
        "(the loss treated as known). Base-chosen: chosen on all base scenarios, then used in this family. "
        "Reference: the reference CTLE (its regret is the headroom). The leave-one-out columns also show the "
        "95th percentile.",
        "",
        "| Profile | Family | In sample | Leave-one-out | Loss table, leave-one-out | Base-chosen | Base-chosen loss table | Reference |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for family, entry in profiles[name]["families"].items():
            fixed = entry["fixed_settings"]
            lines.append(
                f"| {name} | {family} | {_fmt(fixed['in_sample_constant']['mean'])} | "
                f"{_fmt(fixed['loo_constant']['mean'])} (p95 {_fmt(fixed['loo_constant']['p95'])}) | "
                f"{_fmt(fixed['loo_loss_table']['mean'])} (p95 {_fmt(fixed['loo_loss_table']['p95'])}) | "
                f"{_fmt(fixed['base_constant']['mean'])} | {_fmt(fixed['base_loss_table']['mean'])} | "
                f"{_fmt(fixed['reference']['mean'])} |"
            )
    lines.append("")

    # 8. Coarse-to-fine against the plan's bar.
    mean_limit = settings["mean_regret_limit_db"]
    p95_limit = settings["p95_regret_limit_db"]
    lines += [
        "## 8. Coarse-to-fine against the quality bar",
        "",
        f"The V2 plan's bar (section 8): mean regret at most {_fmt(mean_limit)} dB and 95th percentile at most "
        f"{_fmt(p95_limit)} dB. Coarse-to-fine was replayed on the stored measurements, so this is its regret with "
        "the full evaluator.",
        "",
        f"| Profile | Family | Regret mean / p95 / max (dB) | Share above {_fmt(mean_limit)} dB | "
        f"Share above {_fmt(p95_limit)} dB | Evaluations, mean | Meets the bar |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for family, entry in profiles[name]["families"].items():
            quality = entry["coarse_to_fine"]
            regret = quality["regret_db"]
            lines.append(
                f"| {name} | {family} | {_fmt(regret['mean'])} / {_fmt(regret['p95'])} / {_fmt(regret['max'])} | "
                f"{_percent(quality['share_over_mean_limit'])} | {_percent(quality['share_over_p95_limit'])} | "
                f"{_fmt(quality['mean_evaluations'], 1)} | {'yes' if quality['meets_bar'] else 'no'} |"
            )
    lines.append("")

    # 9. Extended minus base.
    lines += [
        "## 9. Extended minus base, by loss and by crosstalk",
        "",
        "Each extended scenario minus its base scenario (paired: the same random streams), as means in dB.",
        "",
        "| Profile | Group | Best SNR change | Reference SNR change | Headroom change | Scenarios |",
        "|---|---|---|---|---|---|",
    ]
    for name in names:
        changes = profiles[name]["extended_minus_base"]
        groups = [(f"loss {loss} dB", values) for loss, values in changes["by_loss"].items()]
        groups += [(f"crosstalk {level}", values) for level, values in changes["by_crosstalk"].items()]
        for label, values in groups:
            lines.append(
                f"| {name} | {label} | {_fmt(values['best_change_db'])} | {_fmt(values['reference_change_db'])} | "
                f"{_fmt(values['headroom_change_db'])} | {values['scenarios']} |"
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
    # allow_nan=False makes sure no NaN slips into the JSON file (json_ready turns them into null).
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(stage1a_analysis.json_ready(analysis), stream, indent=2, allow_nan=False)
        stream.write("\n")
    return markdown_path, json_path


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze a Stage 1b diagnostic run (the output directory of serdes_sim.ctle_v2b_diagnostic)."
    )
    parser.add_argument(
        "runs",
        type=Path,
        nargs="+",
        help="Stage 1b output directory; for a run split by profile, give every directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"directory for {MARKDOWN_NAME} and {JSON_NAME} (default: the first run directory; "
        "earlier analysis files are replaced)",
    )
    parser.add_argument(
        "--operational-floor-db",
        type=float,
        default=DEFAULT_OPERATIONAL_FLOOR_DB,
        help=f"eye SNR a link needs to pass, in section 2 (default {DEFAULT_OPERATIONAL_FLOOR_DB:g})",
    )
    args = parser.parse_args(argv)

    # Read every directory as one run, analyze it and write the two files.
    run = load_stage1b_runs(args.runs)
    settings = AnalysisSettings(operational_floor_db=args.operational_floor_db)
    analysis = analyze(run, settings)
    markdown_path, json_path = write_analysis(args.output or args.runs[0], analysis)
    print(f"Wrote {markdown_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
