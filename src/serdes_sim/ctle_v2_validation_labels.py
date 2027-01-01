"""Stage 2 validation labels: full-evaluator scores on two new scenario families.

The Stage 2 physics selector (ctle_physics_v2) is checked against labels:
the full evaluator's score of every candidate. The Stage 1b run gives labels
for its base, extended and stress families. Its analysis left two gaps, and
this tool fills them with two more families, both with drifting aggressor
clocks:

* continuous (default 32 scenarios): every factor drawn at a continuous value
  by Latin hypercube sampling instead of the 3 x 2 x 2 x 2 grid: loss, skin
  share, input and post-CTLE noise, crosstalk (ICN), HF-stage noise, RLM, TX
  SNR and random jitter. A quarter of the scenarios have no aggressors.
* stress-drift (24 scenarios): the Stage 1b stress variants on the same two
  centers, but with the aggressor clocks 100 ppm off the victim's. In the
  Stage 1b stress family the aggressors keep a fixed phase, and the best
  candidate often exploits that phase; here every variant is free of that
  artifact.

For every receiver profile (P1-P4) and scenario, all 1715 candidates are
measured with the Stage 1b benchmark (ml-equalizer-3stage-sim-v2b), as in
the Stage 1b diagnostic. The files have the Stage 1b layout, so the Stage 1a
analysis loader and the selector evaluation (ctle_v2_selector) read them.

Usage (the output directory must not exist yet):

    python -m serdes_sim.ctle_v2_validation_labels --output data/ml_equalizer/v2-stage2-labels

Each finished task is kept in '<output>.checkpoint'. If the run stops, repeat
the same command with --resume to measure only the tasks still missing.
"""

from __future__ import annotations

import argparse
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
from . import ctle_v2b_diagnostic as diag
from .ctle_benchmark_v2 import (
    BENCHMARK_ID_V2B,
    RECEIVER_PROFILES,
    TRAINERS,
    CtleBenchmarkV2Config,
    CtleScenarioV2,
    TransmitterImpairment,
    input_noise_sigma,
)
from .ctle_cascade_v2 import CtleV2Candidate, v1_reference_candidate
from .ctle_v2_checkpoint import Checkpoint
from .ctle_v2_analysis import finite_difference

# Version of these families and their sampling. Change it whenever one of them
# changes, so label runs from different definitions cannot be mixed.
DIAGNOSTIC_VERSION = "v2-stage2-labels-v1"

# Default output folders.
DEFAULT_OUTPUT = Path("data/ml_equalizer/v2-stage2-labels")
DEFAULT_QUICK_OUTPUT = Path("data/ml_equalizer/v2-stage2-labels-quick")

# The two families, in report order.
FAMILIES = ("continuous", "stress-drift")

# Size and root seed of the continuous family. The seed drives the sampling and
# the scenarios' own seeds; another seed gives a new, independent family.
DEFAULT_COUNT = 32
DEFAULT_SEED = 2027

# Aggressor clock offset of both families (as the Stage 1b extended family).
DRIFT_PPM = diag.EXTENDED_DRIFT_PPM

# Quick mode: a few scenarios and short streams, only to check the command.
QUICK_COUNT = 2
QUICK_SYMBOLS = 4_000
QUICK_STRESS_IDS = ("sdrift-center-loss-12-skin-065-noise-low-xt-icn3",)


@dataclass(frozen=True)
class ContinuousFactor:
    """One factor of the continuous family: its name and sampling range."""

    name: str  # the factor, e.g. "loss_db"
    low: float  # smallest value drawn
    high: float  # largest value drawn
    decimals: int  # the drawn value is rounded to this many decimals (readable manifests)

    def __post_init__(self) -> None:
        # A real, non-empty range.
        if not (np.isfinite(self.low) and np.isfinite(self.high) and self.low < self.high):
            raise ValueError(f"{self.name}: low and high must be finite with low < high")
        if isinstance(self.decimals, bool) or not isinstance(self.decimals, int) or self.decimals < 0:
            raise ValueError(f"{self.name}: decimals must be a non-negative integer")


# The factors and their ranges (V2 plan, section 7.1, inside the Stage 1b grid's
# loss range so the family interpolates). ICN is drawn from -1 to 3 mV and a
# value below zero means no aggressors, so about a quarter of the scenarios have none.
CONTINUOUS_FACTORS = (
    ContinuousFactor("loss_db", 12.0, 28.0, 2),  # channel loss at Nyquist, dB
    ContinuousFactor("skin_fraction", 0.35, 0.65, 3),  # skin-effect share of that loss
    ContinuousFactor("input_noise_mv", 2.0, 5.0, 2),  # input-referred noise after the AFE, mV rms
    ContinuousFactor("post_noise_mv", 1.0, 2.0, 2),  # post-CTLE noise, mV rms
    ContinuousFactor("icn_mv", -1.0, 3.0, 2),  # crosstalk ICN, mV rms (below 0: none)
    ContinuousFactor("hf_noise_mv", 0.7, 3.0, 2),  # HF-stage noise, mV rms after the AFE
    ContinuousFactor("tx_rlm", 0.92, 1.0, 3),  # inner-level ratio of the transmitter
    ContinuousFactor("tx_snr_db", 29.0, 33.0, 2),  # TX SNR, dB
    ContinuousFactor("jitter_rms_ui", 0.0, 0.02, 4),  # random jitter, UI rms
)


@dataclass(frozen=True)
class LabelScenario:
    """One declared scenario of this tool: its ID, family, origin and what is simulated.

    The fields have the names of the Stage 1b diagnostic's scenarios, so its
    scenario_metadata and candidate_rows functions can write them.
    """

    scenario_id: str  # e.g. "cont-07" or "sdrift-rlm-loss-12-skin-065-noise-low-xt-icn3"
    family: str  # "continuous" or "stress-drift"
    variant: str  # stress variant name ("center" for the plain center); "" for continuous
    base_id: str  # the Stage 1a scenario it is built from ("" for continuous)
    noise: stage1a.NoiseSetting  # declared noise level
    crosstalk: stage1a.CrosstalkSetting  # declared crosstalk level
    hf_noise_mv: float  # declared sigma_HF in mV rms (0 = none)
    scenario: CtleScenarioV2  # the evaluator's scenario, in level units
    factors: dict = field(default_factory=dict, compare=False)  # continuous family: the drawn factor values

    def __post_init__(self) -> None:
        # Only this tool's families.
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        # A stress-drift scenario names its variant; a continuous one has none.
        if (self.family == "stress-drift") != bool(self.variant):
            raise ValueError("a stress-drift scenario needs a variant name, and only such a scenario has one")
        if not (np.isfinite(self.hf_noise_mv) and self.hf_noise_mv >= 0):
            raise ValueError("hf_noise_mv must be finite and non-negative")


# ---------------------------------------------------------------- sampling
def latin_hypercube(count: int, dimensions: int, rng: np.random.Generator) -> np.ndarray:
    """`count` points in the unit cube [0, 1)**dimensions, one per stratum in every dimension.

    Each dimension is cut into `count` equal strata. Every stratum gets
    exactly one point, at a uniform position inside it, and the strata are
    matched across dimensions by independent random permutations.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    points = np.empty((count, dimensions))
    for column in range(dimensions):
        # Stratum of every point (a permutation), plus a uniform offset inside it.
        points[:, column] = (rng.permutation(count) + rng.random(count)) / count
    return points


def continuous_values(count: int, seed: int) -> list[dict[str, float]]:
    """The drawn factor values of the continuous family, one dict per scenario."""
    rng = np.random.default_rng(seed)
    unit = latin_hypercube(count, len(CONTINUOUS_FACTORS), rng)
    rows = []
    for point in unit:
        values = {}
        for factor, u in zip(CONTINUOUS_FACTORS, point):
            # Map the unit value onto the factor's range, then round for readable manifests.
            values[factor.name] = round(float(factor.low + u * (factor.high - factor.low)), factor.decimals)
        rows.append(values)
    return rows


# --------------------------------------------------------------- scenarios
def continuous_scenario(index: int, values: dict[str, float], seed: int, config: CtleBenchmarkV2Config) -> LabelScenario:
    """One continuous-family scenario from its drawn factor values.

    Noise levels are declared in mV and converted as in Stage 1a and 1b: the
    input and HF-stage noise by their rms after the AFE, the post-CTLE noise
    directly. Aggressors drift DRIFT_PPM off the victim's clock.
    """
    # One PAM4 level unit in mV (133.3 mV).
    unit = stage1a.LEVEL_UNIT_MV
    # ICN draws at or below zero mean "no aggressors" (written as a plain 0.0, never -0.0).
    icn_mv = values["icn_mv"] if values["icn_mv"] > 0 else 0.0
    # NEXT and FEXT levels for that ICN, as in Stage 1a (None when ICN is 0).
    crosstalk = stage1a.crosstalk_for_icn(icn_mv)
    if crosstalk is not None:
        # The aggressor clocks run DRIFT_PPM off the victim's, so their phase drifts.
        crosstalk = replace(crosstalk, frequency_offset_ppm=DRIFT_PPM)
    scenario = CtleScenarioV2(
        loss_db=values["loss_db"],
        skin_fraction=values["skin_fraction"],
        sigma_in=input_noise_sigma(values["input_noise_mv"] / unit, config.samples_per_ui, config.afe_bandwidth),
        sigma_post=values["post_noise_mv"] / unit,
        # A seed of its own for every scenario, derived from the family's seed.
        seed=seed + index + 1,
        crosstalk=crosstalk,
        transmitter=TransmitterImpairment(rlm=values["tx_rlm"], snr_db=values["tx_snr_db"]),
        sigma_hf=input_noise_sigma(values["hf_noise_mv"] / unit, config.samples_per_ui, config.afe_bandwidth),
        jitter_rms_ui=values["jitter_rms_ui"],
    )
    return LabelScenario(
        scenario_id=f"cont-{index + 1:02d}",
        family="continuous",
        variant="",
        base_id="",
        noise=stage1a.NoiseSetting("continuous", values["input_noise_mv"], values["post_noise_mv"]),
        crosstalk=stage1a.CrosstalkSetting("icn" if crosstalk is not None else "none", icn_mv),
        hf_noise_mv=values["hf_noise_mv"],
        scenario=scenario,
        factors=dict(values),
    )


def stress_drift_scenarios(config: CtleBenchmarkV2Config) -> tuple[LabelScenario, ...]:
    """The stress-drift family: each Stage 1b stress center with drifting aggressors, alone and with every variant.

    The xt-drift variant is left out: on a drifting center it is the center itself.
    """
    by_id = {item.scenario_id: item for item in stage1a.diagnostic_scenarios(config)}
    items = []
    for center_id in diag.STRESS_CENTER_IDS:
        center = by_id[center_id]
        # The center with its aggressors 100 ppm off the victim's clock.
        drifting = replace(center.scenario, crosstalk=replace(center.scenario.crosstalk, frequency_offset_ppm=DRIFT_PPM))
        items.append(
            LabelScenario(
                scenario_id=f"sdrift-center-{center_id}",
                family="stress-drift",
                variant="center",
                base_id=center_id,
                noise=center.noise,
                crosstalk=center.crosstalk,
                hf_noise_mv=0.0,
                scenario=drifting,
            )
        )
        for variant in diag.STRESS_VARIANTS:
            # A drift variant adds nothing to a drifting center.
            if variant.drift_ppm:
                continue
            items.append(
                LabelScenario(
                    scenario_id=f"sdrift-{variant.name}-{center_id}",
                    family="stress-drift",
                    variant=variant.name,
                    base_id=center_id,
                    noise=center.noise,
                    crosstalk=center.crosstalk,
                    hf_noise_mv=variant.hf_noise_mv,
                    scenario=diag.stress_scenario(drifting, variant, config),
                )
            )
    return tuple(items)


def label_scenarios(
    config: CtleBenchmarkV2Config,
    families: Sequence[str] = FAMILIES,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
) -> tuple[LabelScenario, ...]:
    """All declared scenarios of the chosen families (continuous first)."""
    items: list[LabelScenario] = []
    if "continuous" in families:
        for index, values in enumerate(continuous_values(count, seed)):
            items.append(continuous_scenario(index, values, seed, config))
    if "stress-drift" in families:
        items.extend(stress_drift_scenarios(config))
    return tuple(items)


def scenario_metadata(item: LabelScenario) -> dict[str, object]:
    """Everything that defines one scenario, for manifest.json: the Stage 1b fields plus the drawn factors."""
    metadata = diag.scenario_metadata(item)
    metadata["factors"] = dict(item.factors)
    return metadata


# ------------------------------------------------------------------ report
def summarize(
    measured: dict[tuple[str, str], diag.MeasuredScenario],
    profiles: Sequence[str],
    scenarios: Sequence[LabelScenario],
    catalog: Sequence[CtleV2Candidate],
) -> dict[str, object]:
    """Per profile and family: oracle and reference scores, headroom and failures."""
    ids = tuple(candidate.candidate_id for candidate in catalog)
    reference = ids.index(v1_reference_candidate().candidate_id)
    summary: dict[str, object] = {}
    for profile in profiles:
        per_family = {}
        for family in FAMILIES:
            members = [item for item in scenarios if item.family == family]
            if not members:
                continue
            oracle, base, invalid, unlocked = [], [], 0, 0
            for item in members:
                results = measured[(profile, item.scenario_id)].results
                scores = stage1a.candidate_scores({result.candidate_id: result for result in results}, ids)
                # Best candidate and the reference CTLE, in dB.
                oracle.append(float(np.max(scores)))
                base.append(float(scores[reference]))
                # Measurements that failed or did not lock.
                invalid += sum(1 for result in results if not result.valid)
                unlocked += sum(1 for result in results if not result.timing_locked)
            oracle_array = np.array(oracle)
            base_array = np.array(base)
            per_family[family] = {
                "scenarios": len(members),
                "oracle_db": stage1a.describe(oracle_array),
                "reference_db": stage1a.describe(base_array),
                "headroom_db": stage1a.describe(finite_difference(oracle_array, base_array)),
                # Where the reference CTLE misses the 11 dB operational floor but the best one meets it.
                "reference_below_floor_db_11": int(np.sum((base_array < 11.0) & (oracle_array >= 11.0))),
                "invalid_measurements": invalid,
                "unlocked_measurements": unlocked,
            }
        summary[profile] = per_family
    return summary


def render_report(summary: dict[str, object], manifest: dict[str, object]) -> str:
    """report.md: what was measured, and the headroom table."""
    # Numbers print with two decimals, or "n/a" when missing.
    fmt = stage1a._fmt
    # Header: versions, catalog size, trainer, then the two families and the headroom definition.
    lines = [
        "# Stage 2 validation labels",
        "",
        f"Diagnostic `{manifest['diagnostic_version']}`, benchmark `{manifest['benchmark_id']}`, "
        f"{manifest['catalog']['candidates']} candidates, trainer `{manifest['evaluator_config']['trainer']}`"
        + (" (**quick run: not for analysis**)" if manifest["quick"] else "")
        + ".",
        "",
        "Families:",
        "",
        "- **continuous**: Latin hypercube over loss, skin share, noise, ICN, sigma_HF, RLM, TX SNR and jitter; "
        "aggressors drift 100 ppm.",
        "- **stress-drift**: the Stage 1b stress variants on their two centers, with aggressors drifting 100 ppm.",
        "",
        "Headroom is the best candidate's score minus the reference CTLE's (ctle-S0-L2-M2-H2), in dB.",
        "",
        "| Profile | Family | Scenarios | Best (mean dB) | Reference (mean dB) | Headroom mean | Headroom max "
        "| Reference < 11 dB < best | Invalid | Unlocked |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    # One table row per profile and family.
    for profile, families in summary.items():
        for family, row in families.items():
            lines.append(
                f"| {profile} | {family} | {row['scenarios']} | {fmt(row['oracle_db']['mean'])} "
                f"| {fmt(row['reference_db']['mean'])} | {fmt(row['headroom_db']['mean'])} "
                f"| {fmt(row['headroom_db']['max'])} | {row['reference_below_floor_db_11']} "
                f"| {row['invalid_measurements']} | {row['unlocked_measurements']} |"
            )
    lines += ["", "The selector evaluation reads these labels: `python -m serdes_sim.ctle_v2_selector --labels <this folder>`.", ""]
    return "\n".join(lines)


def build_manifest(
    profiles: Sequence[str],
    scenarios: Sequence[LabelScenario],
    config: CtleBenchmarkV2Config,
    catalog: Sequence[CtleV2Candidate],
    families: Sequence[str],
    count: int,
    seed: int,
    quick: bool,
) -> dict[str, object]:
    """Settings, versions and scenario definitions needed to reproduce the run."""
    return {
        # Versions of this tool, the benchmark and the software.
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "benchmark_id": BENCHMARK_ID_V2B,
        "simulator_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "quick": quick,
        # The receiver profiles, the evaluator settings and the catalog measured.
        "profiles": {name: asdict(RECEIVER_PROFILES[name]) for name in profiles},
        "evaluator_config": asdict(config),
        "catalog": {
            "candidates": len(catalog),
            "reference_id": v1_reference_candidate().candidate_id,
            "candidate_ids": [candidate.candidate_id for candidate in catalog],
        },
        "units": {
            "launch_peak_to_peak_mv": stage1a.LAUNCH_PEAK_TO_PEAK_MV,
            "level_unit_mv": stage1a.LEVEL_UNIT_MV,
            "fext_to_next_rms_ratio": stage1a.FEXT_TO_NEXT_RATIO,
        },
        # What the selector evaluation needs to rebuild the same scenarios.
        "sampling": {"families": list(families), "count": count, "seed": seed},
        # How each family is defined, for a reader of the manifest.
        "families": {
            "continuous": {
                "factors": [asdict(factor) for factor in CONTINUOUS_FACTORS],
                "icn_below_zero": "no aggressors",
                "crosstalk_frequency_offset_ppm": DRIFT_PPM,
            },
            "stress-drift": {
                "centers": list(diag.STRESS_CENTER_IDS),
                "crosstalk_frequency_offset_ppm": DRIFT_PPM,
                "variants": [asdict(variant) for variant in diag.STRESS_VARIANTS if not variant.drift_ppm],
            },
        },
        # Every measured scenario, in measurement order (the rows of the label matrices).
        "scenarios": [scenario_metadata(item) for item in scenarios],
    }


# --------------------------------------------------------------------- run
def run_labels(
    output_dir: str | Path,
    profiles: Sequence[str] = tuple(RECEIVER_PROFILES),
    config: CtleBenchmarkV2Config = CtleBenchmarkV2Config(trainer="ls"),
    families: Sequence[str] = FAMILIES,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    scenarios: Sequence[LabelScenario] | None = None,
    workers: int = 1,
    quick: bool = False,
    measure: diag.Measure = diag.measure_scenario,
    progress: Callable[[str], None] | None = print,
    resume: bool = False,
) -> dict[str, object]:
    """Measure every profile and scenario, then write candidate_scores.csv, manifest.json, summary.json and report.md.

    Each finished task (one profile in one scenario) is also kept in the
    folder '<output_dir>.checkpoint' (see ctle_v2_checkpoint). If the run
    stops, rerun it with resume=True (the command's --resume): the finished
    tasks are loaded and only the rest are measured. The folder is deleted
    once the outputs are written.
    """
    output_dir = Path(output_dir)
    # Fail before any work if the results could not be written.
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    # Distinct, known receiver profiles, and a positive worker count.
    profiles = tuple(profiles)
    if not profiles or len(set(profiles)) != len(profiles) or any(p not in RECEIVER_PROFILES for p in profiles):
        raise ValueError(f"profiles must be distinct names from {tuple(RECEIVER_PROFILES)}")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    # The declared scenarios, unless a subset is given (quick mode, tests).
    if scenarios is None:
        scenarios = label_scenarios(config, families, count, seed)
    scenarios = tuple(scenarios)
    if not scenarios or len({item.scenario_id for item in scenarios}) != len(scenarios):
        raise ValueError("scenarios must be non-empty with unique IDs")

    # The Stage 1b catalog (1715 candidates) and its IDs, in catalog order.
    catalog = diag.stage1b_catalog(config.shelf_zero)
    catalog_ids = tuple(candidate.candidate_id for candidate in catalog)
    # One task per profile and scenario; each measures the whole catalog.
    tasks = [(profile, item) for profile in profiles for item in scenarios]
    measured: dict[tuple[str, str], diag.MeasuredScenario] = {}

    def task_key(profile: str, item: LabelScenario) -> str:
        """The checkpoint file name of one task, for example 'P1_cont-07'."""
        return f"{profile}_{item.scenario_id}"

    # The manifest is the run's fingerprint: a checkpoint is resumed only with identical settings and versions.
    manifest = build_manifest(profiles, scenarios, config, catalog, families, count, seed, quick)
    checkpoint = Checkpoint.open(output_dir, diag.json_ready(manifest), resume)
    # Tasks finished by an earlier, stopped run of the same settings.
    task_of_key = {task_key(profile, item): (profile, item) for profile, item in tasks}
    for key, value in checkpoint.load().items():
        # A file that is not one of this run's tasks, or not a whole-catalog result, means a damaged folder.
        if key not in task_of_key:
            raise ValueError(f"{checkpoint.folder} holds an unknown task {key!r}")
        if not isinstance(value, diag.MeasuredScenario) or tuple(r.candidate_id for r in value.results) != catalog_ids:
            raise ValueError(f"{checkpoint.folder}: task {key!r} does not match the catalog")
        profile, item = task_of_key[key]
        measured[(profile, item.scenario_id)] = value
    # Only the tasks not finished yet are measured.
    pending = [(profile, item) for profile, item in tasks if (profile, item.scenario_id) not in measured]
    if measured and progress is not None:
        progress(f"resuming: {len(measured)} of {len(tasks)} tasks were finished earlier")
    start = time.perf_counter()

    def record(done: int, profile: str, item: LabelScenario, evaluations) -> None:
        """Check and keep one task's results (in memory and in the checkpoint), then print a progress line."""
        evaluations = tuple(evaluations)
        # The worker must return the whole catalog, in catalog order.
        if tuple(result.candidate_id for result in evaluations) != catalog_ids:
            raise RuntimeError(f"{profile} {item.scenario_id}: results do not match the catalog")
        # Keep only what the outputs need (compact arrays, not 1715 objects).
        measured[(profile, item.scenario_id)] = diag.compact(evaluations)
        # Save it at once, so a stopped run keeps this task.
        checkpoint.save(task_key(profile, item), measured[(profile, item.scenario_id)])
        if progress is not None:
            # The best candidate of this task, and the time so far.
            scores = stage1a.candidate_scores({result.candidate_id: result for result in evaluations}, catalog_ids)
            best = stage1a.best_index(scores, catalog_ids)
            best_text = "no valid candidate" if best is None else f"best {catalog_ids[best]} {scores[best]:.2f} dB"
            minutes = (time.perf_counter() - start) / 60
            progress(f"[{done}/{len(tasks)}] {profile} {item.scenario_id}: {best_text} ({minutes:.1f} min)")

    # The progress count starts after the tasks finished earlier.
    first = len(measured) + 1
    if workers == 1:
        # In-process: simplest to debug, and what the tests use.
        for done, (profile, item) in enumerate(pending, start=first):
            record(done, profile, item, measure(profile, item.scenario, config))
    elif pending:
        # Worker processes; results are stored by key, so completion order does not matter.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(measure, profile, item.scenario, config): (profile, item) for profile, item in pending}
            for done, future in enumerate(as_completed(futures), start=first):
                profile, item = futures[future]
                record(done, profile, item, future.result())

    # Write the four outputs.
    output_dir.mkdir(parents=True, exist_ok=False)
    # The same candidate file as the Stage 1b diagnostic.
    diag.write_csv(
        output_dir / "candidate_scores.csv",
        diag.CANDIDATE_FIELDS,
        diag.candidate_rows(measured, profiles, scenarios, catalog),
    )
    diag.write_json(output_dir / "manifest.json", diag.json_ready(manifest))
    summary = summarize(measured, profiles, scenarios, catalog)
    diag.write_json(output_dir / "summary.json", diag.json_ready(summary))
    with (output_dir / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(render_report(summary, manifest))
    # The outputs are complete, so the checkpoint is no longer needed.
    checkpoint.remove()
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Stage 2 validation labels: full-evaluator scores of the 1715 candidates "
        "on the continuous and stress-drift families."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"new output directory, must not exist (default {DEFAULT_OUTPUT}, or {DEFAULT_QUICK_OUTPUT} with --quick)",
    )
    parser.add_argument(
        "--profiles",
        type=lambda text: diag.parse_names(text.upper(), tuple(RECEIVER_PROFILES), "profiles"),
        default=tuple(RECEIVER_PROFILES),
        help="comma-separated receiver profiles (default P1,P2,P3,P4)",
    )
    parser.add_argument(
        "--families",
        type=lambda text: diag.parse_names(text.lower(), FAMILIES, "families"),
        default=FAMILIES,
        help="comma-separated families (default continuous,stress-drift)",
    )
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help=f"continuous scenarios (default {DEFAULT_COUNT})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"root seed of the continuous family (default {DEFAULT_SEED})")
    parser.add_argument(
        "--trainer",
        choices=TRAINERS,
        default="ls",
        help="equalizer training: ls = converged least squares (default), nlms = adaptive, about 15x slower",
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
        help=f"{QUICK_COUNT} continuous scenarios, one stress-drift scenario and {QUICK_SYMBOLS:,} symbols; not for analysis",
    )
    args = parser.parse_args(argv)
    # The continuous family needs at least one scenario.
    if args.count < 1:
        parser.error("--count must be at least 1")

    # Short streams in quick mode, the benchmark's streams otherwise.
    symbols = QUICK_SYMBOLS if args.quick else CtleBenchmarkV2Config().adaptation_symbols
    config = CtleBenchmarkV2Config(trainer=args.trainer, adaptation_symbols=symbols, measurement_symbols=symbols)
    count = QUICK_COUNT if args.quick else args.count
    scenarios = label_scenarios(config, args.families, count, args.seed)
    if args.quick:
        # Every continuous scenario of the small quick family, and one stress-drift scenario.
        scenarios = tuple(item for item in scenarios if item.family == "continuous" or item.scenario_id in QUICK_STRESS_IDS)
    # The output folder: as given, else the default of the mode.
    output = args.output or (DEFAULT_QUICK_OUTPUT if args.quick else DEFAULT_OUTPUT)
    print(
        f"{len(args.profiles)} profiles x {len(scenarios)} scenarios x {len(diag.stage1b_catalog(config.shelf_zero))} "
        f"candidates, trainer {config.trainer}, {args.workers} workers -> {output}",
        flush=True,
    )
    summary = run_labels(
        output,
        profiles=args.profiles,
        config=config,
        families=args.families,
        count=count,
        seed=args.seed,
        scenarios=scenarios,
        workers=args.workers,
        quick=args.quick,
        progress=lambda line: print(line, flush=True),
        resume=args.resume,
    )
    # Short console summary; the full table is in report.md.
    for profile, families in summary.items():
        for family, row in families.items():
            print(f"{profile} {family}: mean headroom {stage1a._fmt(row['headroom_db']['mean'])} dB over {row['scenarios']} scenarios")
    print(f"Report: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
