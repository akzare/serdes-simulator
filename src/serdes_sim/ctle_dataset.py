"""Leakage-safe versioned CTLE labels and conventional-search measurements."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import __version__
from .ctle_benchmark import (
    CandidateEvaluation,
    CtleCandidateEvaluator,
    CtleScenario,
    coarse_to_fine_search,
)
from .ctle_cascade import ThreeStageCtle, three_stage_ctle_catalog

# Identifiers written into every manifest, so saved data can be matched to its code.
BENCHMARK_ID = "ml-equalizer-3stage-sim-v1"
DATASET_VERSION = "phase2-v1"
PHASE5_DATASET_VERSION = "phase5-v1"
# Channel families as (loss in dB at Nyquist, skin fraction), split by family so that
# validation and test channels are never seen in training.
TRAIN_FAMILIES = ((12.0, 0.35), (12.0, 0.65), (16.0, 0.50), (20.0, 0.35), (20.0, 0.65))
VALIDATION_FAMILIES = ((12.0, 0.50), (20.0, 0.50))
TEST_FAMILIES = ((16.0, 0.35), (16.0, 0.65))
# Phase 5 adds more losses (all with skin fraction 0.50) to train and validation.
PHASE5_TRAIN_FAMILIES = (
    (10.0, 0.50),
    (14.0, 0.50),
    (18.0, 0.50),
    (22.0, 0.50),
)
PHASE5_VALIDATION_FAMILIES = (
    (11.0, 0.50),
    (15.0, 0.50),
    (19.0, 0.50),
    (21.0, 0.50),
)
# Phase 4 generalization test: losses inside (interpolation) and outside (out of range)
# the Phase 2 training range, each with both skin fractions.
PHASE4_TEST_LOSS_DB = (10.0, 14.0, 18.0, 22.0)
PHASE4_TEST_INTERPOLATION_LOSS_DB = (14.0, 18.0)
PHASE4_TEST_OUT_OF_RANGE_LOSS_DB = (10.0, 22.0)
PHASE4_TEST_SKIN_FRACTIONS = (0.35, 0.65)
PHASE4_TEST_FAMILIES = tuple(
    (loss_db, skin_fraction)
    for loss_db in PHASE4_TEST_LOSS_DB
    for skin_fraction in PHASE4_TEST_SKIN_FRACTIONS
)
# Phase 5 test: fresh losses (8, 11, 21, 24 dB), each with both skin fractions.
PHASE5_TEST_INTERPOLATION_LOSS_DB = (11.0, 21.0)
PHASE5_TEST_OUT_OF_RANGE_LOSS_DB = (8.0, 24.0)
PHASE5_TEST_LOSS_DB = (
    *PHASE5_TEST_OUT_OF_RANGE_LOSS_DB[:1],
    *PHASE5_TEST_INTERPOLATION_LOSS_DB,
    *PHASE5_TEST_OUT_OF_RANGE_LOSS_DB[1:],
)
PHASE5_TEST_FAMILIES = tuple(
    (loss_db, skin_fraction)
    for loss_db in PHASE5_TEST_LOSS_DB
    for skin_fraction in (0.35, 0.65)
)
# Every family is run at each noise level with each root seed.
NOISE_SIGMAS = (0.05, 0.10, 0.15)
ROOT_SEEDS = (1, 2, 3)

# Model inputs: the 16 reference pulse taps (3 pre, cursor, 12 post) ...
REFERENCE_PULSE_FEATURES = (
    "feature_reference_pulse_pre_3",
    "feature_reference_pulse_pre_2",
    "feature_reference_pulse_pre_1",
    "feature_reference_pulse_cursor",
    *(f"feature_reference_pulse_post_{index}" for index in range(1, 13)),
)
# ... plus the fit residual and the candidate's three normalized CTLE controls.
MODEL_FEATURE_COLUMNS = (
    *REFERENCE_PULSE_FEATURES,
    "feature_reference_fit_residual_rms",
    "feature_ctle_u_low",
    "feature_ctle_u_mid",
    "feature_ctle_u_high",
)

# Columns of candidate_labels.csv (one row per scenario and candidate). Prefixes:
# meta_ = bookkeeping (never a model input), feature_ = model input, target_ = label,
# diagnostic_ = extra measurements for analysis.
CANDIDATE_FIELDS = (
    "meta_scenario_id",
    "meta_split",
    "meta_loss_db",
    "meta_skin_fraction",
    "meta_noise_sigma",
    "meta_root_seed",
    "meta_candidate_id",
    *MODEL_FEATURE_COLUMNS,
    "target_minimum_eye_snr_db",
    "diagnostic_candidate_valid",
    "diagnostic_invalid_reason",
    "diagnostic_eye_snr_0_db",
    "diagnostic_eye_snr_1_db",
    "diagnostic_eye_snr_2_db",
    "diagnostic_training_mse",
    "diagnostic_ltp_valid",
    "diagnostic_ltp_invalid_reason",
    "diagnostic_ltp_minimum_eye_db",
    "diagnostic_ltp_eye_0_db",
    "diagnostic_ltp_eye_1_db",
    "diagnostic_ltp_eye_2_db",
    "diagnostic_ltp_peak_counts",
    "diagnostic_ltp_valley_counts",
    "diagnostic_ltp_censored_eyes",
)

# Columns of scenario_baselines.csv (one row per scenario): the catalog optimum, the
# conventional coarse-to-fine result, and what each search costs.
BASELINE_FIELDS = (
    "meta_scenario_id",
    "meta_split",
    "meta_loss_db",
    "meta_skin_fraction",
    "meta_noise_sigma",
    "meta_root_seed",
    "catalog_optimum_candidate_id",
    "catalog_optimum_minimum_eye_snr_db",
    "coarse_to_fine_candidate_id",
    "coarse_to_fine_minimum_eye_snr_db",
    "coarse_to_fine_optimality_gap_db",
    "valid_catalog_candidates",
    "invalid_catalog_candidates",
    "coarse_to_fine_candidate_evaluations",
    "exhaustive_candidate_evaluations",
    "reference_symbols",
    "coarse_adaptation_symbols",
    "coarse_measurement_symbols",
    "exhaustive_adaptation_symbols",
    "exhaustive_measurement_symbols",
)


@dataclass(frozen=True)
class Phase2Scenario:
    scenario_id: str  # readable unique name, e.g. loss-12-skin-035-noise-05-seed-1
    split: str  # "train", "validation" or "test"
    scenario: CtleScenario


@dataclass(frozen=True)
class Phase2DatasetSummary:
    output_dir: Path
    scenario_count: int
    candidate_label_count: int  # rows written to candidate_labels.csv
    train_scenarios: int
    validation_scenarios: int


def phase2_scenarios() -> tuple[Phase2Scenario, ...]:
    """Return the frozen train/validation scenarios, excluding test families."""
    scenarios: list[Phase2Scenario] = []
    for split, families in (
        ("train", TRAIN_FAMILIES),
        ("validation", VALIDATION_FAMILIES),
    ):
        scenarios.extend(_scenarios_for(split, families))
    return tuple(scenarios)


def phase3_test_scenarios() -> tuple[Phase2Scenario, ...]:
    """Return the frozen held-out scenarios for post-policy final evaluation."""
    return tuple(_scenarios_for("test", TEST_FAMILIES))


def phase4_test_scenarios() -> tuple[Phase2Scenario, ...]:
    """Return the frozen Phase 4 generalization scenarios."""
    return tuple(_scenarios_for("test", PHASE4_TEST_FAMILIES))


def phase5_scenarios() -> tuple[Phase2Scenario, ...]:
    """Return Phase 2 development scenarios plus new Phase 5 train/validation families."""
    return (
        *phase2_scenarios(),
        *_scenarios_for("train", PHASE5_TRAIN_FAMILIES),
        *_scenarios_for("validation", PHASE5_VALIDATION_FAMILIES),
    )


def phase5_test_scenarios() -> tuple[Phase2Scenario, ...]:
    """Return the fresh, frozen held-out scenarios for the Phase 5 model."""
    return tuple(_scenarios_for("test", PHASE5_TEST_FAMILIES))


def _scenarios_for(
    split: str,
    families: tuple[tuple[float, float], ...],
) -> list[Phase2Scenario]:
    scenarios = []
    # Every family x noise level x root seed.
    for loss_db, skin_fraction in families:
        for noise_sigma in NOISE_SIGMAS:
            for seed in ROOT_SEEDS:
                scenario = CtleScenario(loss_db, skin_fraction, noise_sigma, seed)
                # Readable ID, e.g. loss-12-skin-035-noise-05-seed-1.
                scenario_id = (
                    f"loss-{int(loss_db):02d}-skin-{int(round(skin_fraction * 100)):03d}"
                    f"-noise-{int(round(noise_sigma * 100)):02d}-seed-{seed}"
                )
                scenarios.append(Phase2Scenario(scenario_id, split, scenario))
    return scenarios


def generate_phase2_dataset(
    output_dir: str | Path,
    evaluator: CtleCandidateEvaluator | None = None,
    scenarios: Iterable[Phase2Scenario] | None = None,
    progress: Callable[[int, int, Phase2Scenario], None] | None = None,
    dataset_version: str = DATASET_VERSION,
) -> Phase2DatasetSummary:
    """Generate exhaustive versioned train/validation labels and baselines."""
    # Never overwrite saved data.
    target_dir = Path(output_dir)
    if target_dir.exists():
        raise FileExistsError(f"output directory already exists: {target_dir}")

    evaluator = evaluator or CtleCandidateEvaluator()
    if dataset_version not in (DATASET_VERSION, PHASE5_DATASET_VERSION):
        raise ValueError(f"unsupported dataset version: {dataset_version}")
    # The frozen scenario list of this dataset version.
    frozen_assignments = frozenset(
        phase2_scenarios()
        if dataset_version == DATASET_VERSION
        else phase5_scenarios()
    )
    # Scenarios to generate: all frozen ones, or a given subset of them.
    assignments = tuple(
        (
            phase2_scenarios()
            if dataset_version == DATASET_VERSION
            else phase5_scenarios()
        )
        if scenarios is None
        else scenarios
    )
    # Leakage guards: only train/validation rows, only frozen scenarios, unique IDs,
    # and no Phase 4 test scenario inside Phase 5 development data.
    if not assignments:
        raise ValueError("at least one train or validation scenario is required")
    if any(item.split not in ("train", "validation") for item in assignments):
        raise ValueError("only train/validation rows may be generated; test is held out")
    if any(item not in frozen_assignments for item in assignments):
        raise ValueError(
            f"{dataset_version} scenarios must belong to its frozen train/validation split"
        )
    if len({item.scenario_id for item in assignments}) != len(assignments):
        raise ValueError("scenario IDs must be unique")
    if dataset_version == PHASE5_DATASET_VERSION and {
        item.scenario_id for item in assignments
    } & {item.scenario_id for item in phase4_test_scenarios()}:
        raise ValueError("Phase 5 development scenarios must exclude the Phase 4 holdout")

    catalog = three_stage_ctle_catalog()
    if len(catalog) != 125:
        raise ValueError("the Phase 2 benchmark requires the complete 125-candidate catalog")

    candidate_rows = []
    baseline_rows = []
    scenario_manifest = []
    config = evaluator.config

    for index, assignment in enumerate(assignments, start=1):
        if progress is not None:
            progress(index, len(assignments), assignment)
        # Draw the scenario's streams and measure its reference features (17 numbers).
        prepared = evaluator.prepare(assignment.scenario)
        reference_features = prepared.features.as_array()
        if reference_features.shape != (17,) or not np.isfinite(reference_features).all():
            raise ValueError(f"{assignment.scenario_id}: reference features are invalid")

        scenario_metadata = _scenario_parameters(assignment)
        # Feature column name -> value.
        feature_values = {
            name: float(value)
            for name, value in zip(
                (*REFERENCE_PULSE_FEATURES, "feature_reference_fit_residual_rms"),
                reference_features,
            )
        }
        # Conventional baseline first, then the rest of the catalog (no candidate twice).
        coarse = coarse_to_fine_search(
            lambda candidate: evaluator.evaluate(prepared, candidate),
            catalog,
        )
        evaluations = {result.candidate_id: result for result in coarse.evaluations}
        for candidate in catalog:
            if candidate.candidate_id not in evaluations:
                evaluations[candidate.candidate_id] = evaluator.evaluate(prepared, candidate)

        # Catalog optimum: best valid candidate (ties broken by the smaller ID).
        valid_evaluations = [result for result in evaluations.values() if result.valid]
        if not valid_evaluations:
            raise ValueError(f"{assignment.scenario_id}: no valid catalog candidates")
        catalog_best = min(
            valid_evaluations,
            key=lambda result: (-result.minimum_eye_snr_db, result.candidate_id),
        )

        # One label row per candidate, in catalog order.
        for candidate in catalog:
            result = evaluations[candidate.candidate_id]
            candidate_rows.append(
                _candidate_row(
                    assignment,
                    candidate,
                    result,
                    feature_values,
                )
            )

        # How much the coarse-to-fine search misses the optimum by (it can never beat it).
        gap = catalog_best.minimum_eye_snr_db - coarse.best.minimum_eye_snr_db
        if gap < -1e-10:
            raise RuntimeError(f"{assignment.scenario_id}: coarse result exceeds catalog optimum")

        # One baseline row per scenario, with the symbol cost of each search.
        baseline_rows.append(
            {
                **scenario_metadata,
                "catalog_optimum_candidate_id": catalog_best.candidate_id,
                "catalog_optimum_minimum_eye_snr_db": catalog_best.minimum_eye_snr_db,
                "coarse_to_fine_candidate_id": coarse.best.candidate_id,
                "coarse_to_fine_minimum_eye_snr_db": coarse.best.minimum_eye_snr_db,
                "coarse_to_fine_optimality_gap_db": max(0.0, gap),
                "valid_catalog_candidates": len(valid_evaluations),
                "invalid_catalog_candidates": len(catalog) - len(valid_evaluations),
                "coarse_to_fine_candidate_evaluations": len(coarse.evaluations),
                "exhaustive_candidate_evaluations": len(catalog),
                "reference_symbols": config.reference_symbols,
                "coarse_adaptation_symbols": len(coarse.evaluations)
                * config.adaptation_symbols,
                "coarse_measurement_symbols": len(coarse.evaluations)
                * config.measurement_symbols,
                "exhaustive_adaptation_symbols": len(catalog)
                * config.adaptation_symbols,
                "exhaustive_measurement_symbols": len(catalog)
                * config.measurement_symbols,
            }
        )
        # Seed metadata of every stream, for the manifest.
        scenario_manifest.append(
            {
                **scenario_metadata,
                "seed_streams": [
                    {
                        "name": stream.name,
                        "seed_words": list(stream.seed_words),
                        "entropy_words": list(stream.entropy_words),
                        "spawn_key": list(stream.spawn_key),
                        "pool_size": stream.pool_size,
                    }
                    for stream in prepared.seed_streams
                ],
            }
        )

    # Write everything only after all scenarios succeeded.
    manifest = _manifest(
        assignments,
        scenario_manifest,
        evaluator,
        catalog,
        dataset_version,
    )
    _write_dataset(target_dir, candidate_rows, baseline_rows, manifest)
    return Phase2DatasetSummary(
        target_dir,
        len(assignments),
        len(candidate_rows),
        sum(item.split == "train" for item in assignments),
        sum(item.split == "validation" for item in assignments),
    )


def _scenario_parameters(assignment: Phase2Scenario) -> dict[str, object]:
    # The meta_ columns shared by both CSV files.
    scenario = assignment.scenario
    return {
        "meta_scenario_id": assignment.scenario_id,
        "meta_split": assignment.split,
        "meta_loss_db": scenario.loss_db,
        "meta_skin_fraction": scenario.skin_fraction,
        "meta_noise_sigma": scenario.noise_sigma,
        "meta_root_seed": scenario.seed,
    }


def _candidate_row(
    assignment: Phase2Scenario,
    candidate: ThreeStageCtle,
    result: CandidateEvaluation,
    reference_features: dict[str, float],
) -> dict[str, object]:
    # Metadata, features, the label (empty for an invalid candidate) and diagnostics.
    row: dict[str, object] = {
        **_scenario_parameters(assignment),
        "meta_candidate_id": candidate.candidate_id,
        **reference_features,
        "feature_ctle_u_low": candidate.normalized_controls[0],
        "feature_ctle_u_mid": candidate.normalized_controls[1],
        "feature_ctle_u_high": candidate.normalized_controls[2],
        "target_minimum_eye_snr_db": (
            result.minimum_eye_snr_db if result.valid else ""
        ),
        "diagnostic_candidate_valid": result.valid,
        "diagnostic_invalid_reason": result.invalid_reason or "",
        "diagnostic_eye_snr_0_db": _optional_number(result.per_eye_snr_db[0]),
        "diagnostic_eye_snr_1_db": _optional_number(result.per_eye_snr_db[1]),
        "diagnostic_eye_snr_2_db": _optional_number(result.per_eye_snr_db[2]),
        "diagnostic_training_mse": _optional_number(result.training_mse),
    }
    # LTP diagnostics (empty strings when no LTP was measured); lists are stored as JSON text.
    ltp = result.ltp
    row.update(
        {
            "diagnostic_ltp_valid": "" if ltp is None else ltp.valid,
            "diagnostic_ltp_invalid_reason": (
                "" if ltp is None else (ltp.invalid_reason or "")
            ),
            "diagnostic_ltp_minimum_eye_db": (
                "" if ltp is None else _optional_number(ltp.minimum_eye_db)
            ),
            "diagnostic_ltp_eye_0_db": (
                "" if ltp is None else _tuple_number(ltp.per_eye_db, 0)
            ),
            "diagnostic_ltp_eye_1_db": (
                "" if ltp is None else _tuple_number(ltp.per_eye_db, 1)
            ),
            "diagnostic_ltp_eye_2_db": (
                "" if ltp is None else _tuple_number(ltp.per_eye_db, 2)
            ),
            "diagnostic_ltp_peak_counts": (
                "" if ltp is None else json.dumps(ltp.peak_counts)
            ),
            "diagnostic_ltp_valley_counts": (
                "" if ltp is None else json.dumps(ltp.valley_counts)
            ),
            "diagnostic_ltp_censored_eyes": (
                "" if ltp is None else json.dumps(ltp.censored_eyes)
            ),
        }
    )
    return row


def _optional_number(value: float | None) -> float | str:
    # Finite numbers as float; None, NaN and infinity become an empty CSV cell.
    return float(value) if value is not None and np.isfinite(value) else ""


def _tuple_number(values: tuple[float, ...] | None, index: int) -> float | str:
    # One element of an optional tuple, or an empty cell if it does not exist.
    if values is None or index >= len(values):
        return ""
    return _optional_number(values[index])


def _manifest(
    assignments: tuple[Phase2Scenario, ...],
    scenario_manifest: list[dict[str, object]],
    evaluator: CtleCandidateEvaluator,
    catalog: tuple[ThreeStageCtle, ...],
    dataset_version: str,
) -> dict[str, object]:
    # Record which families went to which split, and that no test rows were generated.
    if dataset_version == DATASET_VERSION:
        split_policy = {
            "train_families": [list(family) for family in TRAIN_FAMILIES],
            "validation_families": [list(family) for family in VALIDATION_FAMILIES],
            "test_families": [list(family) for family in TEST_FAMILIES],
            "test_rows_generated": False,
        }
    else:
        # Phase 5: list the families actually present in each split.
        split_policy = {
            "train_families": [
                list(family)
                for family in sorted(
                    {
                        (item.scenario.loss_db, item.scenario.skin_fraction)
                        for item in assignments
                        if item.split == "train"
                    }
                )
            ],
            "validation_families": [
                list(family)
                for family in sorted(
                    {
                        (item.scenario.loss_db, item.scenario.skin_fraction)
                        for item in assignments
                        if item.split == "validation"
                    }
                )
            ],
            "test_set_version": "phase5-v1",
            "test_families": [list(family) for family in PHASE5_TEST_FAMILIES],
            "test_rows_generated": False,
            "phase4_holdout_reused": False,
        }
    # Versions, sizes, column roles, seeds and evaluator settings: enough to reproduce the data.
    return {
        "dataset_version": dataset_version,
        "benchmark_id": BENCHMARK_ID,
        "simulator_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "split_policy": split_policy,
        "scenario_count": len(assignments),
        "candidate_rows": len(assignments) * len(catalog),
        "candidate_count": len(catalog),
        "candidate_catalog_version": BENCHMARK_ID,
        "candidate_ids": [candidate.candidate_id for candidate in catalog],
        "model_feature_columns": list(MODEL_FEATURE_COLUMNS),
        "target_column": "target_minimum_eye_snr_db",
        "scenario_metadata": scenario_manifest,
        "evaluator_config": asdict(evaluator.config),
        "labeling_policy": (
            "Exhaustive train/validation labels; test-family labels are not generated. "
            "Latent scenario metadata is stored only in meta_* columns and is not an "
            "inference feature. CTLE candidate IDs are metadata, not model inputs."
        ),
    }


def _write_dataset(
    output_dir: Path,
    candidate_rows: list[dict[str, object]],
    baseline_rows: list[dict[str, object]],
    manifest: dict[str, object],
) -> None:
    # exist_ok=False and open mode "x" refuse to overwrite anything.
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "candidate_labels.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        writer.writerows(candidate_rows)
    with (output_dir / "scenario_baselines.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=BASELINE_FIELDS)
        writer.writeheader()
        writer.writerows(baseline_rows)
    with (output_dir / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    # Command line: python -m serdes_sim.ctle_dataset [--dataset-version ...] [--output ...]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-version",
        choices=(DATASET_VERSION, PHASE5_DATASET_VERSION),
        default=DATASET_VERSION,
        help="frozen train/validation scenario set to generate",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="new output directory (must not already exist)",
    )
    args = parser.parse_args(argv)
    # Default output folder of each dataset version.
    output_dir = args.output or Path(
        "data/ml_equalizer/phase2-v1"
        if args.dataset_version == DATASET_VERSION
        else "data/ml_equalizer/phase5-data-v1"
    )

    def report_progress(index: int, total: int, assignment: Phase2Scenario) -> None:
        # One line per scenario, printed immediately.
        print(f"[{index}/{total}] {assignment.split}: {assignment.scenario_id}", flush=True)

    summary = generate_phase2_dataset(
        output_dir,
        progress=report_progress,
        dataset_version=args.dataset_version,
    )
    print(
        f"Wrote {summary.candidate_label_count} candidate rows for "
        f"{summary.train_scenarios} train and {summary.validation_scenarios} validation "
        f"scenarios to {summary.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
