"""Evaluate a frozen CTLE policy on held-out scenarios."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import joblib
import numpy as np
import sklearn

from .ctle_benchmark import (
    CandidateEvaluation,
    CtleBenchmarkConfig,
    CtleCandidateEvaluator,
    coarse_to_fine_search,
)
from .ctle_cascade import ThreeStageCtle, three_stage_ctle_catalog
from .ctle_dataset import (
    MODEL_FEATURE_COLUMNS,
    Phase2Scenario,
    PHASE4_TEST_INTERPOLATION_LOSS_DB,
    PHASE4_TEST_OUT_OF_RANGE_LOSS_DB,
    PHASE5_TEST_INTERPOLATION_LOSS_DB,
    PHASE5_TEST_OUT_OF_RANGE_LOSS_DB,
    REFERENCE_PULSE_FEATURES,
    phase3_test_scenarios,
    phase4_test_scenarios,
    phase5_test_scenarios,
)

TEST_SET_SCENARIO_FACTORIES = {
    "phase3-v1": phase3_test_scenarios,
    "phase4-v1": phase4_test_scenarios,
    "phase5-v1": phase5_test_scenarios,
}
MODEL_TEST_SETS = {
    "phase3-v1": frozenset(("phase3-v1", "phase4-v1")),
    "phase5-v1": frozenset(("phase5-v1",)),
}
MODEL_DATASET_VERSIONS = {
    "phase3-v1": "phase2-v1",
    "phase5-v1": "phase5-v1",
}

TEST_METRIC_FIELDS = (
    "meta_scenario_id",
    "meta_loss_db",
    "meta_skin_fraction",
    "meta_noise_sigma",
    "meta_root_seed",
    "model_top1_candidate_id",
    "model_top5_candidate_ids",
    "policy_candidate_id",
    "policy_fallback_reason",
    "policy_minimum_eye_snr_db",
    "catalog_optimum_candidate_id",
    "catalog_optimum_minimum_eye_snr_db",
    "coarse_to_fine_candidate_id",
    "coarse_to_fine_minimum_eye_snr_db",
    "top1_ranking_regret_db",
    "top5_shortlist_regret_db",
    "policy_regret_db",
    "policy_candidate_evaluations",
    "coarse_to_fine_candidate_evaluations",
    "oracle_only_candidate_evaluations",
    "model_prediction_mae_db",
    "model_prediction_rmse_db",
    "policy_ltp_valid",
    "policy_ltp_minimum_eye_db",
    "coarse_to_fine_ltp_valid",
    "coarse_to_fine_ltp_minimum_eye_db",
    "policy_bert_best_ber",
    "coarse_to_fine_bert_best_ber",
)

CANDIDATE_OUTCOME_FIELDS = (
    "meta_scenario_id",
    "meta_candidate_id",
    *MODEL_FEATURE_COLUMNS,
    "predicted_minimum_eye_snr_db",
    "target_minimum_eye_snr_db",
    "diagnostic_candidate_valid",
    "diagnostic_invalid_reason",
    "diagnostic_ltp_valid",
    "diagnostic_ltp_minimum_eye_db",
)

BER_FIELDS = (
    "meta_scenario_id",
    "policy_name",
    "meta_candidate_id",
    "prbs_order",
    "train_seed",
    "test_seed",
    "checked_bits",
    "bit_errors",
    "ber",
    "ci_low",
    "ci_high",
    "symbol_error_run_lengths",
)


@dataclass(frozen=True)
class Phase3TestSummary:
    output_dir: Path
    scenario_count: int
    selected_model: str
    ber_runs: int
    test_set: str


def evaluate_frozen_phase3_policy(
    phase2_dir: str | Path,
    phase3_dir: str | Path,
    output_dir: str | Path,
    evaluator: CtleCandidateEvaluator | None = None,
    scenarios: Iterable[Phase2Scenario] | None = None,
    verify_ber: bool = False,
    progress: Callable[[int, int, Phase2Scenario], None] | None = None,
    test_set: str = "phase3-v1",
) -> Phase3TestSummary:
    """Run exhaustive ranking metrics with a frozen policy/model."""
    phase2_path = Path(phase2_dir)
    phase3_path = Path(phase3_dir)
    target_dir = Path(output_dir)
    if target_dir.exists():
        raise FileExistsError(f"output directory already exists: {target_dir}")

    selection_path = phase3_path / "model_selection.json"
    model_path = phase3_path / "selected_model.joblib"
    manifest_path = phase2_path / "manifest.json"
    with selection_path.open(encoding="utf-8") as stream:
        selection = json.load(stream)
    with manifest_path.open(encoding="utf-8") as stream:
        phase2_manifest = json.load(stream)
    policy = selection.get("policy")
    model_version = selection.get("phase")
    if (
        model_version not in MODEL_TEST_SETS
        or not isinstance(policy, dict)
        or policy.get("test_scenarios_used") is not False
    ):
        raise ValueError("a supported frozen CTLE selection policy is required")
    if (
        phase2_manifest.get("dataset_version")
        != MODEL_DATASET_VERSIONS[model_version]
    ):
        raise ValueError("dataset version does not match the frozen model version")
    if _sha256(model_path) != selection.get("selected_model_sha256"):
        raise ValueError("selected model hash does not match the frozen policy")
    feature_columns = selection.get("feature_columns")
    manifest_features = phase2_manifest.get("model_feature_columns")
    if (
        feature_columns != manifest_features
        or tuple(feature_columns or ()) != MODEL_FEATURE_COLUMNS
    ):
        raise ValueError("frozen feature whitelist does not match Phase 2")

    feature_min = selection.get("training_feature_min")
    feature_max = selection.get("training_feature_max")
    if not isinstance(feature_min, dict) or not isinstance(feature_max, dict):
        raise ValueError("frozen policy is missing its training feature envelope")
    lower = np.asarray([float(feature_min[name]) for name in feature_columns])
    upper = np.asarray([float(feature_max[name]) for name in feature_columns])
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower > upper):
        raise ValueError("frozen training feature envelope is invalid")

    scenario_factory = TEST_SET_SCENARIO_FACTORIES.get(test_set)
    if scenario_factory is None:
        supported = ", ".join(sorted(TEST_SET_SCENARIO_FACTORIES))
        raise ValueError(f"test_set must be one of: {supported}")
    if test_set not in MODEL_TEST_SETS[model_version]:
        raise ValueError(
            f"{model_version} models cannot be evaluated on the {test_set} holdout"
        )
    frozen_scenarios = scenario_factory()
    assignments = tuple(frozen_scenarios if scenarios is None else scenarios)
    frozen_test_scenarios = frozenset(frozen_scenarios)
    if (
        not assignments
        or any(item.split != "test" or item not in frozen_test_scenarios for item in assignments)
        or len({item.scenario_id for item in assignments}) != len(assignments)
    ):
        raise ValueError("final evaluation accepts unique frozen test scenarios only")

    config = phase2_manifest.get("evaluator_config")
    if not isinstance(config, dict):
        raise ValueError("Phase 2 manifest is missing evaluator_config")
    evaluator = evaluator or CtleCandidateEvaluator(CtleBenchmarkConfig(**config))
    catalog = three_stage_ctle_catalog()
    if len(catalog) != phase2_manifest.get("candidate_count"):
        raise ValueError("Phase 2 catalog size does not match the frozen benchmark")
    model = joblib.load(model_path)

    candidate_outcomes: list[dict[str, object]] = []
    scenario_metrics: list[dict[str, object]] = []
    ber_rows: list[dict[str, object]] = []
    all_absolute_errors: list[float] = []
    all_squared_errors: list[float] = []
    bert_cache: dict[tuple[str, str], dict[str, object]] = {}

    for index, assignment in enumerate(assignments, start=1):
        if progress is not None:
            progress(index, len(assignments), assignment)
        prepared = evaluator.prepare(assignment.scenario)
        feature_rows = _candidate_features(
            prepared.features.as_array(),
            catalog,
            tuple(feature_columns),
        )
        feature_matrix = np.asarray(
            [[row[name] for name in feature_columns] for row in feature_rows],
            dtype=float,
        )
        inference_started = time.perf_counter()
        predictions = np.asarray(model.predict(feature_matrix), dtype=float)
        inference_seconds = time.perf_counter() - inference_started
        if predictions.shape != (len(catalog),) or not np.isfinite(predictions).all():
            raise RuntimeError(f"{assignment.scenario_id}: model predictions are invalid")
        is_ood = bool(
            np.any(feature_matrix < lower - 1e-9)
            or np.any(feature_matrix > upper + 1e-9)
        )
        ranked = sorted(
            zip(catalog, predictions, strict=True),
            key=lambda item: (-float(item[1]), item[0].candidate_id),
        )
        top1 = ranked[0][0]
        top_k = [candidate for candidate, _ in ranked[: int(policy["top_k"])]]
        evaluation_cache: dict[str, CandidateEvaluation] = {}

        def evaluate_cached(candidate: ThreeStageCtle) -> CandidateEvaluation:
            result = evaluation_cache.get(candidate.candidate_id)
            if result is None:
                result = evaluator.evaluate(prepared, candidate)
                evaluation_cache[candidate.candidate_id] = result
            return result

        fallback_reason: str | None = None
        policy_candidate_ids: set[str] = set()
        if is_ood:
            fallback_reason = "outside_training_feature_envelope"
            policy_search = coarse_to_fine_search(evaluate_cached, catalog)
            policy_candidate_ids.update(
                result.candidate_id for result in policy_search.evaluations
            )
        else:
            top_k_results = [evaluate_cached(candidate) for candidate in top_k]
            policy_candidate_ids.update(candidate.candidate_id for candidate in top_k)
            valid_shortlist = [result for result in top_k_results if result.valid]
            if not valid_shortlist:
                fallback_reason = "all_top5_measurements_invalid"
                policy_search = coarse_to_fine_search(evaluate_cached, catalog)
                policy_candidate_ids.update(
                    result.candidate_id for result in policy_search.evaluations
                )

        policy_results = [
            evaluation_cache[candidate_id]
            for candidate_id in policy_candidate_ids
            if evaluation_cache[candidate_id].valid
        ]
        if not policy_results:
            raise ValueError(
                f"{assignment.scenario_id}: policy and fallback produced no valid candidate"
            )
        policy_best = _best_evaluation(policy_results)

        coarse = coarse_to_fine_search(evaluate_cached, catalog)
        if len(evaluation_cache) > len(catalog):
            raise RuntimeError("candidate evaluation cache exceeded the catalog size")
        policy_candidate_evaluations = len(policy_candidate_ids)
        coarse_evaluations = len(coarse.evaluations)
        policy_cached_count = len(evaluation_cache)

        exhaustive = {
            candidate.candidate_id: evaluate_cached(candidate) for candidate in catalog
        }
        if len(exhaustive) != len(catalog):
            raise RuntimeError("exhaustive catalog evaluation is incomplete")
        catalog_best = _best_evaluation(list(exhaustive.values()))
        oracle_only_evaluations = len(catalog) - policy_cached_count
        top1_result = exhaustive[top1.candidate_id]
        top_k_results = [exhaustive[candidate.candidate_id] for candidate in top_k]
        valid_top_k = [result for result in top_k_results if result.valid]
        top1_regret = (
            catalog_best.minimum_eye_snr_db - top1_result.minimum_eye_snr_db
            if top1_result.valid
            else None
        )
        top5_regret = (
            catalog_best.minimum_eye_snr_db
            - _best_evaluation(valid_top_k).minimum_eye_snr_db
            if valid_top_k
            else None
        )
        policy_regret = max(
            0.0,
            catalog_best.minimum_eye_snr_db - policy_best.minimum_eye_snr_db,
        )
        errors = [
            float(prediction) - exhaustive[candidate.candidate_id].minimum_eye_snr_db
            for candidate, prediction in ranked
            if exhaustive[candidate.candidate_id].valid
        ]
        all_absolute_errors.extend(abs(error) for error in errors)
        all_squared_errors.extend(error * error for error in errors)

        scenario_ber = None
        if verify_ber:
            scenario_ber = _verify_selected_candidates(
                evaluator,
                prepared,
                assignment,
                policy_best,
                coarse.best,
                bert_cache,
                ber_rows,
            )

        scenario_metrics.append(
            {
                "meta_scenario_id": assignment.scenario_id,
                "split": "test",
                "meta_loss_db": assignment.scenario.loss_db,
                "meta_skin_fraction": assignment.scenario.skin_fraction,
                "meta_noise_sigma": assignment.scenario.noise_sigma,
                "meta_root_seed": assignment.scenario.seed,
                "out_of_distribution": is_ood,
                "fallback_reason": fallback_reason,
                "policy_fallback_reason": fallback_reason or "",
                "model_top1_candidate_id": top1.candidate_id,
                "model_top5_candidate_ids": [candidate.candidate_id for candidate in top_k],
                "policy_candidate_id": policy_best.candidate_id,
                "policy_minimum_eye_snr_db": policy_best.minimum_eye_snr_db,
                "catalog_optimum_candidate_id": catalog_best.candidate_id,
                "catalog_optimum_minimum_eye_snr_db": catalog_best.minimum_eye_snr_db,
                "coarse_to_fine_candidate_id": coarse.best.candidate_id,
                "coarse_to_fine_minimum_eye_snr_db": coarse.best.minimum_eye_snr_db,
                "top1_ranking_regret_db": top1_regret,
                "top5_shortlist_regret_db": top5_regret,
                "policy_regret_db": policy_regret,
                "policy_candidate_evaluations": policy_candidate_evaluations,
                "coarse_to_fine_candidate_evaluations": coarse_evaluations,
                "oracle_only_candidate_evaluations": oracle_only_evaluations,
                "policy_ltp": _ltp_summary(policy_best),
                "coarse_to_fine_ltp": _ltp_summary(coarse.best),
                "policy_ltp_valid": (
                    "" if policy_best.ltp is None else policy_best.ltp.valid
                ),
                "policy_ltp_minimum_eye_db": _optional_number(
                    None if policy_best.ltp is None else policy_best.ltp.minimum_eye_db
                ),
                "coarse_to_fine_ltp_valid": (
                    "" if coarse.best.ltp is None else coarse.best.ltp.valid
                ),
                "coarse_to_fine_ltp_minimum_eye_db": _optional_number(
                    None if coarse.best.ltp is None else coarse.best.ltp.minimum_eye_db
                ),
                "model_prediction_mae_db": float(np.mean(np.abs(errors))),
                "model_prediction_rmse_db": float(np.sqrt(np.mean(np.square(errors)))),
                "model_inference_seconds": inference_seconds,
                "bert": scenario_ber,
                "policy_bert_best_ber": (
                    None
                    if scenario_ber is None
                    else scenario_ber["ml_policy"]["ber"]
                ),
                "coarse_to_fine_bert_best_ber": (
                    None
                    if scenario_ber is None
                    else scenario_ber["coarse_to_fine"]["ber"]
                ),
            }
        )

        scenario = assignment.scenario
        scenario_meta = {
            "meta_scenario_id": assignment.scenario_id,
            "meta_loss_db": scenario.loss_db,
            "meta_skin_fraction": scenario.skin_fraction,
            "meta_noise_sigma": scenario.noise_sigma,
            "meta_root_seed": scenario.seed,
        }
        for index, candidate in enumerate(catalog):
            result = exhaustive[candidate.candidate_id]
            candidate_outcomes.append(
                {
                    **scenario_meta,
                    "meta_candidate_id": candidate.candidate_id,
                    **feature_rows[index],
                    "predicted_minimum_eye_snr_db": float(predictions[index]),
                    "target_minimum_eye_snr_db": (
                        result.minimum_eye_snr_db if result.valid else ""
                    ),
                    "diagnostic_candidate_valid": result.valid,
                    "diagnostic_invalid_reason": result.invalid_reason or "",
                    "diagnostic_ltp_valid": (
                        "" if result.ltp is None else result.ltp.valid
                    ),
                    "diagnostic_ltp_minimum_eye_db": _optional_number(
                        None if result.ltp is None else result.ltp.minimum_eye_db
                    ),
                }
            )

    selected_model = str(selection["selected_model"])
    top1_regrets = [
        float(row["top1_ranking_regret_db"])
        for row in scenario_metrics
        if row["top1_ranking_regret_db"] is not None
    ]
    top5_regrets = [
        float(row["top5_shortlist_regret_db"])
        for row in scenario_metrics
        if row["top5_shortlist_regret_db"] is not None
    ]
    report = {
        "phase": {
            "phase3-v1": "phase3-final-test-v1",
            "phase4-v1": "phase4-generalization-test-v1",
            "phase5-v1": "phase5-generalization-test-v1",
        }[test_set],
        "test_set": test_set,
        "test_set_scenario_count": len(frozen_scenarios),
        "test_set_scenario_sha256": _scenario_set_sha256(frozen_scenarios),
        "test_set_families": [
            list(family)
            for family in sorted(
                {
                    (item.scenario.loss_db, item.scenario.skin_fraction)
                    for item in assignments
                }
            )
        ],
        "test_set_loss_levels_db": sorted(
            {item.scenario.loss_db for item in assignments}
        ),
        "test_set_skin_fractions": sorted(
            {item.scenario.skin_fraction for item in assignments}
        ),
        "test_set_loss_regimes": (
            {
                "interpolation_loss_levels_db": list(
                    PHASE4_TEST_INTERPOLATION_LOSS_DB
                ),
                "out_of_training_range_loss_levels_db": list(
                    PHASE4_TEST_OUT_OF_RANGE_LOSS_DB
                ),
            }
            if test_set == "phase4-v1"
            else (
                {
                    "interpolation_loss_levels_db": list(
                        PHASE5_TEST_INTERPOLATION_LOSS_DB
                    ),
                    "out_of_training_range_loss_levels_db": list(
                        PHASE5_TEST_OUT_OF_RANGE_LOSS_DB
                    ),
                }
                if test_set == "phase5-v1"
                else None
            )
        ),
        "model_version": model_version,
        "selected_model": selected_model,
        "selected_model_sha256": selection["selected_model_sha256"],
        "model_selection_sha256": _sha256(selection_path),
        "phase2_manifest_sha256": _sha256(manifest_path),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "scenario_count": len(assignments),
        "candidate_count": len(catalog),
        "candidate_outcome_rows": len(candidate_outcomes),
        "test_scenarios_used_for_training_or_selection": False,
        "threshold_dependent_top_k_success_or_recall": None,
        "ranking_metrics": {
            "top1_mean_regret_db": _mean(top1_regrets),
            "top1_scored_scenarios": len(top1_regrets),
            "top5_mean_regret_db": _mean(top5_regrets),
            "top5_scored_scenarios": len(top5_regrets),
            "policy_mean_regret_db": _mean(
                [float(row["policy_regret_db"]) for row in scenario_metrics]
            ),
            "prediction_mae_db": _mean(all_absolute_errors),
            "prediction_rmse_db": (
                float(np.sqrt(np.mean(all_squared_errors)))
                if all_squared_errors
                else None
            ),
        },
        "recommendation_diversity": {
            "model_top1": _recommendation_diversity(
                scenario_metrics,
                "model_top1_candidate_id",
            ),
            "policy": _recommendation_diversity(
                scenario_metrics,
                "policy_candidate_id",
            ),
            "coarse_to_fine": _recommendation_diversity(
                scenario_metrics,
                "coarse_to_fine_candidate_id",
            ),
        },
        "acquisition": {
            "mean_policy_candidate_evaluations": _mean(
                [float(row["policy_candidate_evaluations"]) for row in scenario_metrics]
            ),
            "mean_coarse_to_fine_candidate_evaluations": _mean(
                [
                    float(row["coarse_to_fine_candidate_evaluations"])
                    for row in scenario_metrics
                ]
            ),
            "mean_oracle_only_candidate_evaluations": _mean(
                [
                    float(row["oracle_only_candidate_evaluations"])
                    for row in scenario_metrics
                ]
            ),
            "fallback_scenarios": sum(
                row["fallback_reason"] is not None for row in scenario_metrics
            ),
            "fallback_rate": _mean(
                [
                    float(row["fallback_reason"] is not None)
                    for row in scenario_metrics
                ]
            ),
            "reference_symbols_per_scenario": evaluator.config.reference_symbols,
            "adaptation_symbols_per_candidate": evaluator.config.adaptation_symbols,
            "measurement_symbols_per_candidate": evaluator.config.measurement_symbols,
            "prbs_verification_included": verify_ber,
            "prbs_verification_is_acquisition_cost": False,
            "prbs_unique_simulations": len(bert_cache),
            "prbs_action_result_rows": len(ber_rows),
        },
        "ber_summary": {
            "included": verify_ber,
            "run_rows": len(ber_rows),
            "unique_simulations": len(bert_cache),
            "zero_error_runs": sum(int(row["bit_errors"]) == 0 for row in ber_rows),
            "maximum_observed_ber": (
                max(float(row["ber"]) for row in ber_rows)
                if ber_rows
                else None
            ),
            "maximum_reported_ci_high": (
                max(float(row["ci_high"]) for row in ber_rows)
                if ber_rows
                else None
            ),
        },
        "test_family_policy": (
            "Outcomes are final offline evaluation only; no test metric feeds "
            "training, model selection, fallback criteria, or recommendations."
        ),
        "scenarios": scenario_metrics,
        "prbs_runs": ber_rows,
    }
    target_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(
        target_dir / "test_candidate_outcomes.csv",
        (
            "meta_scenario_id",
            "meta_loss_db",
            "meta_skin_fraction",
            "meta_noise_sigma",
            "meta_root_seed",
            *CANDIDATE_OUTCOME_FIELDS[1:],
        ),
        candidate_outcomes,
    )
    _write_csv(target_dir / "test_scenario_metrics.csv", TEST_METRIC_FIELDS, [
        _scenario_csv_row(row) for row in scenario_metrics
    ])
    if verify_ber:
        _write_csv(target_dir / "test_prbs_ber.csv", BER_FIELDS, ber_rows)
    _write_json(target_dir / "test_report.json", report)
    return Phase3TestSummary(
        target_dir,
        len(assignments),
        selected_model,
        len(bert_cache),
        test_set,
    )


def _candidate_features(
    reference_features: np.ndarray,
    catalog: tuple[ThreeStageCtle, ...],
    feature_columns: tuple[str, ...],
) -> list[dict[str, float]]:
    if reference_features.shape != (17,) or not np.isfinite(reference_features).all():
        raise ValueError("test reference features are invalid")
    reference_names = (
        *REFERENCE_PULSE_FEATURES,
        "feature_reference_fit_residual_rms",
    )
    base_features = dict(zip(reference_names, reference_features, strict=True))
    features = []
    for candidate in catalog:
        row = {
            **base_features,
            "feature_ctle_u_low": candidate.normalized_controls[0],
            "feature_ctle_u_mid": candidate.normalized_controls[1],
            "feature_ctle_u_high": candidate.normalized_controls[2],
        }
        features.append({name: float(row[name]) for name in feature_columns})
    return features


def _best_evaluation(results: list[CandidateEvaluation]) -> CandidateEvaluation:
    valid_results = [result for result in results if result.valid]
    if not valid_results:
        raise ValueError("candidate set contains no valid evaluation")
    return min(
        valid_results,
        key=lambda result: (-result.minimum_eye_snr_db, result.candidate_id),
    )


def _ltp_summary(result: CandidateEvaluation) -> dict[str, object] | None:
    if result.ltp is None:
        return None
    return {
        "valid": result.ltp.valid,
        "invalid_reason": result.ltp.invalid_reason,
        "minimum_eye_db": _optional_number(result.ltp.minimum_eye_db),
    }


def _verify_selected_candidates(
    evaluator: CtleCandidateEvaluator,
    prepared: Any,
    assignment: Phase2Scenario,
    policy_best: CandidateEvaluation,
    coarse_best: CandidateEvaluation,
    cache: dict[tuple[str, str], dict[str, object]],
    rows: list[dict[str, object]],
) -> dict[str, object]:
    runs: dict[str, dict[str, object]] = {}
    for policy_name, result in (
        ("ml_policy", policy_best),
        ("coarse_to_fine", coarse_best),
    ):
        key = (assignment.scenario_id, result.candidate_id)
        if key not in cache:
            prbs = evaluator.verify_prbs(
                prepared,
                three_stage_ctle_catalog_by_id(result.candidate_id),
                train_seed=1,
                test_seed=assignment.scenario.seed + 1,
            )
            cache[key] = {
                "prbs_order": prbs.prbs_order,
                "train_seed": prbs.prbs_train_seed,
                "test_seed": prbs.prbs_test_seed,
                "checked_bits": prbs.n_bits,
                "bit_errors": prbs.bit_errors,
                "ber": prbs.ber,
                "ci_low": prbs.ci[0],
                "ci_high": prbs.ci[1],
                "symbol_error_run_lengths": json.dumps(prbs.symbol_error_runs),
            }
        record = {
            "meta_scenario_id": assignment.scenario_id,
            "policy_name": policy_name,
            "meta_candidate_id": result.candidate_id,
            **cache[key],
        }
        rows.append(record)
        runs[policy_name] = record
    return runs


def three_stage_ctle_catalog_by_id(candidate_id: str) -> ThreeStageCtle:
    for candidate in three_stage_ctle_catalog():
        if candidate.candidate_id == candidate_id:
            return candidate
    raise ValueError(f"unknown CTLE candidate ID: {candidate_id}")


def _optional_number(value: float | None) -> float | str:
    return float(value) if value is not None and np.isfinite(value) else ""


def _scenario_csv_row(row: dict[str, object]) -> dict[str, object]:
    return {
        field: json.dumps(row[field])
        if field in ("model_top5_candidate_ids", "policy_bert_best_ber", "coarse_to_fine_bert_best_ber")
        else row.get(field, "")
        for field in TEST_METRIC_FIELDS
    }


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _recommendation_diversity(
    rows: list[dict[str, object]],
    field: str,
) -> dict[str, object]:
    counts = Counter(str(row[field]) for row in rows)
    return {
        "unique_candidate_count": len(counts),
        "candidate_counts": dict(sorted(counts.items())),
    }


def _scenario_set_sha256(assignments: tuple[Phase2Scenario, ...]) -> str:
    scenarios = [
        {
            "scenario_id": item.scenario_id,
            "split": item.split,
            "loss_db": item.scenario.loss_db,
            "skin_fraction": item.scenario.skin_fraction,
            "noise_sigma": item.scenario.noise_sigma,
            "seed": item.scenario.seed,
        }
        for item in assignments
    ]
    payload = json.dumps(
        scenarios,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(
    path: Path,
    fields: tuple[str, ...],
    rows: list[dict[str, object]],
) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase2",
        type=Path,
        default=None,
        help="training dataset directory (manifest only is read)",
    )
    parser.add_argument(
        "--phase3",
        type=Path,
        default=None,
        help="frozen model and selection policy directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="new output directory for held-out test metrics",
    )
    parser.add_argument(
        "--test-set",
        choices=tuple(sorted(TEST_SET_SCENARIO_FACTORIES)),
        default="phase3-v1",
        help="frozen test-set version to evaluate",
    )
    parser.add_argument(
        "--verify-ber",
        action="store_true",
        help="also run selected-candidate PRBS31 BERT-style verification",
    )
    args = parser.parse_args(argv)
    model_dir = args.phase3 or Path(
        "data/ml_equalizer/phase5-v1"
        if args.test_set == "phase5-v1"
        else "data/ml_equalizer/phase3-v1"
    )
    dataset_dir = args.phase2 or Path(
        "data/ml_equalizer/phase5-data-v1"
        if args.test_set == "phase5-v1"
        else "data/ml_equalizer/phase2-v1"
    )
    output_dir = args.output or Path(
        {
            "phase3-v1": "data/ml_equalizer/phase3-test-v1",
            "phase4-v1": "data/ml_equalizer/phase4-test-v1",
            "phase5-v1": "data/ml_equalizer/phase5-test-v1",
        }[args.test_set]
    )

    def report_progress(index: int, total: int, assignment: Phase2Scenario) -> None:
        print(f"[{index}/{total}] test: {assignment.scenario_id}", flush=True)

    summary = evaluate_frozen_phase3_policy(
        dataset_dir,
        model_dir,
        output_dir,
        verify_ber=args.verify_ber,
        progress=report_progress,
        test_set=args.test_set,
    )
    print(
        f"Evaluated frozen {summary.selected_model} on "
        f"{summary.scenario_count} {summary.test_set} scenarios. "
        f"Results: {summary.output_dir}"
    )
    if summary.ber_runs:
        print(f"Completed {summary.ber_runs} selected-candidate PRBS verification runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
