"""Train and validate candidate-conditioned CTLE rankers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Fixed seed of every model, so training is reproducible.
MODEL_SEED = 20261221
# The policy measures the model's K best-predicted candidates.
TOP_K = 5
# Numeric slack when checking whether a feature lies inside the training range.
SUPPORT_TOLERANCE = 1e-9
# Model version -> the dataset version it must be trained on.
MODEL_DATASET_VERSIONS = {
    "phase3-v1": "phase2-v1",
    "phase5-v1": "phase5-v1",
}
# The three competing regressors.
MODEL_IDS = ("linear_ridge", "extra_trees", "mlp_16x16")
# Their settings, written to the report (must match _make_model).
MODEL_SPECS = {
    "linear_ridge": {
        "estimator": "Ridge",
        "alpha": 1.0,
        "standardized_features": True,
    },
    "extra_trees": {
        "estimator": "ExtraTreesRegressor",
        "n_estimators": 100,
        "min_samples_leaf": 2,
        "max_leaf_nodes": 32,
        "max_features": 1.0,
        "random_state": MODEL_SEED,
        "n_jobs": 1,
    },
    "mlp_16x16": {
        "estimator": "MLPRegressor",
        "hidden_layer_sizes": [16, 16],
        "activation": "relu",
        "solver": "adam",
        "alpha": 1e-3,
        "learning_rate_init": 1e-3,
        "max_iter": 1500,
        "tol": 1e-5,
        "early_stopping": False,
        "random_state": MODEL_SEED,
        "standardized_features": True,
    },
}
# Columns of validation_predictions.csv.
PREDICTION_FIELDS = (
    "model_id",
    "meta_scenario_id",
    "meta_split",
    "meta_candidate_id",
    "target_minimum_eye_snr_db",
    "predicted_minimum_eye_snr_db",
    "diagnostic_candidate_valid",
)


@dataclass(frozen=True)
class Phase3Summary:
    output_dir: Path
    training_scenarios: int
    validation_scenarios: int
    selected_model: str


@dataclass(frozen=True)
class _Dataset:
    manifest: dict[str, Any]  # the dataset's manifest.json
    labels: list[dict[str, str]]  # rows of candidate_labels.csv (as text)
    baselines: dict[str, dict[str, str]]  # scenario ID -> its scenario_baselines.csv row
    feature_columns: tuple[str, ...]  # the model's input columns, from the manifest


def train_phase3_rankers(
    dataset_dir: str | Path,
    output_dir: str | Path,
    model_version: str = "phase3-v1",
) -> Phase3Summary:
    """Fit three rankers on train scenarios and freeze a validation-selected policy."""
    # Never overwrite saved results.
    dataset_path = Path(dataset_dir)
    target_dir = Path(output_dir)
    if target_dir.exists():
        raise FileExistsError(f"output directory already exists: {target_dir}")

    # Load and check the dataset, and make sure it is the version this model expects.
    dataset = _load_dataset(dataset_path)
    expected_dataset_version = MODEL_DATASET_VERSIONS.get(model_version)
    if expected_dataset_version is None:
        raise ValueError(f"unsupported model version: {model_version}")
    if dataset.manifest.get("dataset_version") != expected_dataset_version:
        raise ValueError(
            f"{model_version} requires dataset version {expected_dataset_version}"
        )
    # Split the rows by their scenario's split.
    train_rows = [row for row in dataset.labels if row["meta_split"] == "train"]
    validation_rows = [
        row for row in dataset.labels if row["meta_split"] == "validation"
    ]
    train_scenarios = _scenario_ids(train_rows)
    validation_scenarios = _scenario_ids(validation_rows)
    if not train_scenarios or not validation_scenarios:
        raise ValueError("Phase 3 requires both train and validation scenarios")

    # Training uses valid labels only; validation predicts every row (invalid ones too).
    x_train, y_train = _training_arrays(train_rows, dataset.feature_columns)
    _, y_validation = _training_arrays(
        validation_rows, dataset.feature_columns
    )
    if y_validation.size == 0:
        raise ValueError("validation split has no valid candidate labels")
    x_validation = _feature_matrix(validation_rows, dataset.feature_columns)
    # Per-feature training range: inputs outside it make the policy fall back.
    support_min = np.min(
        _feature_matrix(train_rows, dataset.feature_columns), axis=0
    )
    support_max = np.max(
        _feature_matrix(train_rows, dataset.feature_columns), axis=0
    )
    evaluator_config = dataset.manifest.get("evaluator_config")
    if not isinstance(evaluator_config, dict):
        raise ValueError("manifest is missing evaluator_config")

    # Fit each model on train, predict validation, time both steps and score the policy.
    model_results: dict[str, dict[str, Any]] = {}
    prediction_rows: list[dict[str, object]] = []
    for model_id in MODEL_IDS:
        model = _make_model(model_id)
        start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predictions = np.asarray(model.predict(x_validation), dtype=float)
        prediction_seconds = time.perf_counter() - start
        if predictions.shape != (len(validation_rows),) or not np.isfinite(predictions).all():
            raise RuntimeError(f"{model_id} produced invalid validation predictions")
        model_results[model_id], rows = _score_model(
            model_id,
            predictions,
            validation_rows,
            dataset,
            support_min,
            support_max,
            evaluator_config,
            fit_seconds,
            prediction_seconds,
        )
        prediction_rows.extend(rows)

    # Select the model with the lowest mean policy regret on validation
    # (ties: lower prediction RMSE, then model ID).
    selected_model_id = min(
        MODEL_IDS,
        key=lambda model_id: (
            model_results[model_id]["validation_policy_mean_top5_regret_db"],
            model_results[model_id]["validation_prediction_rmse_db"],
            model_id,
        ),
    )

    # Refit the selected model on train + validation; this frozen model is saved.
    development_rows = train_rows + validation_rows
    x_development, y_development = _training_arrays(
        development_rows, dataset.feature_columns
    )
    frozen_model = _make_model(selected_model_id)
    final_fit_started = time.perf_counter()
    frozen_model.fit(x_development, y_development)
    final_fit_seconds = time.perf_counter() - final_fit_started
    # The frozen selection policy: how to rank, measure and fall back.
    # Note: the support envelope stays the train-split range computed above.
    selection = {
        "phase": model_version,
        "dataset_version": expected_dataset_version,
        "selected_model": selected_model_id,
        "model_selection_rule": (
            "Lowest mean validation top-5 policy regret; ties broken by validation "
            "prediction RMSE, then stable model ID."
        ),
        "policy": {
            "top_k": TOP_K,
            "ranking": "Predicted minimum-eye SNR descending, candidate ID ascending.",
            "measured_selection": (
                "Evaluate the top-K candidates and select the valid result with "
                "highest measured minimum-eye SNR, breaking ties by candidate ID."
            ),
            "fallback": (
                "Use coarse-to-fine if any model input lies outside the inclusive "
                "training feature min/max envelope (with 1e-9 numeric tolerance), "
                "or if all top-K measured candidates are invalid."
            ),
            "fallback_threshold_source": "training-feature support envelope",
            "snr_acceptance_threshold_db": None,
            "ltp_guardrail_threshold": None,
            "test_scenarios_used": False,
        },
        "feature_columns": list(dataset.feature_columns),
        "training_feature_min": dict(zip(dataset.feature_columns, support_min.tolist())),
        "training_feature_max": dict(zip(dataset.feature_columns, support_max.tolist())),
        "development_scenario_ids": sorted(train_scenarios | validation_scenarios),
        "test_family_policy": (
            "No test-family labels or outcomes were loaded, evaluated, or used."
        ),
    }
    # Full comparison report: library versions, input file hashes, sizes and per-model results.
    report = {
        "phase": model_version,
        "dataset_version": dataset.manifest.get("dataset_version"),
        "benchmark_id": dataset.manifest.get("benchmark_id"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "source_artifact_sha256": {
            filename: _sha256(dataset_path / filename)
            for filename in (
                "manifest.json",
                "candidate_labels.csv",
                "scenario_baselines.csv",
            )
        },
        "training_scenarios": len(train_scenarios),
        "validation_scenarios": len(validation_scenarios),
        "training_candidate_rows": len(train_rows),
        "validation_candidate_rows": len(validation_rows),
        "training_valid_labels": int(y_train.size),
        "training_excluded_invalid_labels": len(train_rows) - int(y_train.size),
        "validation_valid_labels": int(y_validation.size),
        "validation_excluded_invalid_labels": len(validation_rows) - int(y_validation.size),
        "feature_columns": list(dataset.feature_columns),
        "model_specs": MODEL_SPECS,
        "model_random_seed": MODEL_SEED,
        "model_results": model_results,
        "selected_model": selected_model_id,
        "selected_model_final_fit_seconds": final_fit_seconds,
        "selection_policy": selection,
        "test_scenarios_used": False,
    }

    # Save the frozen model, record its hash and size, then write the reports.
    target_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(frozen_model, target_dir / "selected_model.joblib")
    selection["selected_model_sha256"] = _sha256(
        target_dir / "selected_model.joblib"
    )
    selection["selected_model_artifact_bytes"] = (
        target_dir / "selected_model.joblib"
    ).stat().st_size
    report["selected_model_artifact_bytes"] = (
        target_dir / "selected_model.joblib"
    ).stat().st_size
    _write_csv(target_dir / "validation_predictions.csv", PREDICTION_FIELDS, prediction_rows)
    _write_json(target_dir / "model_comparison.json", report)
    _write_json(target_dir / "model_selection.json", selection)
    return Phase3Summary(
        target_dir,
        len(train_scenarios),
        len(validation_scenarios),
        selected_model_id,
    )


def _load_dataset(dataset_dir: Path) -> _Dataset:
    manifest_path = dataset_dir / "manifest.json"
    labels_path = dataset_dir / "candidate_labels.csv"
    baselines_path = dataset_dir / "scenario_baselines.csv"
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    # The manifest's feature whitelist: non-empty, unique names, all starting with "feature_".
    feature_columns = manifest.get("model_feature_columns")
    if (
        not isinstance(feature_columns, list)
        or not feature_columns
        or any(not isinstance(name, str) or not name.startswith("feature_") for name in feature_columns)
        or len(set(feature_columns)) != len(feature_columns)
    ):
        raise ValueError("manifest has an invalid model_feature_columns whitelist")
    # Number of candidates every scenario must have.
    expected_candidate_count = manifest.get("candidate_count")
    if (
        isinstance(expected_candidate_count, bool)
        or not isinstance(expected_candidate_count, int)
        or expected_candidate_count < 1
    ):
        raise ValueError("manifest has an invalid candidate_count")

    with labels_path.open(newline="", encoding="utf-8") as stream:
        labels = list(csv.DictReader(stream))
    with baselines_path.open(newline="", encoding="utf-8") as stream:
        baseline_rows = list(csv.DictReader(stream))
    if not labels or not baseline_rows:
        raise ValueError("Phase 2 candidate labels and scenario baselines must be non-empty")
    # Both files must have the columns this module reads.
    required_label_columns = {
        "meta_scenario_id",
        "meta_split",
        "meta_candidate_id",
        "target_minimum_eye_snr_db",
        "diagnostic_candidate_valid",
        *feature_columns,
    }
    if not required_label_columns.issubset(labels[0]):
        missing = sorted(required_label_columns - set(labels[0]))
        raise ValueError(f"candidate labels are missing required columns: {missing}")
    required_baseline_columns = {
        "meta_scenario_id",
        "meta_split",
        "catalog_optimum_minimum_eye_snr_db",
        "coarse_to_fine_minimum_eye_snr_db",
        "coarse_to_fine_candidate_evaluations",
    }
    if not required_baseline_columns.issubset(baseline_rows[0]):
        missing = sorted(required_baseline_columns - set(baseline_rows[0]))
        raise ValueError(f"scenario baselines are missing required columns: {missing}")

    # Leakage guard: no test rows may reach training.
    if any(row["meta_split"] not in ("train", "validation") for row in labels):
        raise ValueError("Phase 3 input may contain train/validation rows only")
    # One baseline row per scenario.
    baseline_by_id: dict[str, dict[str, str]] = {}
    for row in baseline_rows:
        scenario_id = row["meta_scenario_id"]
        if scenario_id in baseline_by_id:
            raise ValueError(f"duplicate scenario baseline: {scenario_id}")
        baseline_by_id[scenario_id] = row
    # Each scenario lies in exactly one split and lists each candidate once.
    scenario_split: dict[str, str] = {}
    scenario_candidates: dict[str, set[str]] = {}
    for row in labels:
        scenario_id = row["meta_scenario_id"]
        split = row["meta_split"]
        prior_split = scenario_split.setdefault(scenario_id, split)
        if prior_split != split:
            raise ValueError(f"scenario {scenario_id} appears in multiple splits")
        candidates = scenario_candidates.setdefault(scenario_id, set())
        candidate_id = row["meta_candidate_id"]
        if candidate_id in candidates:
            raise ValueError(f"duplicate candidate {candidate_id} in scenario {scenario_id}")
        candidates.add(candidate_id)
    # Every scenario has the full catalog and a baseline row with the same split.
    for scenario_id, candidate_ids in scenario_candidates.items():
        if len(candidate_ids) != expected_candidate_count:
            raise ValueError(
                f"scenario {scenario_id} has {len(candidate_ids)} candidates; "
                f"expected {expected_candidate_count}"
            )
        baseline = baseline_by_id.get(scenario_id)
        if baseline is None or baseline["meta_split"] != scenario_split[scenario_id]:
            raise ValueError(f"scenario {scenario_id} has no matching baseline row")
    if set(baseline_by_id) != set(scenario_candidates):
        raise ValueError("baseline and candidate-label scenario IDs do not match")

    # A valid candidate has a target value; an invalid one has none.
    for row in labels:
        valid = _parse_bool(row["diagnostic_candidate_valid"])
        target = row["target_minimum_eye_snr_db"].strip()
        if valid and not target:
            raise ValueError("valid candidate label is missing its target value")
        if not valid and target:
            raise ValueError("invalid candidate label must not have a target value")
    return _Dataset(manifest, labels, baseline_by_id, tuple(feature_columns))


def _parse_bool(value: str) -> bool:
    # CSV text "True"/"1" or "False"/"0" (any case); anything else is an error.
    normalized = value.strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0"):
        return False
    raise ValueError(f"invalid candidate-validity value: {value!r}")


def _scenario_ids(rows: list[dict[str, str]]) -> set[str]:
    # The distinct scenarios among the rows.
    return {row["meta_scenario_id"] for row in rows}


def _feature_matrix(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
) -> np.ndarray:
    # One row per CSV row, one column per feature, all finite numbers.
    matrix = np.asarray(
        [[float(row[name]) for name in feature_columns] for row in rows],
        dtype=float,
    )
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("model features must be a finite two-dimensional matrix")
    return matrix


def _training_arrays(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    # Features and targets of the valid candidates only (invalid ones have no target).
    valid_rows = [row for row in rows if _parse_bool(row["diagnostic_candidate_valid"])]
    if not valid_rows:
        raise ValueError("each train/validation split must contain valid candidate labels")
    features = _feature_matrix(valid_rows, feature_columns)
    targets = np.asarray(
        [float(row["target_minimum_eye_snr_db"]) for row in valid_rows],
        dtype=float,
    )
    if not np.isfinite(targets).all():
        raise ValueError("candidate targets must be finite")
    return features, targets


def _make_model(model_id: str) -> Any:
    # A fresh, unfitted model with the settings listed in MODEL_SPECS.
    if model_id == "linear_ridge":
        # Standardized features, then ridge regression.
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if model_id == "extra_trees":
        # Randomized tree ensemble (works on unscaled features).
        return ExtraTreesRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            max_leaf_nodes=32,
            max_features=1.0,
            random_state=MODEL_SEED,
            n_jobs=1,
        )
    if model_id == "mlp_16x16":
        # Standardized features, then a small neural network with two hidden layers of 16.
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(16, 16),
                activation="relu",
                solver="adam",
                alpha=1e-3,
                learning_rate_init=1e-3,
                max_iter=1500,
                tol=1e-5,
                early_stopping=False,
                random_state=MODEL_SEED,
            ),
        )
    raise ValueError(f"unknown model ID: {model_id}")


def _score_model(
    model_id: str,
    predictions: np.ndarray,
    validation_rows: list[dict[str, str]],
    dataset: _Dataset,
    support_min: np.ndarray,
    support_max: np.ndarray,
    evaluator_config: dict[str, Any],
    fit_seconds: float,
    prediction_seconds: float,
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    # Group the predictions by scenario, write one prediction row each, and collect
    # the valid labels for the prediction-error metrics.
    grouped: dict[str, list[tuple[dict[str, str], float]]] = {}
    prediction_rows: list[dict[str, object]] = []
    valid_actual: list[float] = []
    valid_predicted: list[float] = []
    for row, prediction in zip(validation_rows, predictions):
        prediction_rows.append(
            {
                "model_id": model_id,
                "meta_scenario_id": row["meta_scenario_id"],
                "meta_split": row["meta_split"],
                "meta_candidate_id": row["meta_candidate_id"],
                "target_minimum_eye_snr_db": row["target_minimum_eye_snr_db"],
                "predicted_minimum_eye_snr_db": float(prediction),
                "diagnostic_candidate_valid": row["diagnostic_candidate_valid"],
            }
        )
        grouped.setdefault(row["meta_scenario_id"], []).append((row, float(prediction)))
        if _parse_bool(row["diagnostic_candidate_valid"]):
            valid_actual.append(float(row["target_minimum_eye_snr_db"]))
            valid_predicted.append(float(prediction))
    # Prediction accuracy over the valid candidates.
    actual = np.asarray(valid_actual, dtype=float)
    predicted = np.asarray(valid_predicted, dtype=float)
    residual = predicted - actual
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    # Policy metrics, accumulated per scenario.
    top1_regrets: list[float] = []
    top5_regrets: list[float] = []
    policy_regrets: list[float] = []
    ood_scenarios = 0
    invalid_shortlist_fallback_scenarios = 0
    policy_candidate_evaluations = 0
    family_scenarios: dict[str, list[dict[str, Any]]] = {}
    for scenario_id, scored_rows in grouped.items():
        # Rank: highest prediction first, ties by candidate ID.
        scored_rows.sort(key=lambda item: (-item[1], item[0]["meta_candidate_id"]))
        # Out of distribution if any input lies outside the training range.
        scenario_features = _feature_matrix(
            [row for row, _ in scored_rows],
            dataset.feature_columns,
        )
        is_ood = bool(
            np.any(scenario_features < support_min - SUPPORT_TOLERANCE)
            or np.any(scenario_features > support_max + SUPPORT_TOLERANCE)
        )
        # Oracle: the best measured score in the whole catalog.
        true_valid = [
            float(row["target_minimum_eye_snr_db"])
            for row, _ in scored_rows
            if _parse_bool(row["diagnostic_candidate_valid"])
        ]
        if not true_valid:
            raise ValueError(f"validation scenario {scenario_id} has no valid candidate")
        oracle = max(true_valid)
        baseline = dataset.baselines[scenario_id]
        # Channel family label, e.g. "loss-12-skin-0.5".
        family = (
            f"loss-{float(baseline['meta_loss_db']):g}-"
            f"skin-{float(baseline['meta_skin_fraction']):g}"
        )
        family_result: dict[str, Any] = {
            "top1_regret_db": None,
            "top5_regret_db": None,
            "policy_regret_db": None,
            "fallback": False,
        }
        family_scenarios.setdefault(family, []).append(family_result)
        if is_ood:
            # Out-of-distribution fallback: the policy runs coarse-to-fine instead.
            ood_scenarios += 1
            family_result["fallback"] = True
            coarse_score = float(baseline["coarse_to_fine_minimum_eye_snr_db"])
            regret = max(0.0, oracle - coarse_score)
            policy_regrets.append(regret)
            family_result["policy_regret_db"] = regret
            policy_candidate_evaluations += int(
                baseline["coarse_to_fine_candidate_evaluations"]
            )
            continue

        # Top-1 regret: taking the single best-predicted candidate (if it is valid).
        top1_row = scored_rows[0][0]
        if _parse_bool(top1_row["diagnostic_candidate_valid"]):
            top1_regret = max(
                0.0,
                oracle - float(top1_row["target_minimum_eye_snr_db"]),
            )
            top1_regrets.append(top1_regret)
            family_result["top1_regret_db"] = top1_regret
        # Policy: measure the top K and keep the best valid one.
        top_k_valid = [
            row
            for row, _ in scored_rows[:TOP_K]
            if _parse_bool(row["diagnostic_candidate_valid"])
        ]
        if top_k_valid:
            selected_score = max(float(row["target_minimum_eye_snr_db"]) for row in top_k_valid)
            top5_regret = max(0.0, oracle - selected_score)
            top5_regrets.append(top5_regret)
            policy_regrets.append(top5_regret)
            family_result["top5_regret_db"] = top5_regret
            family_result["policy_regret_db"] = top5_regret
            policy_candidate_evaluations += TOP_K
        else:
            # All top-K candidates invalid: fall back to coarse-to-fine (paying for both).
            invalid_shortlist_fallback_scenarios += 1
            family_result["fallback"] = True
            coarse_score = float(baseline["coarse_to_fine_minimum_eye_snr_db"])
            regret = max(0.0, oracle - coarse_score)
            policy_regrets.append(regret)
            family_result["policy_regret_db"] = regret
            policy_candidate_evaluations += (
                TOP_K + int(baseline["coarse_to_fine_candidate_evaluations"])
            )

    scenario_count = len(grouped)
    in_distribution_scenarios = scenario_count - ood_scenarios
    # Symbols per candidate evaluation, to turn evaluation counts into symbol costs.
    adaptation_symbols = int(evaluator_config["adaptation_symbols"])
    measurement_symbols = int(evaluator_config["measurement_symbols"])
    reference_symbols = int(evaluator_config["reference_symbols"])
    # Conventional baseline over the same scenarios: its cost and its regret.
    coarse_evaluations = sum(
        int(dataset.baselines[scenario_id]["coarse_to_fine_candidate_evaluations"])
        for scenario_id in grouped
    )
    coarse_regrets = [
        max(
            0.0,
            max(
                float(row["target_minimum_eye_snr_db"])
                for row, _ in scored_rows
                if _parse_bool(row["diagnostic_candidate_valid"])
            )
            - float(dataset.baselines[scenario_id]["coarse_to_fine_minimum_eye_snr_db"]),
        )
        for scenario_id, scored_rows in grouped.items()
    ]
    # Mean regrets and fallback counts per channel family.
    family_metrics = {}
    for family, scenarios in sorted(family_scenarios.items()):
        family_metrics[family] = {
            "scenarios": len(scenarios),
            "top1_mean_regret_db": _mean_or_none(
                [item["top1_regret_db"] for item in scenarios if item["top1_regret_db"] is not None]
            ),
            "top5_mean_regret_db": _mean_or_none(
                [item["top5_regret_db"] for item in scenarios if item["top5_regret_db"] is not None]
            ),
            "policy_mean_regret_db": _mean_or_none(
                [item["policy_regret_db"] for item in scenarios if item["policy_regret_db"] is not None]
            ),
            "fallback_scenarios": sum(bool(item["fallback"]) for item in scenarios),
        }
    # Everything the model comparison report needs for this model.
    result = {
        "validation_prediction_mae_db": mae,
        "validation_prediction_rmse_db": rmse,
        "validation_top1_mean_regret_db": _mean_or_none(top1_regrets),
        "validation_top1_scored_scenarios": len(top1_regrets),
        "validation_top5_mean_regret_db": _mean_or_none(top5_regrets),
        "validation_top5_scored_scenarios": len(top5_regrets),
        "validation_policy_mean_top5_regret_db": _mean_or_none(policy_regrets),
        "validation_policy_max_top5_regret_db": max(policy_regrets, default=None),
        "validation_scenarios": scenario_count,
        "validation_in_distribution_scenarios": in_distribution_scenarios,
        "validation_ood_fallback_scenarios": ood_scenarios,
        "validation_invalid_shortlist_fallback_scenarios": (
            invalid_shortlist_fallback_scenarios
        ),
        "validation_ood_fallback_rate": ood_scenarios / scenario_count,
        "validation_fallback_rate": (
            ood_scenarios + invalid_shortlist_fallback_scenarios
        )
        / scenario_count,
        "validation_by_family": family_metrics,
        "policy_candidate_evaluations_upper_bound": policy_candidate_evaluations,
        "policy_adaptation_symbols_upper_bound": (
            policy_candidate_evaluations * adaptation_symbols
        ),
        "policy_measurement_symbols_upper_bound": (
            policy_candidate_evaluations * measurement_symbols
        ),
        "reference_symbols": scenario_count * reference_symbols,
        "coarse_to_fine_mean_regret_db": _mean_or_none(coarse_regrets),
        "coarse_to_fine_candidate_evaluations": coarse_evaluations,
        "coarse_to_fine_adaptation_symbols": coarse_evaluations * adaptation_symbols,
        "coarse_to_fine_measurement_symbols": coarse_evaluations * measurement_symbols,
        "mean_policy_candidate_evaluations_per_scenario": (
            policy_candidate_evaluations / scenario_count
        ),
        "fit_seconds": fit_seconds,
        "prediction_seconds": prediction_seconds,
        "inference_microseconds_per_candidate": (
            prediction_seconds * 1_000_000 / len(validation_rows)
        ),
        "top_k": TOP_K,
        "model_id": model_id,
    }
    return result, prediction_rows


def _mean_or_none(values: list[float]) -> float | None:
    # Mean of a list, or None for an empty list (stored as null in JSON).
    return float(np.mean(values)) if values else None


def _sha256(path: Path) -> str:
    # SHA-256 of a file, read in 1 MiB chunks.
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
    # Mode "x" refuses to overwrite an existing file.
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    # Mode "x" refuses to overwrite; allow_nan=False rejects NaN and infinity (not valid JSON).
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    # Command line: python -m serdes_sim.ctle_ranker [--dataset ...] [--output ...] [--model-version ...]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="train/validation dataset directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="new output directory for trained rankers and validation report",
    )
    parser.add_argument(
        "--model-version",
        choices=tuple(MODEL_DATASET_VERSIONS),
        default="phase3-v1",
        help="model version, which must match the dataset version",
    )
    args = parser.parse_args(argv)
    # Default input and output folders of each model version.
    dataset_dir = args.dataset or Path(
        "data/ml_equalizer/phase2-v1"
        if args.model_version == "phase3-v1"
        else "data/ml_equalizer/phase5-data-v1"
    )
    output_dir = args.output or Path(
        "data/ml_equalizer/phase3-v1"
        if args.model_version == "phase3-v1"
        else "data/ml_equalizer/phase5-v1"
    )
    summary = train_phase3_rankers(
        dataset_dir,
        output_dir,
        model_version=args.model_version,
    )
    print(
        f"Trained 3 rankers on {summary.training_scenarios} train scenarios; "
        f"selected {summary.selected_model} using {summary.validation_scenarios} "
        f"validation scenarios. Results: {summary.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
