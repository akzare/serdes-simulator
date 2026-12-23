import csv
import json

import joblib
import pytest

from serdes_sim.ctle_ranker import MODEL_IDS, train_phase3_rankers


FEATURE_COLUMNS = ("feature_context", "feature_ctle_u")
CATALOG_SIZE = 125


def _write_phase2_fixture(dataset_dir, include_test=False, dataset_version="phase2-v1"):
    dataset_dir.mkdir()
    scenario_specs = (
        ("train-a", "train", 0.0, 12.0, 0.35),
        ("train-b", "train", 0.5, 13.0, 0.35),
        ("validation-a", "validation", 0.2, 12.0, 0.50),
        ("validation-b", "validation", 0.3, 20.0, 0.50),
    )
    if include_test:
        scenario_specs += (("test-a", "test", 0.4, 16.0, 0.35),)
    manifest = {
        "dataset_version": dataset_version,
        "benchmark_id": "benchmark-test",
        "candidate_count": CATALOG_SIZE,
        "model_feature_columns": list(FEATURE_COLUMNS),
        "evaluator_config": {
            "adaptation_symbols": 100,
            "measurement_symbols": 100,
            "reference_symbols": 64,
        },
        "split_policy": {"test_rows_generated": False},
    }
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    label_fields = (
        "meta_scenario_id",
        "meta_split",
        "meta_candidate_id",
        *FEATURE_COLUMNS,
        "target_minimum_eye_snr_db",
        "diagnostic_candidate_valid",
    )
    baseline_rows = []
    with (dataset_dir / "candidate_labels.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=label_fields)
        writer.writeheader()
        for scenario_id, split, context, loss_db, skin_fraction in scenario_specs:
            scenario_offset = 0.1 if scenario_id.endswith("b") else 0.0
            scores = []
            for index in range(CATALOG_SIZE):
                candidate_id = f"ctle-{index:03d}"
                score = 20.0 + scenario_offset - abs(index - 20) / 20
                scores.append(score)
                writer.writerow(
                    {
                        "meta_scenario_id": scenario_id,
                        "meta_split": split,
                        "meta_candidate_id": candidate_id,
                        "feature_context": context,
                        "feature_ctle_u": index / (CATALOG_SIZE - 1),
                        "target_minimum_eye_snr_db": score,
                        "diagnostic_candidate_valid": "True",
                    }
                )
            baseline_rows.append(
                {
                    "meta_scenario_id": scenario_id,
                    "meta_split": split,
                    "catalog_optimum_minimum_eye_snr_db": max(scores),
                    "coarse_to_fine_minimum_eye_snr_db": max(scores),
                    "coarse_to_fine_candidate_evaluations": 34,
                    "meta_loss_db": loss_db,
                    "meta_skin_fraction": skin_fraction,
                }
            )

    with (dataset_dir / "scenario_baselines.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=baseline_rows[0].keys())
        writer.writeheader()
        writer.writerows(baseline_rows)


def test_phase3_trains_models_selects_validation_policy_without_test_rows(tmp_path):
    dataset = tmp_path / "phase2"
    _write_phase2_fixture(dataset)
    output = tmp_path / "phase3"

    summary = train_phase3_rankers(dataset, output)

    assert summary.training_scenarios == 2
    assert summary.validation_scenarios == 2
    assert summary.selected_model in MODEL_IDS
    assert {path.name for path in output.iterdir()} == {
        "selected_model.joblib",
        "validation_predictions.csv",
        "model_comparison.json",
        "model_selection.json",
    }

    comparison = json.loads((output / "model_comparison.json").read_text(encoding="utf-8"))
    selection = json.loads((output / "model_selection.json").read_text(encoding="utf-8"))
    with (output / "validation_predictions.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        predictions = list(csv.DictReader(stream))

    assert comparison["test_scenarios_used"] is False
    assert comparison["training_scenarios"] == 2
    assert comparison["validation_scenarios"] == 2
    assert set(comparison["model_results"]) == set(MODEL_IDS)
    assert len(predictions) == 3 * 2 * CATALOG_SIZE
    assert {row["meta_split"] for row in predictions} == {"validation"}
    assert selection["policy"]["top_k"] == 5
    assert selection["policy"]["test_scenarios_used"] is False
    assert selection["policy"]["snr_acceptance_threshold_db"] is None
    assert comparison["feature_columns"] == list(FEATURE_COLUMNS)
    assert comparison["selected_model_artifact_bytes"] > 0
    assert set(comparison["source_artifact_sha256"]) == {
        "manifest.json",
        "candidate_labels.csv",
        "scenario_baselines.csv",
    }
    assert all(
        len(value) == 64
        for value in comparison["source_artifact_sha256"].values()
    )
    model = joblib.load(output / "selected_model.joblib")
    assert len(model.predict([[0.2, 0.5]])) == 1


def test_phase3_rejects_test_rows_and_existing_output(tmp_path):
    dataset = tmp_path / "phase2"
    _write_phase2_fixture(dataset, include_test=True)
    output = tmp_path / "phase3"

    with pytest.raises(ValueError, match="train/validation rows only"):
        train_phase3_rankers(dataset, output)
    assert not output.exists()

    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="output directory already exists"):
        train_phase3_rankers(dataset, existing)


def test_phase5_trains_only_from_phase5_dataset_version(tmp_path):
    dataset = tmp_path / "phase5-data"
    _write_phase2_fixture(dataset, dataset_version="phase5-v1")
    output = tmp_path / "phase5-model"

    summary = train_phase3_rankers(
        dataset,
        output,
        model_version="phase5-v1",
    )

    selection = json.loads((output / "model_selection.json").read_text(encoding="utf-8"))
    comparison = json.loads((output / "model_comparison.json").read_text(encoding="utf-8"))
    assert summary.selected_model in MODEL_IDS
    assert selection["phase"] == "phase5-v1"
    assert selection["dataset_version"] == "phase5-v1"
    assert comparison["phase"] == "phase5-v1"

    with pytest.raises(ValueError, match="requires dataset version phase2-v1"):
        train_phase3_rankers(
            dataset,
            tmp_path / "wrong-version-model",
            model_version="phase3-v1",
        )
