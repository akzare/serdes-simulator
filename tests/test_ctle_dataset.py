import csv
import json

import numpy as np
import pytest

from serdes_sim.ctle_benchmark import CtleBenchmarkConfig, CtleCandidateEvaluator, CtleScenario
from serdes_sim.ctle_dataset import (
    MODEL_FEATURE_COLUMNS,
    Phase2Scenario,
    generate_phase2_dataset,
    phase2_scenarios,
    phase3_test_scenarios,
    phase4_test_scenarios,
    phase5_scenarios,
    phase5_test_scenarios,
)


def _small_evaluator():
    return CtleCandidateEvaluator(
        CtleBenchmarkConfig(
            channel_fft_size=256,
            reference_symbols=512,
            adaptation_symbols=1000,
            measurement_symbols=1000,
            noise_taps=16,
            noise_fft_size=64,
        )
    )


def test_phase2_scenarios_match_frozen_train_and_validation_partitions():
    scenarios = phase2_scenarios()

    assert len(scenarios) == 63
    assert sum(item.split == "train" for item in scenarios) == 45
    assert sum(item.split == "validation" for item in scenarios) == 18
    assert all(item.split != "test" for item in scenarios)
    assert len({item.scenario_id for item in scenarios}) == 63


def test_phase3_test_scenarios_are_frozen_and_separate():
    development = phase2_scenarios()
    held_out = phase3_test_scenarios()

    assert len(held_out) == 18
    assert all(item.split == "test" for item in held_out)
    assert not {item.scenario_id for item in development} & {
        item.scenario_id for item in held_out
    }


def test_phase4_generalization_scenarios_are_frozen_and_cover_loss_regimes():
    development = phase2_scenarios()
    held_out = phase4_test_scenarios()
    development_families = {
        (item.scenario.loss_db, item.scenario.skin_fraction)
        for item in development
    }
    held_out_families = {
        (item.scenario.loss_db, item.scenario.skin_fraction)
        for item in held_out
    }

    assert len(held_out) == 72
    assert all(item.split == "test" for item in held_out)
    assert not {item.scenario_id for item in development} & {
        item.scenario_id for item in held_out
    }
    assert not development_families & held_out_families
    assert {loss_db for loss_db, _ in held_out_families} == {
        10.0,
        14.0,
        18.0,
        22.0,
    }
    assert {skin for _, skin in held_out_families} == {0.35, 0.65}
    assert all(item.scenario.loss_db >= 0 for item in held_out)
    assert all(item.scenario.seed in (1, 2, 3) for item in held_out)


def test_phase5_development_and_holdout_are_disjoint_from_phase4():
    development = phase5_scenarios()
    held_out = phase5_test_scenarios()
    phase4_holdout = phase4_test_scenarios()
    development_families = {
        (item.scenario.loss_db, item.scenario.skin_fraction)
        for item in development
    }
    held_out_families = {
        (item.scenario.loss_db, item.scenario.skin_fraction)
        for item in held_out
    }
    train_scenarios = {item for item in development if item.split == "train"}
    validation_scenarios = {
        item for item in development if item.split == "validation"
    }

    assert len(development) == 135
    assert len({item.scenario_id for item in development}) == 135
    assert len(train_scenarios) == 81
    assert len(validation_scenarios) == 54
    assert len(held_out) == 72
    assert not {item.scenario_id for item in development} & {
        item.scenario_id for item in phase4_holdout
    }
    assert not {item.scenario_id for item in development} & {
        item.scenario_id for item in held_out
    }
    assert not development_families & held_out_families
    assert not {
        (item.scenario.loss_db, item.scenario.skin_fraction)
        for item in phase4_holdout
    } & development_families
    assert {loss for loss, _ in held_out_families} == {8.0, 11.0, 21.0, 24.0}
    assert {skin for _, skin in held_out_families} == {0.35, 0.65}
    assert all(item.split == "test" for item in held_out)


def test_dataset_writes_exhaustive_labels_baselines_and_reproducibility_manifest(tmp_path):
    scenario = phase2_scenarios()[0]
    output = tmp_path / "phase2"

    summary = generate_phase2_dataset(
        output,
        evaluator=_small_evaluator(),
        scenarios=(scenario,),
    )

    assert summary.scenario_count == 1
    assert summary.candidate_label_count == 125
    assert summary.train_scenarios == 1
    assert summary.validation_scenarios == 0

    with (output / "candidate_labels.csv").open(newline="", encoding="utf-8") as stream:
        candidate_rows = list(csv.DictReader(stream))
    with (output / "scenario_baselines.csv").open(newline="", encoding="utf-8") as stream:
        baseline_rows = list(csv.DictReader(stream))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))

    assert len(candidate_rows) == 125
    assert len(baseline_rows) == 1
    assert tuple(manifest["model_feature_columns"]) == MODEL_FEATURE_COLUMNS
    assert not any("loss_db" in name or "candidate_id" in name for name in MODEL_FEATURE_COLUMNS)
    assert all(row["meta_split"] == "train" for row in candidate_rows)
    assert all(row["meta_candidate_id"].startswith("ctle-") for row in candidate_rows)
    assert manifest["split_policy"]["test_rows_generated"] is False
    assert len(manifest["scenario_metadata"][0]["seed_streams"]) == 9
    assert all(
        stream["entropy_words"] and stream["spawn_key"]
        for stream in manifest["scenario_metadata"][0]["seed_streams"]
    )

    baseline = baseline_rows[0]
    assert int(baseline["exhaustive_candidate_evaluations"]) == 125
    assert 27 <= int(baseline["coarse_to_fine_candidate_evaluations"]) <= 54
    assert float(baseline["coarse_to_fine_optimality_gap_db"]) >= 0.0
    assert int(baseline["exhaustive_measurement_symbols"]) == 125_000
    assert np.isfinite(float(baseline["catalog_optimum_minimum_eye_snr_db"]))

    repeated_output = tmp_path / "phase2-repeated"
    generate_phase2_dataset(
        repeated_output,
        evaluator=_small_evaluator(),
        scenarios=(scenario,),
    )
    for filename in ("candidate_labels.csv", "scenario_baselines.csv", "manifest.json"):
        assert (output / filename).read_bytes() == (repeated_output / filename).read_bytes()


def test_phase5_dataset_version_is_recorded_and_rejects_phase4_rows(tmp_path):
    output = tmp_path / "phase5-data"
    scenario = phase5_scenarios()[0]
    summary = generate_phase2_dataset(
        output,
        evaluator=_small_evaluator(),
        scenarios=(scenario,),
        dataset_version="phase5-v1",
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))

    assert summary.scenario_count == 1
    assert manifest["dataset_version"] == "phase5-v1"
    assert manifest["split_policy"]["test_set_version"] == "phase5-v1"
    assert manifest["split_policy"]["phase4_holdout_reused"] is False
    assert manifest["split_policy"]["test_rows_generated"] is False

    phase4_scenario = phase4_test_scenarios()[0]
    disguised_phase4 = Phase2Scenario(
        phase4_scenario.scenario_id,
        "train",
        phase4_scenario.scenario,
    )
    with pytest.raises(ValueError, match="frozen train/validation split"):
        generate_phase2_dataset(
            tmp_path / "must-not-write",
            evaluator=_small_evaluator(),
            scenarios=(disguised_phase4,),
            dataset_version="phase5-v1",
        )


def test_phase2_generator_rejects_test_scenarios_and_existing_output(tmp_path):
    test_scenario = Phase2Scenario(
        "held-out",
        "test",
        CtleScenario(16.0, 0.35, 0.1, seed=1),
    )
    unfrozen_training_scenario = Phase2Scenario(
        "unfrozen",
        "train",
        CtleScenario(16.0, 0.35, 0.1, seed=1),
    )
    output = tmp_path / "not-written"

    with pytest.raises(ValueError, match="test is held out"):
        generate_phase2_dataset(
            output,
            evaluator=_small_evaluator(),
            scenarios=(test_scenario,),
        )
    assert not output.exists()

    with pytest.raises(ValueError, match="frozen train/validation split"):
        generate_phase2_dataset(
            output,
            evaluator=_small_evaluator(),
            scenarios=(unfrozen_training_scenario,),
        )
    assert not output.exists()

    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="output directory already exists"):
        generate_phase2_dataset(
            existing,
            evaluator=_small_evaluator(),
            scenarios=(phase2_scenarios()[0],),
        )
