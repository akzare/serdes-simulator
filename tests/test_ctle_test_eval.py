import csv
import hashlib
import json

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from serdes_sim.ctle_benchmark import CtleBenchmarkConfig, CtleCandidateEvaluator
from serdes_sim.ctle_dataset import (
    MODEL_FEATURE_COLUMNS,
    phase3_test_scenarios,
    phase4_test_scenarios,
    phase5_test_scenarios,
)
from serdes_sim.ctle_test_eval import evaluate_frozen_phase3_policy


def _write_frozen_phase3_fixture(
    root,
    outside_support=False,
    model_version="phase3-v1",
    dataset_version="phase2-v1",
):
    phase2 = root / "phase2"
    phase3 = root / "phase3"
    phase2.mkdir()
    phase3.mkdir()
    config = CtleBenchmarkConfig(
        channel_fft_size=256,
        reference_symbols=512,
        adaptation_symbols=1000,
        measurement_symbols=1000,
        noise_taps=16,
        noise_fft_size=64,
    )
    (phase2 / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_version": dataset_version,
                "candidate_count": 125,
                "model_feature_columns": list(MODEL_FEATURE_COLUMNS),
                "evaluator_config": {
                    key: getattr(config, key)
                    for key in config.__dataclass_fields__
                },
            }
        ),
        encoding="utf-8",
    )
    model = DummyRegressor(strategy="constant", constant=0.0)
    model.fit(np.zeros((2, len(MODEL_FEATURE_COLUMNS))), np.zeros(2))
    model_path = phase3 / "selected_model.joblib"
    joblib.dump(model, model_path)
    bound_min = -1e-12 if outside_support else -1e6
    bound_max = 1e-12 if outside_support else 1e6
    selection = {
        "phase": model_version,
        "dataset_version": dataset_version,
        "selected_model": "dummy",
        "selected_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "feature_columns": list(MODEL_FEATURE_COLUMNS),
        "training_feature_min": {
            name: bound_min for name in MODEL_FEATURE_COLUMNS
        },
        "training_feature_max": {
            name: bound_max for name in MODEL_FEATURE_COLUMNS
        },
        "policy": {
            "top_k": 5,
            "test_scenarios_used": False,
        },
    }
    (phase3 / "model_selection.json").write_text(
        json.dumps(selection), encoding="utf-8"
    )
    return phase2, phase3, config


@pytest.mark.parametrize(
    ("outside_support", "expected_fallback"),
    ((False, False), (True, True)),
)
def test_frozen_test_evaluator_reports_shortlist_or_coarse_fallback(
    tmp_path,
    outside_support,
    expected_fallback,
):
    phase2, phase3, config = _write_frozen_phase3_fixture(
        tmp_path,
        outside_support=outside_support,
    )
    output = tmp_path / "test-results"
    summary = evaluate_frozen_phase3_policy(
        phase2,
        phase3,
        output,
        evaluator=CtleCandidateEvaluator(config),
        scenarios=phase3_test_scenarios()[:1],
    )

    assert summary.scenario_count == 1
    assert summary.selected_model == "dummy"
    assert summary.ber_runs == 0
    with (output / "test_scenario_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        metrics = next(csv.DictReader(stream))
    with (output / "test_candidate_outcomes.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        outcomes = list(csv.DictReader(stream))
    report = json.loads((output / "test_report.json").read_text(encoding="utf-8"))

    assert len(outcomes) == 125
    assert metrics["meta_scenario_id"] == phase3_test_scenarios()[0].scenario_id
    assert bool(metrics["policy_fallback_reason"]) is expected_fallback
    assert int(metrics["policy_candidate_evaluations"]) >= 5
    assert report["test_scenarios_used_for_training_or_selection"] is False
    assert report["candidate_outcome_rows"] == 125
    assert report["threshold_dependent_top_k_success_or_recall"] is None


def test_frozen_test_evaluator_rejects_modified_model_and_existing_output(tmp_path):
    phase2, phase3, config = _write_frozen_phase3_fixture(tmp_path)
    model_path = phase3 / "selected_model.joblib"
    model_path.write_bytes(model_path.read_bytes() + b"tampered")
    output = tmp_path / "test-results"

    with pytest.raises(ValueError, match="model hash"):
        evaluate_frozen_phase3_policy(
            phase2,
            phase3,
            output,
            evaluator=CtleCandidateEvaluator(config),
            scenarios=phase3_test_scenarios()[:1],
        )
    assert not output.exists()

    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="output directory already exists"):
        evaluate_frozen_phase3_policy(phase2, phase3, existing)


def test_phase4_generalization_evaluation_reports_diversity_and_test_design(tmp_path):
    phase2, phase3, config = _write_frozen_phase3_fixture(tmp_path)
    output = tmp_path / "phase4-results"
    summary = evaluate_frozen_phase3_policy(
        phase2,
        phase3,
        output,
        evaluator=CtleCandidateEvaluator(config),
        scenarios=phase4_test_scenarios()[:1],
        test_set="phase4-v1",
    )

    report = json.loads((output / "test_report.json").read_text(encoding="utf-8"))

    assert summary.test_set == "phase4-v1"
    assert report["phase"] == "phase4-generalization-test-v1"
    assert report["test_set"] == "phase4-v1"
    assert report["test_set_scenario_count"] == 72
    assert len(report["test_set_scenario_sha256"]) == 64
    assert report["test_set_loss_regimes"] == {
        "interpolation_loss_levels_db": [14.0, 18.0],
        "out_of_training_range_loss_levels_db": [10.0, 22.0],
    }
    assert report["recommendation_diversity"]["policy"]["unique_candidate_count"] == 1
    assert report["ber_summary"] == {
        "included": False,
        "run_rows": 0,
        "unique_simulations": 0,
        "zero_error_runs": 0,
        "maximum_observed_ber": None,
        "maximum_reported_ci_high": None,
    }


def test_evaluator_rejects_phase4_scenarios_under_phase3_test_set(tmp_path):
    phase2, phase3, config = _write_frozen_phase3_fixture(tmp_path)
    output = tmp_path / "not-written"

    with pytest.raises(ValueError, match="frozen test scenarios only"):
        evaluate_frozen_phase3_policy(
            phase2,
            phase3,
            output,
            evaluator=CtleCandidateEvaluator(config),
            scenarios=phase4_test_scenarios()[:1],
        )

    assert not output.exists()


def test_phase5_evaluator_requires_phase5_model_and_reports_fresh_holdout(tmp_path):
    phase2, phase3, config = _write_frozen_phase3_fixture(
        tmp_path,
        model_version="phase5-v1",
        dataset_version="phase5-v1",
    )
    output = tmp_path / "phase5-results"
    summary = evaluate_frozen_phase3_policy(
        phase2,
        phase3,
        output,
        evaluator=CtleCandidateEvaluator(config),
        scenarios=phase5_test_scenarios()[:1],
        test_set="phase5-v1",
    )
    report = json.loads((output / "test_report.json").read_text(encoding="utf-8"))

    assert summary.test_set == "phase5-v1"
    assert report["phase"] == "phase5-generalization-test-v1"
    assert report["model_version"] == "phase5-v1"
    assert report["test_set_scenario_count"] == 72
    assert report["test_set_loss_regimes"] == {
        "interpolation_loss_levels_db": [11.0, 21.0],
        "out_of_training_range_loss_levels_db": [8.0, 24.0],
    }


def test_phase3_model_cannot_be_evaluated_on_phase5_holdout(tmp_path):
    phase2, phase3, config = _write_frozen_phase3_fixture(tmp_path)
    output = tmp_path / "not-written"

    with pytest.raises(ValueError, match="cannot be evaluated on the phase5-v1 holdout"):
        evaluate_frozen_phase3_policy(
            phase2,
            phase3,
            output,
            evaluator=CtleCandidateEvaluator(config),
            test_set="phase5-v1",
        )

    assert not output.exists()
