from dataclasses import replace

import numpy as np
import pytest

from serdes_sim.ctle_benchmark import (
    CandidateEvaluation,
    AggressorImpairment,
    CtleBenchmarkConfig,
    CtleCandidateEvaluator,
    CtleScenario,
    EchoImpairment,
    coarse_to_fine_search,
    estimate_reference_features,
)
from serdes_sim.ctle_cascade import three_stage_ctle_catalog
from serdes_sim.signal import symbols_to_levels


def _small_config():
    return CtleBenchmarkConfig(
        channel_fft_size=1024,
        reference_symbols=2048,
        adaptation_symbols=5000,
        measurement_symbols=5000,
        noise_taps=24,
        noise_fft_size=256,
    )


def test_reference_feature_estimator_recovers_a_known_short_pulse():
    rng = np.random.default_rng(4)
    symbols = rng.integers(0, 4, 5000)
    levels = symbols_to_levels(symbols).astype(float)
    pulse = np.zeros(17)
    pulse[1:] = np.linspace(-0.02, 0.15, 16)
    received = np.convolve(levels, pulse)[: levels.size]

    features = estimate_reference_features(symbols, received, cursor=4)

    assert np.allclose(features.pulse_estimate, pulse[1:], atol=1e-10)
    assert features.fit_residual_rms < 1e-10
    assert features.as_array().shape == (17,)


def test_reference_feature_estimator_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        estimate_reference_features(np.zeros(20, dtype=int), np.zeros(19), cursor=4)
    with pytest.raises(ValueError):
        estimate_reference_features(np.zeros(20, dtype=int), np.zeros(20), cursor=2)


def test_candidate_evaluation_is_reproducible_and_returns_eye_metrics():
    evaluator = CtleCandidateEvaluator(_small_config())
    prepared = evaluator.prepare(CtleScenario(12.0, 0.5, 0.05, seed=3))
    candidate = three_stage_ctle_catalog()[62]

    first = evaluator.evaluate(prepared, candidate)
    second = evaluator.evaluate(prepared, candidate)

    assert prepared.features.as_array().shape == (17,)
    assert first == second
    assert first.candidate_id == candidate.candidate_id
    assert len(first.per_eye_snr_db) == 3
    assert np.isfinite(first.minimum_eye_snr_db)
    assert first.training_mse >= 0


def test_candidate_evaluation_preserves_invalid_measurement_status():
    config = replace(_small_config(), measurement_symbols=2)
    evaluator = CtleCandidateEvaluator(config)
    prepared = evaluator.prepare(CtleScenario(12.0, 0.5, 0.05, seed=3))

    result = evaluator.evaluate(prepared, three_stage_ctle_catalog()[62])

    assert not result.valid
    assert result.invalid_reason == "measurement has fewer than two samples for a PAM4 level"
    assert np.isnan(result.per_eye_snr_db).all()
    assert result.minimum_eye_snr_db == float("-inf")


def test_candidate_evaluation_reports_ltp_for_repeatable_impairment_streams():
    evaluator = CtleCandidateEvaluator(_small_config())
    scenario = CtleScenario(
        12.0,
        0.5,
        0.05,
        seed=3,
        echo=EchoImpairment(rho=-0.1, delay_ui=2),
        aggressor=AggressorImpairment(),
    )
    prepared = evaluator.prepare(scenario)
    candidate = three_stage_ctle_catalog()[62]

    first = evaluator.evaluate(prepared, candidate)
    second = evaluator.evaluate(prepared, candidate)

    assert first == second
    assert first.ltp is not None
    assert first.ltp.valid or first.ltp.invalid_reason is not None


def test_prbs_verification_reports_independent_held_out_bit_count():
    evaluator = CtleCandidateEvaluator(_small_config())
    prepared = evaluator.prepare(
        CtleScenario(
            12.0,
            0.5,
            0.05,
            seed=3,
            echo=EchoImpairment(rho=0.1, delay_ui=5),
            aggressor=AggressorImpairment(),
        )
    )

    result = evaluator.verify_prbs(
        prepared,
        three_stage_ctle_catalog()[62],
        n_bits=4096,
        order=7,
        train_seed=1,
        test_seed=2,
        warmup_symbols=16,
    )

    assert result.n_bits == 4096
    assert result.prbs_order == 7
    assert result.prbs_train_seed == 1
    assert result.prbs_test_seed == 2
    assert result.symbol_error_runs is not None


def test_coarse_to_fine_refines_the_best_neighbor_once():
    catalog = three_stage_ctle_catalog()
    by_id = {candidate.candidate_id: candidate for candidate in catalog}

    def evaluate(candidate):
        score = -sum(
            (index - 3) ** 2
            for index in (candidate.low.index, candidate.mid.index, candidate.high.index)
        )
        return CandidateEvaluation(candidate.candidate_id, (score,) * 3, score, 0.0)

    result = coarse_to_fine_search(evaluate, catalog)

    assert result.best.candidate_id == "ctle-L3-M3-H3"
    assert result.coarse_evaluations == 27
    assert 27 <= len(result.evaluations) <= 54
    assert len({item.candidate_id for item in result.evaluations}) == len(result.evaluations)


def test_coarse_to_fine_breaks_exact_ties_by_stable_candidate_id():
    catalog = three_stage_ctle_catalog()

    def evaluate(candidate):
        return CandidateEvaluation(candidate.candidate_id, (0.0, 0.0, 0.0), 0.0, 0.0)

    result = coarse_to_fine_search(evaluate, catalog)

    assert result.best.candidate_id == "ctle-L0-M0-H0"
