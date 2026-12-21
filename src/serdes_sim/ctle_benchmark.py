"""Reproducible Phase 1A CTLE candidate evaluation and coarse-to-fine search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .adapt import decision_delay, lms_ffe_dfe
from .channel import add_delayed_echo, lossy_channel_impulse, ui_pulse_response
from .ctle_cascade import (
    ThreeStageCtle,
    apply_ctle_cascade,
    cascade_noise_shaping_taps,
    center_ctle_candidate,
    three_stage_ctle_catalog,
)
from .equalizers import ffe_output
from .eye import HistogramLtp, electrical_eye_snr_db, histogram_ltp, soft_level_stats
from .link import LinkConfig, LinkResult, simulate_prbs_link
from .signal import symbols_to_levels


@dataclass(frozen=True)
class EchoImpairment:
    rho: float
    delay_ui: int

    def __post_init__(self) -> None:
        if not np.isfinite(self.rho) or abs(self.rho) > 0.1 or self.rho == 0:
            raise ValueError("benchmark echo rho must be non-zero and within +/-0.10")
        if (
            isinstance(self.delay_ui, bool)
            or not isinstance(self.delay_ui, (int, np.integer))
            or self.delay_ui not in (2, 5)
        ):
            raise ValueError("benchmark echo delay_ui must be 2 or 5")


@dataclass(frozen=True)
class AggressorImpairment:
    coupling_taps: tuple[float, ...] = (0.08, 0.04)

    def __post_init__(self) -> None:
        taps = np.asarray(self.coupling_taps, dtype=float)
        if taps.ndim != 1 or taps.size == 0 or not np.isfinite(taps).all():
            raise ValueError("aggressor coupling_taps must be a non-empty finite sequence")
        if not np.any(taps):
            raise ValueError("aggressor coupling_taps must contain a non-zero tap")
        object.__setattr__(self, "coupling_taps", tuple(float(tap) for tap in taps))


@dataclass(frozen=True)
class CtleScenario:
    loss_db: float
    skin_fraction: float
    noise_sigma: float
    seed: int
    echo: EchoImpairment | None = None
    aggressor: AggressorImpairment | None = None

    def __post_init__(self) -> None:
        values = (self.loss_db, self.skin_fraction, self.noise_sigma)
        if not np.isfinite(values).all():
            raise ValueError("scenario values must be finite")
        if self.loss_db < 0:
            raise ValueError("loss_db must be non-negative")
        if not 0 <= self.skin_fraction <= 1:
            raise ValueError("skin_fraction must be between 0 and 1")
        if self.noise_sigma < 0:
            raise ValueError("noise_sigma must be non-negative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.echo is not None and not isinstance(self.echo, EchoImpairment):
            raise ValueError("echo must be an EchoImpairment")
        if self.aggressor is not None and not isinstance(self.aggressor, AggressorImpairment):
            raise ValueError("aggressor must be an AggressorImpairment")


@dataclass(frozen=True)
class CtleBenchmarkConfig:
    samples_per_ui: int = 16
    channel_fft_size: int = 4096
    reference_symbols: int = 4096
    adaptation_symbols: int = 50_000
    measurement_symbols: int = 50_000
    pulse_pre: int = 4
    pulse_post: int = 40
    ffe_pre: int = 3
    ffe_post: int = 12
    nlms_mu: float = 0.01
    noise_taps: int = 96
    noise_fft_size: int = 2048

    def __post_init__(self) -> None:
        positive = (
            self.samples_per_ui,
            self.channel_fft_size,
            self.reference_symbols,
            self.adaptation_symbols,
            self.measurement_symbols,
            self.noise_taps,
            self.noise_fft_size,
        )
        if any(value < 1 for value in positive):
            raise ValueError("sample counts and tap counts must be positive")
        if self.channel_fft_size < 4 or self.noise_fft_size < 4:
            raise ValueError("FFT sizes must be at least 4")
        if self.channel_fft_size % 2 or self.noise_fft_size % 2:
            raise ValueError("FFT sizes must be even")
        if self.noise_taps > self.noise_fft_size:
            raise ValueError("noise_taps must not exceed noise_fft_size")
        if self.pulse_pre < 0 or self.pulse_post < 0:
            raise ValueError("pulse window sizes must be non-negative")
        if self.ffe_pre < 0 or self.ffe_post < 0:
            raise ValueError("FFE tap counts must be non-negative")
        if not 0 < self.nlms_mu < 2:
            raise ValueError("nlms_mu must satisfy 0 < nlms_mu < 2")


@dataclass(frozen=True)
class ReferenceFeatures:
    pulse_estimate: tuple[float, ...]
    fit_residual_rms: float

    def as_array(self) -> np.ndarray:
        return np.asarray((*self.pulse_estimate, self.fit_residual_rms), dtype=float)


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: str
    per_eye_snr_db: tuple[float, float, float]
    minimum_eye_snr_db: float
    training_mse: float
    valid: bool = True
    invalid_reason: str | None = None
    ltp: HistogramLtp | None = None


@dataclass(frozen=True)
class SeedStreamMetadata:
    name: str
    seed_words: tuple[int, ...]
    entropy_words: tuple[int, ...]
    spawn_key: tuple[int, ...]
    pool_size: int


@dataclass(frozen=True)
class CoarseToFineResult:
    best: CandidateEvaluation
    evaluations: tuple[CandidateEvaluation, ...]
    coarse_evaluations: int


@dataclass(frozen=True)
class _PreparedScenario:
    _scenario: CtleScenario = field(repr=False)
    _channel_impulse: np.ndarray = field(repr=False)
    features: ReferenceFeatures
    _adaptation_symbols: np.ndarray = field(repr=False)
    _adaptation_noise: np.ndarray = field(repr=False)
    _adaptation_aggressor: np.ndarray | None = field(repr=False)
    _measurement_symbols: np.ndarray = field(repr=False)
    _measurement_noise: np.ndarray = field(repr=False)
    _measurement_aggressor: np.ndarray | None = field(repr=False)
    seed_streams: tuple[SeedStreamMetadata, ...]


def estimate_reference_features(
    symbols: np.ndarray,
    received: np.ndarray,
    cursor: int,
    n_pre: int = 3,
    n_post: int = 12,
) -> ReferenceFeatures:
    """Estimate a symbol-spaced pulse and fit residual from known PAM4 symbols."""
    symbol_indices = np.asarray(symbols)
    received = np.asarray(received, dtype=float)
    n_taps = n_pre + 1 + n_post
    if symbol_indices.ndim != 1 or received.ndim != 1:
        raise ValueError("symbols and received samples must be 1-D")
    if symbol_indices.size != received.size:
        raise ValueError("symbols and received samples must have equal lengths")
    if not np.isfinite(received).all():
        raise ValueError("received samples must be finite")
    if n_pre < 0 or n_post < 0 or cursor < n_pre:
        raise ValueError("cursor must be at least n_pre and tap counts non-negative")

    levels = symbols_to_levels(symbol_indices).astype(float)
    first_symbol = n_post
    stop_symbol = min(levels.size - n_pre, received.size - cursor)
    if stop_symbol - first_symbol < n_taps:
        raise ValueError("not enough samples to estimate the pulse response")

    centers = np.arange(first_symbol, stop_symbol)
    design = np.column_stack([levels[centers + n_pre - tap] for tap in range(n_taps)])
    observed = received[centers + cursor]
    estimate, *_ = np.linalg.lstsq(design, observed, rcond=None)
    residual_rms = float(np.sqrt(np.mean((observed - design @ estimate) ** 2)))
    return ReferenceFeatures(tuple(float(value) for value in estimate), residual_rms)


def _received_samples(
    levels: np.ndarray,
    white_noise: np.ndarray,
    pulse: np.ndarray,
    noise_taps: np.ndarray,
    interference: np.ndarray | None = None,
) -> np.ndarray:
    n_samples = levels.size
    signal_samples = np.convolve(levels, pulse)[:n_samples]
    shaped_noise = np.convolve(white_noise, noise_taps)
    noise_start = noise_taps.size - 1
    received = signal_samples + shaped_noise[noise_start : noise_start + n_samples]
    if interference is not None:
        received += interference
    return received


def _aggressor_waveform(
    symbols: np.ndarray,
    impairment: AggressorImpairment | None,
) -> np.ndarray | None:
    if impairment is None:
        return None
    levels = symbols_to_levels(symbols).astype(float)
    return np.convolve(levels, np.asarray(impairment.coupling_taps, dtype=float))[: symbols.size]


class CtleCandidateEvaluator:
    """Keep simulated truth inside the evaluator and share streams across candidates."""

    def __init__(self, config: CtleBenchmarkConfig = CtleBenchmarkConfig()) -> None:
        self.config = config

    def prepare(self, scenario: CtleScenario) -> _PreparedScenario:
        config = self.config
        seed_entropy = (
            scenario.seed,
            round(scenario.loss_db * 1000),
            round(scenario.skin_fraction * 1000),
            round(scenario.noise_sigma * 10_000),
        )
        seed_sequence = np.random.SeedSequence(seed_entropy)
        stream_names = (
            "reference_symbols",
            "reference_noise",
            "adaptation_symbols",
            "adaptation_noise",
            "measurement_symbols",
            "measurement_noise",
            "reference_aggressor_symbols",
            "adaptation_aggressor_symbols",
            "measurement_aggressor_symbols",
        )
        child_seeds = seed_sequence.spawn(len(stream_names))
        rngs = [np.random.default_rng(child) for child in child_seeds]
        seed_streams = tuple(
            SeedStreamMetadata(
                name,
                tuple(int(word) for word in child.generate_state(4)),
                seed_entropy,
                tuple(int(word) for word in child.spawn_key),
                child.pool_size,
            )
            for name, child in zip(stream_names, child_seeds)
        )
        reference_symbols = rngs[0].integers(0, 4, config.reference_symbols)
        reference_noise = rngs[1].normal(
            0.0, scenario.noise_sigma, config.reference_symbols + config.noise_taps - 1
        )
        adaptation_symbols = rngs[2].integers(0, 4, config.adaptation_symbols)
        adaptation_noise = rngs[3].normal(
            0.0, scenario.noise_sigma, config.adaptation_symbols + config.noise_taps - 1
        )
        measurement_symbols = rngs[4].integers(0, 4, config.measurement_symbols)
        measurement_noise = rngs[5].normal(
            0.0, scenario.noise_sigma, config.measurement_symbols + config.noise_taps - 1
        )
        reference_aggressor_symbols = rngs[6].integers(0, 4, config.reference_symbols)
        adaptation_aggressor_symbols = rngs[7].integers(0, 4, config.adaptation_symbols)
        measurement_aggressor_symbols = rngs[8].integers(0, 4, config.measurement_symbols)

        channel = lossy_channel_impulse(
            scenario.loss_db,
            config.samples_per_ui,
            config.channel_fft_size,
            scenario.skin_fraction,
        )
        if scenario.echo is not None:
            channel = add_delayed_echo(
                channel,
                scenario.echo.rho,
                scenario.echo.delay_ui,
                config.samples_per_ui,
            )
        reference_aggressor = _aggressor_waveform(
            reference_aggressor_symbols, scenario.aggressor
        )
        adaptation_aggressor = _aggressor_waveform(
            adaptation_aggressor_symbols, scenario.aggressor
        )
        measurement_aggressor = _aggressor_waveform(
            measurement_aggressor_symbols, scenario.aggressor
        )
        reference_candidate = center_ctle_candidate()
        reference_pulse, cursor = self._candidate_pulse(channel, reference_candidate)
        reference_noise_taps = self._noise_taps(reference_candidate)
        reference_rx = _received_samples(
            symbols_to_levels(reference_symbols).astype(float),
            reference_noise,
            reference_pulse,
            reference_noise_taps,
            reference_aggressor,
        )
        features = estimate_reference_features(reference_symbols, reference_rx, cursor)

        return _PreparedScenario(
            _scenario=scenario,
            _channel_impulse=channel,
            features=features,
            _adaptation_symbols=adaptation_symbols,
            _adaptation_noise=adaptation_noise,
            _adaptation_aggressor=adaptation_aggressor,
            _measurement_symbols=measurement_symbols,
            _measurement_noise=measurement_noise,
            _measurement_aggressor=measurement_aggressor,
            seed_streams=seed_streams,
        )

    def evaluate(
        self,
        prepared: _PreparedScenario,
        candidate: ThreeStageCtle,
    ) -> CandidateEvaluation:
        config = self.config
        pulse, cursor = self._candidate_pulse(prepared._channel_impulse, candidate)
        noise_taps = self._noise_taps(candidate)
        adaptation_levels = symbols_to_levels(prepared._adaptation_symbols).astype(float)
        adaptation_rx = _received_samples(
            adaptation_levels,
            prepared._adaptation_noise,
            pulse,
            noise_taps,
            prepared._adaptation_aggressor,
        )
        trained = lms_ffe_dfe(
            adaptation_rx,
            adaptation_levels,
            config.ffe_pre,
            config.ffe_post,
            cursor,
            mu=config.nlms_mu,
        )

        measurement_levels = symbols_to_levels(prepared._measurement_symbols).astype(float)
        measurement_rx = _received_samples(
            measurement_levels,
            prepared._measurement_noise,
            pulse,
            noise_taps,
            prepared._measurement_aggressor,
        )
        equalized = ffe_output(measurement_rx, trained.ffe)
        delay = decision_delay(cursor, config.ffe_pre)
        settle = max(pulse.size + trained.ffe.size, config.noise_taps)
        soft = equalized[delay + settle :]
        symbols = prepared._measurement_symbols[settle : settle + soft.size]
        tail_count = max(1, trained.squared_error.size // 10)
        training_mse = float(np.mean(trained.squared_error[-tail_count:]))

        invalid_reason = None
        if not np.isfinite(soft).all():
            invalid_reason = "measurement samples are not finite"
        else:
            counts = np.bincount(symbols, minlength=4)[:4]
            if np.any(counts < 2):
                invalid_reason = "measurement has fewer than two samples for a PAM4 level"
        ltp = histogram_ltp(soft)

        if invalid_reason is not None:
            return CandidateEvaluation(
                candidate_id=candidate.candidate_id,
                per_eye_snr_db=(float("nan"),) * 3,
                minimum_eye_snr_db=float("-inf"),
                training_mse=training_mse,
                valid=False,
                invalid_reason=invalid_reason,
                ltp=ltp,
            )

        means, stds = soft_level_stats(soft, symbols)
        if np.any(np.diff(means) <= 0):
            return CandidateEvaluation(
                candidate_id=candidate.candidate_id,
                per_eye_snr_db=(float("nan"),) * 3,
                minimum_eye_snr_db=float("-inf"),
                training_mse=training_mse,
                valid=False,
                invalid_reason="PAM4 level means are not strictly increasing",
                ltp=ltp,
            )
        eye_snr = electrical_eye_snr_db(means, stds)

        return CandidateEvaluation(
            candidate_id=candidate.candidate_id,
            per_eye_snr_db=tuple(float(value) for value in eye_snr),
            minimum_eye_snr_db=float(np.min(eye_snr)),
            training_mse=training_mse,
            ltp=ltp,
        )

    def verify_prbs(
        self,
        prepared: _PreparedScenario,
        candidate: ThreeStageCtle,
        n_bits: int = 1_048_576,
        order: int = 31,
        train_seed: int = 1,
        test_seed: int = 2,
        warmup_symbols: int = 128,
    ) -> LinkResult:
        """Run independent PRBS BERT validation; this result is not for selection."""
        if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)):
            raise ValueError("n_bits must be an even positive integer")
        if n_bits < 2 or n_bits % 2:
            raise ValueError("n_bits must be an even positive integer for PAM4")

        scenario = prepared._scenario
        pulse, cursor = self._candidate_pulse(prepared._channel_impulse, candidate)
        noise_taps = self._noise_taps(candidate) * scenario.noise_sigma
        noise_seed = int(
            np.random.SeedSequence([scenario.seed, 0xB37]).generate_state(1)[0]
        )
        aggressor_seed = int(
            np.random.SeedSequence([scenario.seed, 0xA991]).generate_state(1)[0]
        )
        config = LinkConfig(
            pulse=pulse,
            cursor=cursor,
            noise_sigma=1.0,
            n_train=self.config.adaptation_symbols,
            n_test=n_bits // 2,
            ffe_pre=self.config.ffe_pre,
            ffe_post=self.config.ffe_post,
            mu=self.config.nlms_mu,
            seed=noise_seed,
            noise_taps=tuple(float(tap) for tap in noise_taps),
            aggressor_coupling=(
                None
                if scenario.aggressor is None
                else scenario.aggressor.coupling_taps
            ),
            aggressor_seed=aggressor_seed,
        )
        return simulate_prbs_link(
            config,
            order=order,
            train_seed=train_seed,
            test_seed=test_seed,
            warmup_symbols=warmup_symbols,
        )

    def _candidate_pulse(
        self,
        channel_impulse: np.ndarray,
        candidate: ThreeStageCtle,
    ) -> tuple[np.ndarray, int]:
        receiver_impulse = apply_ctle_cascade(
            channel_impulse, candidate, self.config.samples_per_ui
        )
        return ui_pulse_response(
            receiver_impulse,
            self.config.samples_per_ui,
            self.config.pulse_pre,
            self.config.pulse_post,
            normalize=False,
        )

    def _noise_taps(self, candidate: ThreeStageCtle) -> np.ndarray:
        return cascade_noise_shaping_taps(
            candidate,
            self.config.samples_per_ui,
            self.config.noise_taps,
            self.config.noise_fft_size,
        )


def coarse_to_fine_search(
    evaluate: Callable[[ThreeStageCtle], CandidateEvaluation],
    catalog: tuple[ThreeStageCtle, ...] | None = None,
) -> CoarseToFineResult:
    """Run the benchmark's 27-point coarse grid and one local refinement pass."""
    candidates = three_stage_ctle_catalog() if catalog is None else catalog
    if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
        raise ValueError("candidate IDs must be unique")

    coarse_indices = (0, 2, 4)
    coarse = [
        candidate
        for candidate in candidates
        if candidate.low.index in coarse_indices
        and candidate.mid.index in coarse_indices
        and candidate.high.index in coarse_indices
    ]
    if len(coarse) != 27:
        raise ValueError("catalog must contain all 27 coarse-grid candidates")

    results: dict[str, CandidateEvaluation] = {}
    for candidate in sorted(coarse, key=lambda item: item.candidate_id):
        result = evaluate(candidate)
        if result.candidate_id != candidate.candidate_id:
            raise ValueError("evaluation result candidate ID does not match input")
        results[candidate.candidate_id] = result

    coarse_valid = [result for result in results.values() if result.valid]
    if not coarse_valid:
        raise ValueError("coarse search produced no valid candidate evaluations")
    coarse_best = min(
        coarse_valid,
        key=lambda result: (-result.minimum_eye_snr_db, result.candidate_id),
    )
    coarse_best_candidate = next(
        candidate for candidate in coarse if candidate.candidate_id == coarse_best.candidate_id
    )
    low_best = coarse_best_candidate.low.index
    mid_best = coarse_best_candidate.mid.index
    high_best = coarse_best_candidate.high.index
    fine = [
        candidate
        for candidate in candidates
        if max(
            abs(candidate.low.index - low_best),
            abs(candidate.mid.index - mid_best),
            abs(candidate.high.index - high_best),
        )
        <= 1
    ]
    for candidate in sorted(fine, key=lambda item: item.candidate_id):
        if candidate.candidate_id not in results:
            result = evaluate(candidate)
            if result.candidate_id != candidate.candidate_id:
                raise ValueError("evaluation result candidate ID does not match input")
            results[candidate.candidate_id] = result

    evaluations = tuple(results[key] for key in sorted(results))
    valid_evaluations = [result for result in evaluations if result.valid]
    best = min(
        valid_evaluations,
        key=lambda result: (-result.minimum_eye_snr_db, result.candidate_id),
    )
    return CoarseToFineResult(best, evaluations, len(coarse))
