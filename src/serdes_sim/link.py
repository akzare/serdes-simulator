"""End-to-end symbol-spaced PAM4 link simulation with adaptive equalization.

Training and test data are generated separately (different random bits and noise),
so the reported BER is measured on data the equalizer never trained on.

Receiver options (one of):
* FFE only (dfe_taps = 0, mlse_memory = 0)
* FFE + DFE (dfe_taps > 0)
* FFE + MLSE (mlse_memory > 0): the FFE shapes the response, then a Viterbi detector
  removes the remaining ISI. The detector's response is either the partial-response
  `target` you pass or, if none is given, the residual response estimated from
  training data.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .adapt import decision_delay, estimate_scale, lms_ffe_dfe, ls_ffe_dfe
from .equalizers import decision_feedback, ffe_output
from .fixed_point import quantize
from .metrics import ber_confidence_interval, count_bit_errors, error_run_lengths
from .mlse import estimate_response, mlse_pam4
from .prbs import prbs_bits
from .signal import bits_to_symbols, symbols_to_levels


@dataclass(frozen=True)
class LinkConfig:
    """Link options, including optional known-aligned PRBS and reduced aggressor profiles."""

    pulse: np.ndarray  # symbol-spaced pulse response (include TX FIR and CTLE)
    cursor: int  # index of the main cursor in pulse
    noise_sigma: float  # AWGN standard deviation, in PAM4 level units (levels are +/-1, +/-3)
    n_train: int = 50_000
    n_test: int = 200_000
    ffe_pre: int = 3
    ffe_post: int = 12
    dfe_taps: int = 0
    mu: float = 0.01
    seed: int = 1
    adaptation: str = "nlms"  # "nlms" or "ls" (block least squares)
    tap_bits: int | None = None  # quantize trained taps to this many bits (None = float)
    tap_full_scale: float = 4.0  # quantizer range is [-full_scale, full_scale)
    mlse_memory: int = 0  # > 0 selects the FFE + MLSE receiver
    target: tuple | None = None  # partial-response target [1, g1, ...] for FFE + MLSE
    noise_taps: tuple | None = None  # optional symbol-spaced FIR coloring the noise (see ctle.noise_shaping_taps)
    prbs_order: int | None = None  # None uses random bits; otherwise uses the PRBS source
    prbs_train_seed: int = 1
    prbs_test_seed: int = 2
    warmup_symbols: int = 0
    aggressor_coupling: tuple[float, ...] | None = None  # symbol-rate FIR for an independent PAM4 lane
    aggressor_seed: int = 3


@dataclass(frozen=True)
class LinkResult:
    ber: float
    bit_errors: int
    n_bits: int
    ci: tuple[float, float]  # 95% interval (assumes independent errors; optimistic with bursts)
    ffe: np.ndarray
    fb: np.ndarray
    squared_error: np.ndarray
    soft: np.ndarray  # equalizer outputs on the evaluated test span
    tx_symbols: np.ndarray  # symbols aligned with `soft`
    delay: int
    scale: float  # slicer scale estimated on the training data
    decided: np.ndarray | None = None  # decided symbols aligned with tx_symbols
    mlse_response: np.ndarray | None = None  # response used by the MLSE detector
    prbs_order: int | None = None
    prbs_train_seed: int | None = None
    prbs_test_seed: int | None = None
    warmup_symbols: int = 0
    symbol_error_runs: tuple[int, ...] = ()


def received_samples(levels, pulse, sigma, rng, noise_taps=None, interference=None):
    """Apply the pulse, optional colored AWGN, and symbol-rate interference."""
    levels = np.asarray(levels, dtype=float)
    rx = np.convolve(levels, pulse)[: levels.size]
    if sigma > 0:
        white = rng.normal(0.0, sigma, rx.size)
        if noise_taps is not None:
            white = np.convolve(white, np.asarray(noise_taps, dtype=float))[: rx.size]
        rx += white
    if interference is not None:
        interference = np.asarray(interference, dtype=float)
        if interference.shape != rx.shape or not np.isfinite(interference).all():
            raise ValueError("interference must be finite and match the received-sample shape")
        rx += interference
    return rx


def _aggressor_waveform(
    n_symbols: int,
    coupling: tuple[float, ...] | None,
    rng: np.random.Generator,
) -> np.ndarray | None:
    if coupling is None:
        return None
    aggressor_symbols = rng.integers(0, 4, n_symbols)
    aggressor_levels = symbols_to_levels(aggressor_symbols).astype(float)
    return np.convolve(aggressor_levels, np.asarray(coupling, dtype=float))[:n_symbols]


def simulate_link(cfg: LinkConfig) -> LinkResult:
    if cfg.noise_sigma < 0:
        raise ValueError("noise_sigma must be non-negative")
    for name, value in (("n_train", cfg.n_train), ("n_test", cfg.n_test)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (
        isinstance(cfg.warmup_symbols, bool)
        or not isinstance(cfg.warmup_symbols, (int, np.integer))
        or cfg.warmup_symbols < 0
    ):
        raise ValueError("warmup_symbols must be a non-negative integer")
    if cfg.prbs_order is None and cfg.warmup_symbols:
        raise ValueError("warmup_symbols is only supported for PRBS patterns")
    if cfg.aggressor_coupling is not None:
        coupling = np.asarray(cfg.aggressor_coupling, dtype=float)
        if coupling.ndim != 1 or coupling.size == 0 or not np.isfinite(coupling).all():
            raise ValueError("aggressor_coupling must be a non-empty finite 1-D sequence")
        if not np.any(coupling):
            raise ValueError("aggressor_coupling must contain a non-zero tap")
        if isinstance(cfg.aggressor_seed, bool) or not isinstance(cfg.aggressor_seed, (int, np.integer)) or cfg.aggressor_seed < 0:
            raise ValueError("aggressor_seed must be a non-negative integer")
    if cfg.adaptation not in ("nlms", "ls"):
        raise ValueError('adaptation must be "nlms" or "ls"')
    if cfg.mlse_memory < 0:
        raise ValueError("mlse_memory must be non-negative")
    if cfg.mlse_memory and cfg.dfe_taps:
        raise ValueError("choose either a DFE or an MLSE detector, not both")
    if cfg.target is not None:
        if not cfg.mlse_memory:
            raise ValueError("target requires mlse_memory > 0")
        if len(cfg.target) != cfg.mlse_memory + 1:
            raise ValueError("target must have mlse_memory + 1 entries")
    pulse = np.asarray(cfg.pulse, dtype=float)
    rng = np.random.default_rng(cfg.seed)

    if cfg.prbs_order is None:
        train_sym = bits_to_symbols(rng.integers(0, 2, 2 * cfg.n_train))
    else:
        if cfg.prbs_train_seed == cfg.prbs_test_seed:
            raise ValueError("PRBS training and test seeds must differ")
        train_sym = bits_to_symbols(
            prbs_bits(cfg.prbs_order, n_bits=2 * cfg.n_train, seed=cfg.prbs_train_seed)
        )
    train_lv = symbols_to_levels(train_sym).astype(float)
    aggressor_rngs = [
        np.random.default_rng(child)
        for child in np.random.SeedSequence(cfg.aggressor_seed).spawn(2)
    ]
    train_interference = _aggressor_waveform(
        train_sym.size, cfg.aggressor_coupling, aggressor_rngs[0]
    )
    rx_train = received_samples(
        train_lv, pulse, cfg.noise_sigma, rng, cfg.noise_taps, train_interference
    )
    target = None if cfg.target is None else np.asarray(cfg.target, dtype=float)
    if cfg.adaptation == "nlms":
        trained = lms_ffe_dfe(rx_train, train_lv, cfg.ffe_pre, cfg.ffe_post, cfg.cursor, cfg.dfe_taps, cfg.mu, target=target)
    else:
        trained = ls_ffe_dfe(
            rx_train, train_lv, cfg.ffe_pre, cfg.ffe_post, cfg.cursor, cfg.dfe_taps, target=target, skip=cfg.n_train // 10
        )
    ffe, fb = trained.ffe, trained.fb
    if cfg.tap_bits is not None:
        ffe = quantize(ffe, cfg.tap_bits, cfg.tap_full_scale)
        fb = quantize(fb, cfg.tap_bits, cfg.tap_full_scale)

    delay = decision_delay(cfg.cursor, cfg.ffe_pre)
    settle = pulse.size + ffe.size + fb.size + cfg.n_train // 10
    scale = estimate_scale(rx_train, train_lv, ffe, fb, cfg.cursor, cfg.ffe_pre, skip=settle) if target is None else 1.0

    mlse_response = None
    if cfg.mlse_memory:
        if target is not None:
            mlse_response = target
        else:
            y_train = ffe_output(rx_train, ffe)[delay:]
            mlse_response = estimate_response(y_train, train_lv, cfg.mlse_memory, skip=settle)

    if cfg.prbs_order is None:
        test_sym = bits_to_symbols(rng.integers(0, 2, 2 * cfg.n_test))
    else:
        generated_test_symbols = cfg.n_test + cfg.warmup_symbols + delay + pulse.size + ffe.size + fb.size
        test_sym = bits_to_symbols(
            prbs_bits(
                cfg.prbs_order,
                n_bits=2 * generated_test_symbols,
                seed=cfg.prbs_test_seed,
            )
        )
    test_lv = symbols_to_levels(test_sym).astype(float)
    test_interference = _aggressor_waveform(
        test_sym.size, cfg.aggressor_coupling, aggressor_rngs[1]
    )
    rx_test = received_samples(
        test_lv, pulse, cfg.noise_sigma, rng, cfg.noise_taps, test_interference
    )
    y_ffe = ffe_output(rx_test, ffe)

    if cfg.mlse_memory:
        soft_all = y_ffe[delay:]
        decided_all = mlse_pam4(soft_all, mlse_response)
    else:
        decided, soft = decision_feedback(y_ffe, fb, scale)
        soft_all, decided_all = soft[delay:], decided[delay:]

    n_aligned = soft_all.size  # symbols m = 0 .. n_aligned - 1 are observable
    m0 = min(pulse.size + ffe.size + fb.size, n_aligned - 1)
    first_checked_symbol = m0 + cfg.warmup_symbols
    tx_aligned = test_sym[first_checked_symbol:n_aligned]
    dec_aligned = decided_all[first_checked_symbol:n_aligned]
    errors = count_bit_errors(tx_aligned, dec_aligned)
    n_bits = 2 * tx_aligned.size
    return LinkResult(
        ber=errors / n_bits,
        bit_errors=errors,
        n_bits=n_bits,
        ci=ber_confidence_interval(errors, n_bits),
        ffe=ffe,
        fb=fb,
        squared_error=trained.squared_error,
        soft=soft_all[m0:n_aligned],
        tx_symbols=tx_aligned,
        delay=delay,
        scale=scale,
        decided=dec_aligned,
        mlse_response=mlse_response,
        prbs_order=cfg.prbs_order,
        prbs_train_seed=cfg.prbs_train_seed if cfg.prbs_order is not None else None,
        prbs_test_seed=cfg.prbs_test_seed if cfg.prbs_order is not None else None,
        warmup_symbols=cfg.warmup_symbols,
        symbol_error_runs=tuple(int(length) for length in error_run_lengths(tx_aligned, dec_aligned)),
    )


def simulate_prbs_link(
    cfg: LinkConfig,
    order: int = 31,
    train_seed: int = 1,
    test_seed: int = 2,
    warmup_symbols: int = 128,
) -> LinkResult:
    """Run the link with known-aligned PRBS training and held-out BERT symbols."""
    prbs_cfg = replace(
        cfg,
        prbs_order=order,
        prbs_train_seed=train_seed,
        prbs_test_seed=test_seed,
        warmup_symbols=warmup_symbols,
    )
    return simulate_link(prbs_cfg)
