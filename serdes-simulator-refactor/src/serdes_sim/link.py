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

from dataclasses import dataclass

import numpy as np

from .adapt import decision_delay, estimate_scale, lms_ffe_dfe, ls_ffe_dfe
from .equalizers import decision_feedback, ffe_output
from .fixed_point import quantize
from .metrics import ber_confidence_interval, count_bit_errors
from .mlse import estimate_response, mlse_pam4
from .signal import bits_to_symbols, symbols_to_levels


@dataclass(frozen=True)
class LinkConfig:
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


def received_samples(levels, pulse, sigma, rng, noise_taps=None):
    """Symbol-spaced received samples: levels through the pulse response plus (optionally colored) AWGN."""
    levels = np.asarray(levels, dtype=float)
    rx = np.convolve(levels, pulse)[: levels.size]
    if sigma <= 0:
        return rx
    white = rng.normal(0.0, sigma, rx.size)
    if noise_taps is not None:
        white = np.convolve(white, np.asarray(noise_taps, dtype=float))[: rx.size]
    return rx + white


def simulate_link(cfg: LinkConfig) -> LinkResult:
    if cfg.noise_sigma < 0:
        raise ValueError("noise_sigma must be non-negative")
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

    train_sym = bits_to_symbols(rng.integers(0, 2, 2 * cfg.n_train))
    train_lv = symbols_to_levels(train_sym).astype(float)
    rx_train = received_samples(train_lv, pulse, cfg.noise_sigma, rng, cfg.noise_taps)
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

    test_sym = bits_to_symbols(rng.integers(0, 2, 2 * cfg.n_test))
    test_lv = symbols_to_levels(test_sym).astype(float)
    rx_test = received_samples(test_lv, pulse, cfg.noise_sigma, rng, cfg.noise_taps)
    y_ffe = ffe_output(rx_test, ffe)

    if cfg.mlse_memory:
        soft_all = y_ffe[delay:]
        decided_all = mlse_pam4(soft_all, mlse_response)
    else:
        decided, soft = decision_feedback(y_ffe, fb, scale)
        soft_all, decided_all = soft[delay:], decided[delay:]

    n_aligned = soft_all.size  # symbols m = 0 .. n_aligned - 1 are observable
    m0 = min(pulse.size + ffe.size + fb.size, n_aligned - 1)
    tx_aligned = test_sym[m0:n_aligned]
    dec_aligned = decided_all[m0:n_aligned]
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
    )
