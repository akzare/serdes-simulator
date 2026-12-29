"""FFE followed by an MLSE detector (the "LMS + MLSE hybrid"), with explicit alignment.

An FFE trained by LMS or least squares shapes the received waveform; a Viterbi detector
then removes the ISI that remains. The detector must be given the response that the
*FFE output* has, not the raw channel's:

* ``response="estimate"``: fitted by least squares from the FFE output on the training data
  (no knowledge of the channel needed).
* ``response="cascade"``: the true channel convolved with the trained FFE, post-cursor part.
* ``response="target"``: a chosen partial-response target the FFE is trained towards.
* ``response="channel"``: the raw channel taps, applied to the FFE output. This is a
  *mismatch* (the FFE has already changed the response); it is kept for comparison with
  the original notebook, which did exactly this.

Conventions are those of ``serdes_sim.adapt``: rx[n] = sum_j pulse[j] * a[n - j] + noise, the
main cursor of symbol m is at sample m + cursor, the FFE has n_pre precursor taps, and the
output y[n] estimates a[n - (cursor + n_pre)]. Training uses only the first ``train_symbols``
samples; every reported error count is measured on symbols *after* them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adapt import decision_delay, lms_ffe_dfe, ls_ffe_dfe
from .equalizers import ffe_output, slice_pam4
from .metrics import ber_confidence_interval, count_bit_errors
from .mlse import estimate_response, mlse_pam4
from .signal import levels_to_symbols

# The four ways to choose the response that the Viterbi detector assumes (see the module docstring).
RESPONSES = ("estimate", "cascade", "target", "channel")


@dataclass(frozen=True)
class HybridResult:
    ffe: np.ndarray  # trained FFE taps ([1.0] when the FFE is skipped)
    response: np.ndarray  # response given to the MLSE detector
    delay: int  # decision delay in symbols
    scale: float  # gain of the FFE output measured on the training data (used by the slicer)
    train_end: int  # first scored symbol
    soft: np.ndarray  # FFE output aligned to the scored symbols
    tx_symbols: np.ndarray  # transmitted symbols over the scored span
    slicer_decisions: np.ndarray  # plain slicer after the FFE
    mlse_decisions: np.ndarray  # Viterbi detector after the FFE
    ber_slicer: float  # bit error ratio of the slicer on the scored symbols
    ber_mlse: float  # bit error ratio of the Viterbi detector on the scored symbols
    ci_slicer: tuple  # confidence interval of ber_slicer
    ci_mlse: tuple  # confidence interval of ber_mlse


def lms_mlse_hybrid(
    rx,
    tx_levels,
    cursor: int,
    n_pre: int = 2,
    n_post: int = 4,
    memory: int = 2,
    train_symbols: int | None = None,
    adaptation: str = "ls",
    mu: float = 0.01,
    response: str = "estimate",
    channel=None,
    target=None,
    use_ffe: bool = True,
) -> HybridResult:
    """Train an FFE on the first symbols, then detect the rest with a slicer and with an MLSE.

    rx: received symbol-spaced samples; tx_levels: transmitted levels (-3, -1, +1, +3), same
    length or longer. channel: the true symbol-spaced pulse response (required for
    response="cascade" or "channel"). target: partial-response target [1, g1, ...] (required for
    response="target"; the FFE is trained towards it). use_ffe=False skips the FFE and runs the
    detector on rx directly with decision delay 0: the response then starts at the channel's
    *first* tap, so a precursor tap is part of the model (its symbol is resolved by the Viterbi
    traceback). With response="channel" and memory = len(channel) - 1 this is the
    maximum-likelihood receiver for a known channel in white Gaussian noise.
    """
    rx = np.asarray(rx, dtype=float)
    lv = np.asarray(tx_levels, dtype=float)
    # Use only the span where both the received samples and the transmitted levels exist.
    n = min(rx.size, lv.size)
    rx, lv = rx[:n], lv[:n]
    # Reject unknown options and missing inputs early, with clear messages.
    if response not in RESPONSES:
        raise ValueError(f"response must be one of {RESPONSES}")
    if adaptation not in ("nlms", "ls"):
        raise ValueError('adaptation must be "nlms" or "ls"')
    if response in ("cascade", "channel") and channel is None:
        raise ValueError(f'response="{response}" needs the channel pulse response')
    if response == "target" and target is None:
        raise ValueError('response="target" needs a target')
    if target is not None and response != "target":
        raise ValueError('target is only used with response="target"')
    if memory < 0:
        raise ValueError("memory must be non-negative")
    # Number of FFE taps (one pass-through tap when the FFE is skipped).
    n_ffe = n_pre + 1 + n_post if use_ffe else 1
    # Training span: the first quarter of the samples unless given.
    train_end = train_symbols if train_symbols is not None else n // 4
    # Training needs several samples per unknown; scoring needs some symbols after training.
    if train_end < 4 * (n_ffe + memory + 1) or train_end >= n - 10:
        raise ValueError("train_symbols must leave enough samples for training and for scoring")

    if use_ffe:
        # Optional partial-response target the FFE is trained towards.
        tgt = None if target is None else np.asarray(target, dtype=float)
        # Train the FFE on the training span only (least squares or NLMS).
        if adaptation == "ls":
            trained = ls_ffe_dfe(rx[:train_end], lv[:train_end], n_pre, n_post, cursor, target=tgt, skip=n_ffe + memory)
        else:
            trained = lms_ffe_dfe(rx[:train_end], lv[:train_end], n_pre, n_post, cursor, mu=mu, target=tgt)
        ffe = trained.ffe
        # y[n] estimates a[n - delay].
        delay = decision_delay(cursor, n_pre)
        # Filter the whole received sequence with the trained taps.
        y = ffe_output(rx, ffe)
        # Index of the main cursor in the combined channel + FFE response.
        main = cursor + n_pre
    else:
        # No FFE: a single unit tap passes rx through unchanged.
        ffe = np.array([1.0])
        delay = 0  # the detector's g[0] is the channel's first tap (a precursor, if any)
        y = rx
        main = 0
    # Align: soft[m] belongs to transmitted symbol m.
    soft = y[delay:]
    n_obs = soft.size
    tx_lv = lv[:n_obs]
    # Training symbols that remain after the alignment shift.
    train_span = max(train_end - delay, 0)

    # Response that the Viterbi detector assumes (memory + 1 taps, main cursor first).
    if response == "estimate":
        # Least-squares fit from the aligned FFE output on the training symbols.
        resp = estimate_response(soft[:train_span], tx_lv[:train_span], memory, skip=n_ffe + memory)
    elif response == "cascade":
        # True channel convolved with the FFE, taken from the main cursor on.
        comb = np.convolve(np.asarray(channel, dtype=float), ffe) if use_ffe else np.asarray(channel, dtype=float)
        resp = comb[main : main + memory + 1]
    elif response == "channel":
        # Raw channel taps (a mismatch when an FFE is used; kept for comparison).
        first = 0 if not use_ffe else cursor  # without an FFE the model starts at the first tap
        resp = np.asarray(channel, dtype=float)[first : first + memory + 1]
    else:
        # The chosen partial-response target.
        resp = np.asarray(target, dtype=float)
    # Pad with zeros when the chosen response has fewer than memory + 1 taps.
    if resp.size != memory + 1:
        resp = np.concatenate([resp, np.zeros(memory + 1 - resp.size)])
    if resp[0] == 0:
        raise ValueError("main cursor of the detector response is zero")

    # Start-up samples (filter history not yet filled) left out of the scale fit.
    skip = n_ffe + memory
    # The slicer needs the symbol at the *main* cursor; without an FFE that is `cursor` samples later
    # than the detector's first tap, so it gets its own alignment.
    slicer_delay = delay if use_ffe else cursor
    soft_sl = y[slicer_delay:]
    sl_train = max(train_end - slicer_delay, 0)
    # Start of the scale fit, capped so that at least two training samples remain.
    sk = min(skip, max(sl_train - 2, 0))
    # Least-squares gain of the slicer input relative to the transmitted levels.
    scale = float(soft_sl[sk:sl_train] @ lv[sk:sl_train] / (lv[sk:sl_train] @ lv[sk:sl_train]))
    # Decisions over the whole sequence: plain slicer (scale 1 if the fit is not positive) and Viterbi.
    slicer_all = slice_pam4(soft_sl, scale=scale if scale > 0 else 1.0)
    mlse_all = mlse_pam4(soft, resp)

    # Score only symbols after training, where both decision streams exist.
    m0 = train_end
    m_end = min(soft.size, soft_sl.size)
    tx_sym = levels_to_symbols(tx_lv[m0:m_end])
    d_slicer, d_mlse = slicer_all[m0:m_end], mlse_all[m0:m_end]
    # Bit errors of each detector (2 bits per PAM4 symbol).
    e_slicer = count_bit_errors(tx_sym, d_slicer)
    e_mlse = count_bit_errors(tx_sym, d_mlse)
    n_bits = 2 * tx_sym.size
    return HybridResult(
        ffe=ffe, response=np.asarray(resp, dtype=float), delay=delay, scale=scale, train_end=m0, soft=soft[m0:m_end],
        tx_symbols=tx_sym, slicer_decisions=d_slicer, mlse_decisions=d_mlse,
        ber_slicer=e_slicer / n_bits, ber_mlse=e_mlse / n_bits,
        ci_slicer=ber_confidence_interval(e_slicer, n_bits), ci_mlse=ber_confidence_interval(e_mlse, n_bits),
    )
