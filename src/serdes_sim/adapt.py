"""Adaptive equalizer training (normalized LMS) and a least-squares reference.

Conventions (shared by every function in this module):

* rx is a symbol-spaced waveform: rx[n] = sum_j pulse[j] * a[n - j] + noise, so the
  main cursor of symbol a[m] appears at sample n = m + cursor.
* FFE taps w[k] multiply rx[n - k]. Taps with k < n_pre act on *later* samples and
  cancel pre-cursor ISI; the main tap is w[n_pre].
* The output y[n] therefore estimates a[n - delay], with delay = cursor + n_pre.
* DFE taps fb[j] multiply the previous decisions d[n - 1 - j] (training uses the
  known symbols), so they converge to minus the residual post-cursor ISI.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LmsResult:
    ffe: np.ndarray  # trained FFE taps; ffe[n_pre] is the main tap
    fb: np.ndarray  # trained DFE taps (empty without a DFE)
    squared_error: np.ndarray  # one value per training step


def decision_delay(cursor: int, n_pre: int) -> int:
    """Symbols of delay between a transmitted symbol and its estimate at the output."""
    # The main cursor arrives `cursor` samples late and the FFE adds n_pre more.
    return int(cursor) + int(n_pre)


def lms_ffe_dfe(
    rx,
    ref_levels,
    n_pre: int,
    n_post: int,
    cursor: int,
    n_fb: int = 0,
    mu: float = 0.01,
    eps: float = 1e-9,
    target=None,
) -> LmsResult:
    """Joint normalized-LMS training of an FFE and (optionally) a DFE.

    ref_levels[m] is the transmitted level of symbol m (training reference).
    mu is the normalized step size (0 < mu < 2 for stability; small values such as
    0.005-0.05 trade convergence speed against misadjustment noise).

    target (optional) is a partial-response target [1, g1, ..., gL]: the FFE is then
    trained to produce sum_j target[j] * a[m - j] instead of a[m] (for use with an
    MLSE receiver that knows the target). Not combined with a DFE.
    """
    rx = np.asarray(rx, dtype=float)
    ref = np.asarray(ref_levels, dtype=float)
    # Validate the tap counts, the step size and the option combination.
    if n_pre < 0 or n_post < 0 or n_fb < 0:
        raise ValueError("tap counts must be non-negative")
    if not 0 < mu < 2:
        raise ValueError("mu must satisfy 0 < mu < 2")
    if target is not None and n_fb:
        raise ValueError("target response cannot be combined with a DFE")
    # Wanted output: the symbol itself, or the symbols filtered by the partial-response target.
    desired = ref if target is None else np.convolve(ref, np.asarray(target, dtype=float))[: ref.size]
    n_ffe = n_pre + 1 + n_post
    delay = decision_delay(cursor, n_pre)

    # Start from a pass-through FFE (main tap 1, the rest 0) and a zero DFE.
    w = np.zeros(n_ffe)
    w[n_pre] = 1.0
    fb = np.zeros(n_fb)
    # Zero padding in front, so the first steps also have a full input history.
    ref_padded = np.concatenate([np.zeros(n_fb), ref])  # ref_padded[i + n_fb] = ref[i]
    rx_padded = np.concatenate([np.zeros(n_ffe - 1), rx])  # rx_padded[i + n_ffe - 1] = rx[i]

    # Output n = delay is the first one with a target (it estimates symbol 0).
    start = delay
    errors = np.empty(max(rx.size - start, 0))
    for step, n in enumerate(range(start, rx.size)):
        # Symbol that output n estimates.
        m = n - delay
        # Stop when the reference runs out; keep only the errors computed so far.
        if m >= ref.size:
            errors = errors[:step]
            break
        # FFE input vector, newest sample first.
        xv = rx_padded[n : n + n_ffe][::-1]  # xv[k] = rx[n - k]
        # FFE output.
        y = w @ xv
        # Input energy for the normalization (eps avoids a division by zero).
        norm = eps + xv @ xv
        if n_fb:
            # DFE input: the previous symbols (training uses the known levels, not decisions).
            dv = ref_padded[m : m + n_fb][::-1]  # dv[j] = ref[m - 1 - j]
            y += fb @ dv
            norm += dv @ dv
        # Error against the wanted output.
        e = desired[m] - y
        # Normalized step: mu * error / input energy.
        gain = mu * e / norm
        # Move both tap sets along their inputs (stochastic gradient step).
        w += gain * xv
        if n_fb:
            fb += gain * dv
        errors[step] = e * e
    return LmsResult(ffe=w, fb=fb, squared_error=errors)


def wiener_ffe(rx, ref_levels, n_pre: int, n_post: int, cursor: int, skip: int = 0) -> np.ndarray:
    """Least-squares (Wiener) FFE taps for the same alignment convention.

    Useful as a reference for LMS convergence tests. `skip` drops that many initial
    samples (for example to avoid start-up transients).
    """
    rx = np.asarray(rx, dtype=float)
    ref = np.asarray(ref_levels, dtype=float)
    n_ffe = n_pre + 1 + n_post
    delay = decision_delay(cursor, n_pre)
    # First usable output: it has a target (n >= delay), a full input history
    # (n >= n_ffe - 1) and lies after the skipped samples.
    first = max(delay, n_ffe - 1, skip)
    # One past the last usable output: inside rx and with a reference symbol.
    last = min(rx.size, ref.size + delay)
    # One row per output: the FFE input vector, newest sample first (row[k] = rx[n - k]).
    rows = np.stack([rx[n - n_ffe + 1 : n + 1][::-1] for n in range(first, last)])
    # Symbol that each row should reproduce.
    target = ref[first - delay : last - delay]
    # Taps that minimize ||rows @ taps - target||^2.
    taps, *_ = np.linalg.lstsq(rows, target, rcond=None)
    return taps


def estimate_scale(rx, ref_levels, ffe, fb, cursor: int, n_pre: int, skip: int = 0) -> float:
    """Gain of the equalized signal relative to the nominal levels.

    A minimum-mean-square-error equalizer shrinks its output slightly, so the slicer
    thresholds should be scaled by the same factor. Returns the least-squares slope
    of the equalized output (with ideal feedback) against the reference levels.
    """
    rx = np.asarray(rx, dtype=float)
    ref = np.asarray(ref_levels, dtype=float)
    ffe = np.asarray(ffe, dtype=float)
    fb = np.asarray(fb, dtype=float)
    delay = decision_delay(cursor, n_pre)
    # FFE output, same length as rx.
    y_ffe = np.convolve(rx, ffe)[: rx.size]
    # Number of symbols that have an aligned output.
    n_symbols = min(ref.size, rx.size - delay)
    # Aligned output: y[m] estimates ref[m].
    y = y_ffe[delay : delay + n_symbols].copy()
    if fb.size:
        # DFE contribution with ideal (known) past symbols: sum_j fb[j] * ref[m - 1 - j].
        y += np.convolve(ref, np.concatenate([[0.0], fb]))[:n_symbols]
    r = ref[:n_symbols]
    start = max(skip, 0)
    # Least-squares slope of y against r (a line through the origin).
    return float(y[start:] @ r[start:] / (r[start:] @ r[start:]))


def ls_ffe_dfe(rx, ref_levels, n_pre: int, n_post: int, cursor: int, n_fb: int = 0, target=None, skip: int = 0) -> LmsResult:
    """Least-squares (block) training of an FFE and optional DFE.

    The batch solution that NLMS approaches: it minimizes the squared error over all
    training samples at once. Useful as a convergence reference and for channels with
    large eigenvalue spread, where NLMS converges slowly. `skip` drops that many
    initial symbols (start-up transient). Returns an LmsResult whose squared_error
    holds the residual of every training row.
    """
    rx = np.asarray(rx, dtype=float)
    ref = np.asarray(ref_levels, dtype=float)
    # Validate the tap counts and the option combination.
    if n_pre < 0 or n_post < 0 or n_fb < 0:
        raise ValueError("tap counts must be non-negative")
    if target is not None and n_fb:
        raise ValueError("target response cannot be combined with a DFE")
    # Wanted output: the symbol itself, or the symbols filtered by the partial-response target.
    desired = ref if target is None else np.convolve(ref, np.asarray(target, dtype=float))[: ref.size]
    n_ffe = n_pre + 1 + n_post
    delay = decision_delay(cursor, n_pre)
    # First usable output: it has a target, a full FFE history, lies after the skipped
    # symbols and has n_fb earlier symbols for the DFE.
    first = max(delay, n_ffe - 1, delay + skip, n_fb + delay)
    # One past the last usable output: inside rx and with a reference symbol.
    last = min(rx.size, ref.size + delay)
    # Require more equations (rows) than unknowns (taps).
    if last - first < n_ffe + n_fb + 1:
        raise ValueError("not enough training samples")
    rows = []
    for n in range(first, last):
        # FFE inputs, newest sample first: row[k] = rx[n - k].
        row = rx[n - n_ffe + 1 : n + 1][::-1]
        if n_fb:
            # DFE inputs: the previous known symbols ref[m - 1], ref[m - 2], ...
            m = n - delay
            row = np.concatenate([row, ref[m - n_fb : m][::-1]])
        rows.append(row)
    # Design matrix (one row per training output) and the wanted outputs.
    design = np.stack(rows)
    goal = desired[first - delay : last - delay]
    # Least-squares solution: the FFE taps first, then the DFE taps.
    solution, *_ = np.linalg.lstsq(design, goal, rcond=None)
    # Error of every training row with the solved taps.
    residual = goal - design @ solution
    return LmsResult(ffe=solution[:n_ffe], fb=solution[n_ffe:], squared_error=residual**2)
