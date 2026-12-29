"""Maximum-likelihood sequence estimation (Viterbi) for PAM4 with a known short response.

Model: y[n] = sum_{j=0..L} g[j] * a[n - j] + noise, with a[n] in {-3, -1, +1, +3}.
The detector keeps one survivor path per state (the last L symbols, 4**L states) and
minimizes the squared error. Unlike a DFE it does not feed back hard decisions, so a
wrong decision does not corrupt the following ones through a feedback loop, at the
cost of 4**L states of computation.
"""

from __future__ import annotations

import numpy as np

from .signal import LEVELS

_MAX_MEMORY = 4  # 256 states; traceback memory grows as n_samples * 4**L


def mlse_pam4(y, response, max_memory: int = _MAX_MEMORY) -> np.ndarray:
    """Viterbi detection of PAM4 symbols. Returns symbol indices (uint8, one per sample of y).

    response = [g0, g1, ..., gL] (g0 is the main cursor). y[n] must be aligned so that
    g0 multiplies the symbol being detected at time n. The starting state is unknown
    (all states equally likely).
    """
    y = np.asarray(y, dtype=float)
    g = np.asarray(response, dtype=float)
    # The response needs a non-zero main cursor.
    if g.ndim != 1 or g.size < 1:
        raise ValueError("response must be a non-empty 1-D array")
    if g[0] == 0:
        raise ValueError("main cursor g[0] must be non-zero")
    # Memory L: how many earlier symbols affect each sample.
    memory = g.size - 1
    if memory > max_memory:
        raise ValueError(f"memory {memory} exceeds max_memory {max_memory}")
    levels = LEVELS.astype(float)
    n = y.size
    # No memory: every sample is decided alone, by the nearest scaled level.
    if memory == 0:
        return np.abs(y[:, None] - g[0] * levels[None, :]).argmin(axis=1).astype(np.uint8)

    # A state is the last L symbols, written as a base-4 number: digit j is the
    # symbol j steps back (digit 0 is the newest).
    n_states = 4**memory
    states = np.arange(n_states)
    isi = np.zeros(n_states)  # ISI contribution of each (previous) state: digit j holds the index of a[n - j]
    for j in range(1, memory + 1):
        isi += g[j] * levels[(states // 4 ** (j - 1)) % 4]
    # Weight of the oldest digit.
    top = 4 ** (memory - 1)
    preds = (states // 4)[:, None] + top * np.arange(4)[None, :]  # four predecessors of each state
    # Noise-free sample expected for every (state, predecessor) transition: the
    # newest symbol times g0 plus the ISI of the predecessor state.
    expected = g[0] * levels[states % 4][:, None] + isi[preds]

    # Accumulated squared error of the best path into each state (all start equal).
    path_metric = np.zeros(n_states)
    # back[t, s]: which of the four predecessors the best path into s came from.
    back = np.empty((n, n_states), dtype=np.uint8)
    rows = np.arange(n_states)
    # Forward pass: add the squared error of each transition and keep the best one per state.
    for t in range(n):
        cost = path_metric[preds] + (y[t] - expected) ** 2
        choice = cost.argmin(axis=1)
        path_metric = cost[rows, choice]
        # Subtract the minimum so the metrics do not grow without bound.
        path_metric -= path_metric.min()
        back[t] = choice
    # Traceback from the best final state: each state's digit 0 is the decided symbol.
    decided = np.empty(n, dtype=np.uint8)
    state = int(path_metric.argmin())
    for t in range(n - 1, -1, -1):
        decided[t] = state % 4
        # Step back to the predecessor recorded for this state.
        state = state // 4 + top * int(back[t, state])
    return decided


def estimate_response(y, ref_levels, memory: int, skip: int = 0) -> np.ndarray:
    """Least-squares estimate of [g0, ..., g_memory] from soft samples and known symbols.

    y[m] and ref_levels[m] must be aligned (y[m] is the observation of symbol m).
    """
    y = np.asarray(y, dtype=float)
    ref = np.asarray(ref_levels, dtype=float)
    n = min(y.size, ref.size)
    if memory < 0:
        raise ValueError("memory must be non-negative")
    # First usable sample: every row needs `memory` earlier symbols; `skip` drops a start-up part.
    first = max(memory, skip)
    if n - first < memory + 2:
        raise ValueError("not enough samples")
    # Column j holds a[m - j], so design @ g models y[m] = sum_j g[j] * a[m - j].
    design = np.stack([ref[first - j : n - j] for j in range(memory + 1)], axis=1)
    # Least-squares fit of the response taps.
    solution, *_ = np.linalg.lstsq(design, y[first:n], rcond=None)
    return solution
