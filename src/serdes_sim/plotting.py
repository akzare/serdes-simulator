"""Small matplotlib helpers used by the notebooks and examples.

matplotlib is an optional dependency (pip install -e ".[demo]"); it is imported only
when a function is called. The numerical modules never depend on it.
"""

from __future__ import annotations

import numpy as np


def _plt():
    # Import matplotlib only when a plot is actually drawn (it is optional).
    import matplotlib.pyplot as plt

    return plt


def plot_pulse(ax, taps, cursor: int, offset: float = 0.0, label=None, color=None, width: float = 0.35, n_pre: int | None = None, n_post: int | None = None):
    """Bar plot of a symbol-spaced pulse response against symbol offset from the main cursor.

    n_pre / n_post limit how many taps before / after the cursor are drawn.
    """
    taps = np.asarray(taps, dtype=float)
    # First and one-past-last tap to draw, clipped to the array.
    lo = 0 if n_pre is None else max(cursor - n_pre, 0)
    hi = taps.size if n_post is None else min(cursor + n_post + 1, taps.size)
    # x positions: symbol offset from the main cursor (0 = main cursor).
    k = np.arange(lo, hi) - cursor
    # `offset` shifts the bars so several pulses can be drawn side by side.
    ax.bar(k + offset, taps[lo:hi], width=width, label=label, color=color)
    ax.set_xlabel("symbol offset from main cursor (UI)")
    ax.set_ylabel("amplitude")
    return ax


def plot_eye(ax, traces, samples_per_ui: int, style: str = "density", scale: float = 1.0, max_traces: int = 4000, n_amplitude_bins: int = 160, color: str = "C0", alpha: float = 0.05, cmap: str = "viridis"):
    """Eye diagram from rows of an eye_traces array, centred on the decision instant.

    style="density" (default) draws a 2-D histogram (like an oscilloscope's persistence
    mode), which stays readable when thousands of traces overlap; style="lines" overlays
    translucent traces. scale divides the amplitudes (for example by the main cursor).
    """
    # One trace per row, normalized by `scale`.
    traces = np.asarray(traces, dtype=float) / scale
    if traces.ndim != 2 or traces.shape[0] == 0:
        raise ValueError("traces must be a non-empty 2-D array")
    if style not in ("density", "lines"):
        raise ValueError('style must be "density" or "lines"')
    # Time axis in UI, 0 at the centre column (the decision instant).
    n_cols = traces.shape[1]
    t = (np.arange(n_cols) - n_cols // 2) / samples_per_ui
    if style == "lines":
        # Draw at most about max_traces traces (every step-th one).
        step = max(traces.shape[0] // max_traces, 1)
        ax.plot(t, traces[::step].T, color=color, alpha=alpha, lw=0.6)
    else:
        # Amplitude range slightly larger than the largest sample.
        limit = 1.15 * np.abs(traces).max()
        # Time of every sample, the same shape as traces.
        times = np.broadcast_to(t, traces.shape)
        # Count samples per (time, amplitude) cell.
        hist, _, _ = np.histogram2d(times.ravel(), traces.ravel(), bins=(n_cols, n_amplitude_bins), range=((t[0], t[-1]), (-limit, limit)))
        # Log scale keeps rare paths visible next to the dense ones.
        ax.imshow(np.log1p(hist.T), origin="lower", aspect="auto", cmap=cmap, extent=(t[0], t[-1], -limit, limit), interpolation="nearest")
        ax.grid(False)
    # Dotted line at the decision instant.
    ax.axvline(0.0, color="w" if style == "density" else "k", lw=0.5, ls=":")
    ax.set_xlabel("time from decision instant (UI)")
    ax.set_ylabel("amplitude (normalized)")
    return ax


def plot_ber(ax, x, ber, ci=None, label=None, **kwargs):
    """BER on a log axis with optional (low, high) confidence bars.

    A measured BER of exactly zero is drawn as a downward triangle at the upper
    confidence bound (the most you can claim), never as a point on a log axis at zero.
    """
    x = np.asarray(x, dtype=float)
    ber = np.asarray(ber, dtype=float)
    ax.set_yscale("log")
    # Only non-zero BERs can be drawn on a log axis.
    nonzero = ber > 0
    (line,) = ax.plot(x[nonzero], ber[nonzero], marker="o", label=label, **kwargs)
    # Reuse the line's colour for its error bars and markers.
    color = line.get_color()
    if ci is not None:
        # Lower and upper confidence bounds per point.
        lo, hi = np.asarray(ci, dtype=float).T
        idx = np.flatnonzero(nonzero)
        # Error bars as distances below and above each measured BER.
        ax.errorbar(x[idx], ber[idx], yerr=[ber[idx] - lo[idx], hi[idx] - ber[idx]], fmt="none", ecolor=color, capsize=2, alpha=0.7)
        # Zero-error points: an open downward triangle at the upper bound.
        zero = np.flatnonzero(~nonzero)
        if zero.size:
            ax.plot(x[zero], hi[zero], marker="v", ls="none", color=color, mfc="none")
    ax.set_ylabel("BER")
    return ax
