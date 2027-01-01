"""Draw the README's lead figure: the symbols a method uses before it chooses, against the eye SNR it loses.

Three ways to choose the CTLE setting, all read from one recorded run: the
Stage 3 fast diagnostic, which ran them on the same 80 validation links for
each of the four receiver designs (P1 to P4):

* the physics selector: it records 17,600 known symbols, then picks once;
* the fast search: coarse-to-fine with short tries (about 10,000 symbols each);
* the long search: coarse-to-fine with long tries (100,000 symbols each).

The eye SNR lost is the regret: the best setting's eye SNR minus that of the
chosen setting, in dB, averaged over the 80 links. For each method the dot is
the mean over the four receivers, and the bars span the four receivers (the
lowest and the highest receiver mean, in symbols and in dB). Nothing is
measured here: every number comes from the run's summary.json.

Usage (the figure goes to docs/figures/selection_cost.png unless --output is given):

    python examples/selection_cost_figure.py data/ml_equalizer/v2-stage3-fast
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

# Draw into memory, without a screen: the script only writes a file.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

# Where the README expects the figure.
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "selection_cost.png"
# The run this figure reads: the Stage 3 fast diagnostic, a full (not quick) run.
DIAGNOSTIC_VERSION = "v2-stage3-fast-diagnostic-v1"
# The four receiver designs, in order.
PROFILES = ("P1", "P2", "P3", "P4")

# ------------------------------------------------------------------ size
# The layout is designed in px, with 1 px = 0.01 inch: the figure is 560 x 400 px,
# narrow and with large text, so it stays readable when a phone shrinks it to its
# screen width. Saved at 200 dots per inch: 1,120 x 800 pixels.
PX_PER_INCH = 100
DPI = 200
FIGURE_WIDTH_PX = 560
FIGURE_HEIGHT_PX = 400
# Matplotlib sizes fonts and lines in points (1/72 inch).
POINTS_PER_PX = 72 / PX_PER_INCH
# The plot area (px from the left and from the top).
PLOT_LEFT_PX = 86
PLOT_RIGHT_PX = 536
PLOT_TOP_PX = 96
PLOT_BOTTOM_PX = 336
# The title and subtitle (px from the top), left-aligned with the figure edge.
TEXT_LEFT_PX = 20
TITLE_TOP_PX = 14
SUBTITLE_TOP_PX = 50
# Font sizes (px).
TITLE_FONT_PX = 24
LABEL_FONT_PX = 19
DETAIL_FONT_PX = 17
TICK_FONT_PX = 17
AXIS_FONT_PX = 17
# Lines: data bars 2.5 px, the grid and axes 1 px. Dots: 14 px across, with a 2 px ring.
BAR_PX = 2.5
HAIRLINE_PX = 1
DOT_PX = 14
DOT_RING_PX = 2

# ------------------------------------------------------------------ axes
# Symbols (log axis) and eye SNR lost (dB).
X_LIMITS = (5_000, 100_000_000)
X_TICKS = (10_000, 100_000, 1_000_000, 10_000_000)
X_TICK_LABELS = ("10 k", "100 k", "1 M", "10 M")
Y_LIMITS = (0.0, 0.24)
Y_TICKS = (0.0, 0.05, 0.10, 0.15, 0.20)

# ------------------------------------------------------------------ colors
# Text inks, a hairline grid and axis lines on a white background.
INK = "#191919"  # title, method names
INK_SECONDARY = "#666666"  # subtitle, details, ticks and axis titles
GRID = "#e7e7e7"  # gridlines
AXIS = "#c2c2c2"  # the axis lines
SURFACE = "#ffffff"  # background and the ring around the dots
# The first three categorical colors of the validated default palette, in their fixed order.
COLORS = ("#257de0", "#f47230", "#00b894")

# Fonts: Segoe UI where it is installed, otherwise Arial or matplotlib's own DejaVu Sans.
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
}


def pt(px: float) -> float:
    """A size in px, converted to points (the unit matplotlib uses for fonts and lines)."""
    return px * POINTS_PER_PX


# ------------------------------------------------------------------ data
@dataclass(frozen=True)
class MethodSpec:
    """Where one method's numbers sit in a profile of the Stage 3 summary, and how it is labeled."""

    key: str  # short name, for tests and messages
    name: str  # the label on the figure
    symbols: Callable[[dict], float]  # symbols before the choice, from one profile's summary
    regret: Callable[[dict], float]  # mean regret in dB over the 80 links, from one profile's summary


# The three methods, in color order: physics first, then the two searches.
METHODS = (
    MethodSpec(
        "physics",
        "Physics selector",
        lambda profile: profile["symbols"]["physics"],
        lambda profile: profile["checks"]["physics"]["regret_db"]["mean"],
    ),
    MethodSpec(
        "fast_search",
        "Fast search",
        lambda profile: profile["symbols"]["fast_search"],
        lambda profile: profile["tasks"]["search"]["fast_regret_db"]["mean"],
    ),
    MethodSpec(
        "long_search",
        "Long search",
        lambda profile: profile["symbols"]["full_search"],
        lambda profile: profile["tasks"]["search"]["full_regret_db"]["mean"],
    ),
)


@dataclass(frozen=True)
class MethodPoint:
    """One method's numbers for the four receivers: symbols and mean regret (dB), in PROFILES order."""

    key: str
    name: str
    symbols: tuple[float, ...]
    regret_db: tuple[float, ...]

    def __post_init__(self) -> None:
        """Refuse values that cannot be drawn honestly (ValueError)."""
        # One value per receiver, all finite; symbols positive (the x axis is logarithmic), regrets not negative.
        for label, values, minimum in (("symbols", self.symbols, 1.0), ("regret_db", self.regret_db, 0.0)):
            if len(values) != len(PROFILES):
                raise ValueError(f"{self.key}: {label} needs one value per receiver ({len(PROFILES)})")
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
                    raise ValueError(f"{self.key}: {label} must be finite numbers of at least {minimum}, got {value!r}")

    @property
    def symbols_mean(self) -> float:
        """Mean symbols over the four receivers."""
        return sum(self.symbols) / len(self.symbols)

    @property
    def regret_mean(self) -> float:
        """Mean regret (dB) over the four receivers."""
        return sum(self.regret_db) / len(self.regret_db)


def load_points(run_dir: str | Path) -> tuple[MethodPoint, ...]:
    """The three methods' numbers from a finished (not quick) Stage 3 run folder."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    # Only a full Stage 3 run has the 80 links of every receiver.
    if manifest.get("diagnostic_version") != DIAGNOSTIC_VERSION:
        raise ValueError(f"{run_dir} is not a Stage 3 fast diagnostic run ({DIAGNOSTIC_VERSION})")
    if manifest.get("quick"):
        raise ValueError(f"{run_dir} is a quick run; its numbers are not for analysis")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    missing = [name for name in PROFILES if name not in summary["profiles"]]
    if missing:
        raise ValueError(f"{run_dir} has no results for {', '.join(missing)}")
    points = []
    for spec in METHODS:
        # Each method's symbols and mean regret, receiver by receiver.
        symbols = tuple(float(spec.symbols(summary["profiles"][name])) for name in PROFILES)
        regrets = tuple(float(spec.regret(summary["profiles"][name])) for name in PROFILES)
        points.append(MethodPoint(spec.key, spec.name, symbols, regrets))
    return tuple(points)


def symbols_text(point: MethodPoint) -> str:
    """The symbol count in words: exact below a million, else 'about N million' (one significant figure past 10)."""
    mean = point.symbols_mean
    if mean < 1_000_000:
        # The physics acquisition is the same for every receiver.
        return f"{mean:,.0f} symbols"
    millions = mean / 1_000_000
    return f"about {millions:.0f} million symbols" if millions >= 10 else f"about {millions:.1f} million symbols"


# ------------------------------------------------------------------ drawing
def _figure_y(y_px: float) -> float:
    """A height in px from the top, as a fraction of the figure from the bottom (matplotlib's unit)."""
    return 1.0 - y_px / FIGURE_HEIGHT_PX


def _label(axes, point: MethodPoint, placement: str) -> None:
    """The method's name and its symbol count, next to its dot: 'right', 'left' or 'above' (its bar)."""
    # Offsets in points from the anchor: beside the dot, or above the top of the bar.
    if placement == "above":
        anchor = (point.symbols_mean, max(point.regret_db))
        name_offset, detail_offset = (0, pt(44)), (0, pt(22))
        alignment = "center"
    else:
        anchor = (point.symbols_mean, point.regret_mean)
        side = 1 if placement == "right" else -1
        name_offset, detail_offset = (side * pt(14), pt(10)), (side * pt(14), pt(-12))
        alignment = "left" if placement == "right" else "right"
    common = {"xy": anchor, "textcoords": "offset points", "ha": alignment, "va": "center", "annotation_clip": False}
    axes.annotate(point.name, xytext=name_offset, fontsize=pt(LABEL_FONT_PX), fontweight="bold", color=INK, **common)
    axes.annotate(symbols_text(point), xytext=detail_offset, fontsize=pt(DETAIL_FONT_PX), color=INK_SECONDARY, **common)


# Where each method's label goes, chosen so no label covers a dot, a bar or another label.
PLACEMENTS = {"physics": "right", "fast_search": "left", "long_search": "above"}


def draw(points: Sequence[MethodPoint], path: str | Path) -> Path:
    """Draw the figure and save it as a PNG; returns the path."""
    path = Path(path)
    with matplotlib.rc_context(STYLE):
        figure = plt.figure(figsize=(FIGURE_WIDTH_PX / PX_PER_INCH, FIGURE_HEIGHT_PX / PX_PER_INCH))
        # Title and subtitle, left-aligned at the figure edge.
        figure.text(TEXT_LEFT_PX / FIGURE_WIDTH_PX, _figure_y(TITLE_TOP_PX), "Choosing 1 of 1,715 CTLE settings",
                    fontsize=pt(TITLE_FONT_PX), fontweight="bold", color=INK, va="top")
        figure.text(TEXT_LEFT_PX / FIGURE_WIDTH_PX, _figure_y(SUBTITLE_TOP_PX), "Dots: mean of four receivers. Bars: their range.",
                    fontsize=pt(DETAIL_FONT_PX), color=INK_SECONDARY, va="top")
        # The plot area, as (left, bottom, width, height) fractions of the figure.
        axes = figure.add_axes(
            (
                PLOT_LEFT_PX / FIGURE_WIDTH_PX,
                _figure_y(PLOT_BOTTOM_PX),
                (PLOT_RIGHT_PX - PLOT_LEFT_PX) / FIGURE_WIDTH_PX,
                (PLOT_BOTTOM_PX - PLOT_TOP_PX) / FIGURE_HEIGHT_PX,
            )
        )
        # Axes: symbols on a log scale, eye SNR lost in dB from 0; decade and 0.05 dB gridlines.
        axes.set_xscale("log")
        axes.set_xlim(*X_LIMITS)
        axes.set_ylim(*Y_LIMITS)
        axes.xaxis.set_major_locator(FixedLocator(X_TICKS))
        axes.xaxis.set_minor_locator(NullLocator())
        axes.set_xticklabels(X_TICK_LABELS)
        axes.yaxis.set_major_locator(FixedLocator(Y_TICKS))
        axes.set_yticklabels([f"{value:.2f}" for value in Y_TICKS])
        axes.grid(True, color=GRID, linewidth=pt(HAIRLINE_PX))
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(AXIS)
            axes.spines[side].set_linewidth(pt(HAIRLINE_PX))
        axes.tick_params(colors=INK_SECONDARY, labelsize=pt(TICK_FONT_PX), length=0, pad=pt(8))
        axes.set_xlabel("Symbols used before the choice (log scale)", fontsize=pt(AXIS_FONT_PX), color=INK_SECONDARY, labelpad=pt(8))
        axes.set_ylabel("Eye SNR lost (dB)", fontsize=pt(AXIS_FONT_PX), color=INK_SECONDARY, labelpad=pt(10))
        for point, color in zip(points, COLORS):
            # The range over the four receivers: a vertical bar (dB) and a horizontal bar (symbols).
            axes.plot([point.symbols_mean] * 2, [min(point.regret_db), max(point.regret_db)], color=color,
                      linewidth=pt(BAR_PX), solid_capstyle="round", zorder=2)
            axes.plot([min(point.symbols), max(point.symbols)], [point.regret_mean] * 2, color=color,
                      linewidth=pt(BAR_PX), solid_capstyle="round", zorder=2)
            # The mean: a dot with a ring in the background color, so it stands out from its bars.
            axes.scatter([point.symbols_mean], [point.regret_mean], s=pt(DOT_PX) ** 2, color=color,
                         edgecolors=SURFACE, linewidths=pt(DOT_RING_PX), zorder=3)
            _label(axes, point, PLACEMENTS[point.key])
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=DPI)
        plt.close(figure)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Draw the README's lead figure from a finished Stage 3 fast diagnostic run.")
    parser.add_argument("run", type=Path, help="the Stage 3 run folder, e.g. data/ml_equalizer/v2-stage3-fast")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"PNG to write (default {DEFAULT_OUTPUT})")
    args = parser.parse_args(argv)
    points = load_points(args.run)
    # The numbers behind the figure, so the README text can be checked against them.
    for point in points:
        regrets = ", ".join(f"{value:.3f}" for value in point.regret_db)
        print(f"{point.name}: {symbols_text(point)}; regret by receiver {regrets} dB (mean {point.regret_mean:.3f})")
    print(f"Figure: {draw(points, args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
