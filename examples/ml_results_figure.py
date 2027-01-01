"""ML results figure for docs/RESULTS.md: does the CTLE choice matter, and how well do the ways of choosing it do?

The figure has two panels:

* left, "The CTLE choice matters" (from a finished Stage 1b run): for each
  receiver profile, the mean eye-SNR gain of the best CTLE setting over the
  fixed reference setting, for the three nested catalogs (125, 625 and 1,715
  settings). The dashed line is the Stage 1b gate (0.5 dB);
* right, "Ways to choose the CTLE": the mean regret (the eye SNR lost against
  the best setting) of four ways to choose the CTLE from the Stage 1b run, from
  the fixed reference setting to coarse-to-fine search, and, with --selector,
  the Stage 2 physics selector on the same links. The dashed line is the V2
  target (0.05 dB).

Both panels use the gate family of Stage 1b (the extended family). The Stage
1b numbers come from serdes_sim.ctle_v2b_analysis, so they match its
analysis.md; the physics row comes from the selector run's summary.json.
Nothing is measured again. Eye SNR is the minimum over the three PAM4 eyes, in
dB.

Usage, from the repository root:

    python examples/ml_results_figure.py data/ml_equalizer/v2-stage1b-diagnostic \
        --selector data/ml_equalizer/v2-stage2-selector

For a Stage 1b run split by profile, give every directory. The figure goes to
docs/figures/ml_results.png (or to --output) and replaces an older one.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

# Draw into memory, without a screen: the script only writes a file.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as DrawingPath
from matplotlib.ticker import MaxNLocator

from serdes_sim import ctle_v2_selector as selector_diagnostic
from serdes_sim import ctle_v2b_analysis as analysis
from serdes_sim.ctle_benchmark_v2 import RECEIVER_PROFILES

# Where docs/RESULTS.md expects the figure.
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "ml_results.png"

# ------------------------------------------------------------------ size
# The layout is designed in px, with 1 px = 0.01 inch: the figure is 900 x 440 px.
# It is saved at 200 dots per inch (1,800 x 880 pixels), so it stays sharp when
# GitHub shows it about 900 px wide on a high-density screen.
PX_PER_INCH = 100
DPI = 200
FIGURE_WIDTH_PX = 900
FIGURE_HEIGHT_PX = 440
# Matplotlib sizes fonts and lines in points (1/72 inch).
POINTS_PER_PX = 72 / PX_PER_INCH

# Left edge (px) of each panel's title and text.
HEADROOM_LEFT_PX = 48
REGRET_LEFT_PX = 456
# Vertical layout (px from the top): titles, two subtitle lines, then the plot areas.
TITLE_TOP_PX = 12
SUBTITLE_TOPS_PX = (38, 55)
PLOT_TOP_PX = 110
PLOT_BOTTOM_PX = 350
FOOTER_TOP_PX = 414
# Right edges (px) of the two plot areas.
HEADROOM_RIGHT_PX = 432
REGRET_RIGHT_PX = 880
# Space (px) between the right panel's row labels and its plot.
REGRET_LABEL_GAP_PX = 16

# Bars: 22 px wide, 2 px apart, with their top corners rounded (4 px radius).
BAR_WIDTH_PX = 22
BAR_GAP_PX = 2
BAR_RADIUS_PX = 4
# Room (px) to the right of the bars for the gate line's label.
GATE_LABEL_ROOM_PX = 46
# Data lines are 2 px; the grid and the 0 dB line are 1 px.
LINE_PX = 2
HAIRLINE_PX = 1
# Reference lines (the gate and the target): 1.5 px, dashed 6 px on and 4 px off.
REFERENCE_LINE_PX = 1.5
REFERENCE_DASHES_PX = (6, 4)
# Dots: 11 px across, with a 2 px ring in the background color.
DOT_PX = 11
DOT_RING_PX = 2
# Font sizes (px).
TITLE_FONT_PX = 16
TEXT_FONT_PX = 12.5
LABEL_FONT_PX = 13
SMALL_FONT_PX = 11.5
FOOTER_FONT_PX = 11

# ------------------------------------------------------------------ colors
# Text inks, a hairline grid and an axis line on a white background.
INK = "#191919"  # titles, labels and values
INK_SECONDARY = "#666666"  # subtitles, ticks, notes and reference lines
GRID = "#e7e7e7"  # gridlines
BASELINE = "#c2c2c2"  # the 0 dB line
SURFACE = "#ffffff"  # background, the gaps between bars and the ring around dots
# The three nested catalogs are ordered by size, so they get one blue hue from
# light to dark.
CATALOG_COLORS = {"125": "#84b9f3", "625": "#257de0", "1715": "#0f4a96"}
# Legend names of the catalogs: the size, and what each one adds.
CATALOG_LABELS = {"125": "125 (V1)", "625": "625 (+ shelf)", "1715": "1,715 (+ wider stages)"}
# Regrets are measured against the best setting of the full catalog, so the dots wear its color.
DOT_COLOR = CATALOG_COLORS["1715"]

# Fonts: Segoe UI where it is installed, otherwise Arial or matplotlib's own DejaVu Sans.
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
}

# ------------------------------------------------------------------ methods
# The fixed ways of choosing the CTLE, as (key in the analysis's fixed_settings,
# row name, measurements). None of them searches, so the receiver is trained once.
FIXED_METHODS = (
    ("reference", "Reference CTLE", "1 measurement"),
    ("loo_constant", "Best fixed CTLE", "1 measurement"),
    ("loo_loss_table", "One CTLE per loss level", "1 measurement, loss known"),
)
SEARCH_LABEL = "Coarse-to-fine search"
# The Stage 2 physics selector's row (drawn last, only with --selector).
SELECTOR_LABEL = "Physics selector (Stage 2)"
# The cost half of the V2 pass bar (plan, section 8), written under the target.
TARGET_COST_TEXT = "with ≥ 5× fewer symbols than search"


def pt(px: float) -> float:
    """A size in px, converted to points (the unit matplotlib uses for fonts and lines)."""
    return px * POINTS_PER_PX


def _check_number(name: str, value: object, minimum: float | None = None) -> None:
    """Raise ValueError unless value is a finite real number, at least minimum if one is given."""
    # bool is an int in Python, so it is rejected by name.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, not {value!r}")
    # NaN or infinity cannot be drawn.
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, not {value!r}")
    # Some values cannot be negative.
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, not {value!r}")


def _check_text(name: str, value: object) -> None:
    """Raise ValueError unless value is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, not {value!r}")


@dataclass(frozen=True)
class MethodRegret:
    """One row of the right panel: the regret of one way to choose the CTLE.

    label: the method's name. detail: how many measurements it needs.
    mean_db: the mean over the receiver profiles of each profile's mean regret (dB).
    low_db, high_db: the lowest and the highest of those profile means (dB).
    """

    label: str
    detail: str
    mean_db: float
    low_db: float
    high_db: float

    def __post_init__(self) -> None:
        # Both texts are drawn, so they must exist.
        _check_text("label", self.label)
        _check_text("detail", self.detail)
        # A regret is a finite, non-negative number of dB (the best setting is part of the catalog).
        for name in ("mean_db", "low_db", "high_db"):
            _check_number(name, getattr(self, name), minimum=0.0)
        # The mean of the profiles lies between the lowest and the highest profile.
        if not self.low_db <= self.mean_db <= self.high_db:
            raise ValueError("a method's regrets must satisfy low_db <= mean_db <= high_db")


@dataclass(frozen=True)
class FigureData:
    """Everything the figure shows, taken from one Stage 1b analysis.

    profiles: receiver profile names, in order (for example P1 to P4).
    descriptions: one short receiver description per profile, drawn under its name.
    catalogs: catalog names, smallest first ("125", "625", "1715").
    headroom_db: per profile, per catalog: the mean headroom (dB) of the best
        setting over the reference setting, in the gate family.
    gate_db: the Stage 1b gate on that headroom (dB).
    methods: the right panel's rows, top to bottom.
    target_db: the V2 target on the mean regret (dB).
    benchmark_id: the benchmark the run measured.
    scenarios: number of scenarios per profile in the gate family.
    skipped: names of methods left out because a profile has no value for them.
    """

    profiles: tuple[str, ...]
    descriptions: tuple[str, ...]
    catalogs: tuple[str, ...]
    headroom_db: dict[str, dict[str, float]]
    gate_db: float
    methods: tuple[MethodRegret, ...]
    target_db: float
    benchmark_id: str
    scenarios: int
    skipped: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Store the sequences as tuples, so a list given by the caller cannot change later.
        for name in ("profiles", "descriptions", "catalogs", "methods", "skipped"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        # At least one profile, each with a name and a description.
        if not self.profiles:
            raise ValueError("the figure needs at least one receiver profile")
        for name in self.profiles:
            _check_text("profile name", name)
        if len(self.descriptions) != len(self.profiles):
            raise ValueError("there must be one description per profile")
        # Every catalog has a color and a legend name.
        if not self.catalogs:
            raise ValueError("the figure needs at least one catalog")
        for catalog in self.catalogs:
            if catalog not in CATALOG_COLORS:
                raise ValueError(f"unknown catalog {catalog!r}; expected one of {tuple(CATALOG_COLORS)}")
        # Every bar has a finite, non-negative height (the reference is one of the candidates).
        for name in self.profiles:
            values = self.headroom_db.get(name, {})
            for catalog in self.catalogs:
                if catalog not in values:
                    raise ValueError(f"profile {name} has no headroom for catalog {catalog}")
                _check_number(f"headroom of {name}, catalog {catalog}", values[catalog], minimum=0.0)
        # The two reference lines are finite, non-negative numbers of dB.
        _check_number("gate_db", self.gate_db, minimum=0.0)
        _check_number("target_db", self.target_db, minimum=0.0)
        # The right panel needs at least one row.
        if not self.methods:
            raise ValueError("no method has a regret for every profile")
        for method in self.methods:
            if not isinstance(method, MethodRegret):
                raise ValueError("methods must be MethodRegret rows")
        # The footer names the benchmark and the number of scenarios.
        _check_text("benchmark_id", self.benchmark_id)
        if isinstance(self.scenarios, bool) or not isinstance(self.scenarios, int) or self.scenarios < 1:
            raise ValueError(f"scenarios must be a positive integer, not {self.scenarios!r}")


# ------------------------------------------------------------------ data
def receiver_description(name: str) -> str:
    """Short receiver description drawn under a profile name, for example "6-tap FFE" or "FFE + DFE"."""
    profile = RECEIVER_PROFILES.get(name)
    # A profile this version does not know gets no description.
    if profile is None:
        return ""
    # A receiver with a DFE is named by its structure (the tap counts are in docs/RESULTS.md).
    if profile.dfe_taps:
        return "FFE + DFE"
    # An FFE-only receiver is named by its length: pre-cursor taps, the main tap and post-cursor taps.
    taps = profile.ffe_pre + 1 + profile.ffe_post
    return f"{taps}-tap FFE"


def measurement_text(count: float) -> str:
    """How many measurements a method needs, in words: "1 measurement" or "about 110 measurements"."""
    # A count from 20 up is a mean over scenarios, so it is rounded to the nearest ten.
    if count >= 20:
        return f"about {int(round(count / 10.0)) * 10} measurements"
    # Smaller counts are rounded to a whole number.
    whole = int(round(count))
    return "1 measurement" if whole == 1 else f"about {whole} measurements"


def _family(result: dict, profile: str, family: str) -> dict:
    """One profile's analysis of one scenario family; ValueError if the run has no such family."""
    families = result["profiles"][profile]["families"]
    if family not in families:
        raise ValueError(f"profile {profile} has no {family} scenarios; the figure needs the gate family")
    return families[family]


def _method_row(label: str, detail: str, means: Sequence[float | None]) -> MethodRegret | None:
    """A right-panel row from each profile's mean regret (dB), or None if a profile has no value."""
    # A missing or non-finite value (for example a loss level with one scenario) leaves the row out.
    if any(value is None or not math.isfinite(value) for value in means):
        return None
    # The dot is the mean over the profiles; the line runs from the lowest to the highest profile.
    mean = sum(means) / len(means)
    return MethodRegret(label, detail, mean, min(means), max(means))


def load_selector_run(path: str | Path) -> dict:
    """Read a finished Stage 2 selector run: {"manifest": ..., "summary": ...} from its two JSON files."""
    path = Path(path)
    run = {}
    for name in ("manifest", "summary"):
        file = path / f"{name}.json"
        # Both files are written at the end of a run, so a missing one means an unfinished or wrong folder.
        if not file.exists():
            raise ValueError(f"{path} has no {file.name}; give a finished ctle_v2_selector output folder")
        run[name] = json.loads(file.read_text(encoding="utf-8"))
    return run


def selector_row(selector_run: dict, profiles: Sequence[str], family: str, scenarios: int) -> MethodRegret:
    """The physics selector's right-panel row: its gate design's mean regret per profile in one family.

    Arguments:
        selector_run: a finished selector run, as load_selector_run returns it.
        profiles: the figure's receiver profiles, in order.
        family: the Stage 1b family the figure shows (the gate family, "extended").
        scenarios: the number of scenarios per profile in that family, which the
            selector run must match (the same links as the other rows).

    Raises ValueError for a quick run, another tool's output, or a profile or
    family the selector run lacks.
    """
    manifest = selector_run["manifest"]
    summary = selector_run["summary"]
    # Only the Stage 2 diagnostic writes these files, and a quick run is not a result.
    if manifest.get("diagnostic_version") != selector_diagnostic.DIAGNOSTIC_VERSION:
        raise ValueError(f"not a Stage 2 selector run (diagnostic {manifest.get('diagnostic_version')!r})")
    if manifest.get("quick"):
        raise ValueError("this is a --quick selector run; give a full one")
    # The design the gate judged (the four-setting acquisition) and how many symbols it records.
    design = manifest["gate"]["design"]
    symbols = manifest["acquisition_symbols"][design]
    means = []
    for name in profiles:
        # The selector run's results for this profile, design and family.
        group = summary.get("profiles", {}).get(name, {}).get(design, {}).get(family)
        if group is None:
            raise ValueError(f"the selector run has no {family} results for profile {name}")
        # The same links as the Stage 1b rows: the same number of scenarios.
        if group["scenarios"] != scenarios:
            raise ValueError(f"the selector run has {group['scenarios']} {family} scenarios for {name}, the figure {scenarios}")
        means.append(group["regret_db"]["mean"])
    # The receiver records the acquisition, then trains once on the chosen setting.
    row = _method_row(SELECTOR_LABEL, f"{symbols:,} symbols + 1 measurement", means)
    if row is None:
        raise ValueError("the selector run has no mean regret for every profile")
    return row


def collect_figure_data(result: dict, selector_run: dict | None = None) -> FigureData:
    """Take the numbers the figure shows from a Stage 1b analysis (the dict ctle_v2b_analysis.analyze returns).

    With selector_run (see load_selector_run), the physics selector is added as the last row.
    """
    run = result["run"]
    # The gate family and threshold, as the run's manifest declared them.
    family = run["gate"]["gate_family"]
    gate_db = run["gate"]["gate_threshold_db"]
    # The profiles in the run's order (P1 first); without one there is nothing to draw.
    profiles = tuple(result["profiles"])
    if not profiles:
        raise ValueError("the analysis has no receiver profile")

    # Left panel: each profile's mean headroom (dB) per catalog, the numbers of the gate.
    headroom = {}
    for name in profiles:
        values = result["profiles"][name]["gate"]["mean_headroom_db"]
        # The analysis gives None when a catalog has no finite headroom: there is no bar to draw.
        missing = [catalog for catalog, value in values.items() if value is None]
        if missing:
            raise ValueError(f"profile {name} has no mean headroom for catalog {', '.join(missing)}")
        headroom[name] = dict(values)
    # The catalogs in the analysis's order (smallest first).
    catalogs = tuple(headroom[profiles[0]])

    # Right panel: one row per way of choosing the CTLE, top to bottom.
    methods = []
    skipped = []
    for key, label, detail in FIXED_METHODS:
        # Each profile's mean regret (dB) of this fixed choice, in the gate family.
        means = [_family(result, name, family)["fixed_settings"][key]["mean"] for name in profiles]
        row = _method_row(label, detail, means)
        if row is None:
            skipped.append(label)
        else:
            methods.append(row)
    # Coarse-to-fine: its mean regret per profile, and how many candidates it measures on average.
    searches = [_family(result, name, family)["coarse_to_fine"] for name in profiles]
    evaluations = [search["mean_evaluations"] for search in searches]
    row = None
    if all(value is not None for value in evaluations):
        detail = measurement_text(sum(evaluations) / len(evaluations))
        row = _method_row(SEARCH_LABEL, detail, [search["regret_db"]["mean"] for search in searches])
    if row is None:
        skipped.append(SEARCH_LABEL)
    else:
        methods.append(row)
    # The Stage 2 physics selector, on the same links, last.
    if selector_run is not None:
        methods.append(selector_row(selector_run, profiles, family, run["family_sizes"][family]))

    return FigureData(
        profiles=profiles,
        descriptions=tuple(receiver_description(name) for name in profiles),
        catalogs=catalogs,
        headroom_db=headroom,
        gate_db=gate_db,
        methods=tuple(methods),
        # The target is the analysis's mean-regret limit (the V2 plan's 0.05 dB by default).
        target_db=result["settings"]["mean_regret_limit_db"],
        benchmark_id=run["benchmark_id"],
        scenarios=run["family_sizes"][family],
        skipped=tuple(skipped),
    )


# ------------------------------------------------------------------ drawing helpers
def _figure_x(px: float) -> float:
    """A horizontal position in px from the figure's left edge, as a fraction of its width."""
    return px / FIGURE_WIDTH_PX


def _figure_y(px: float) -> float:
    """A vertical position in px from the figure's top edge, as a fraction of its height (from the bottom)."""
    return 1.0 - px / FIGURE_HEIGHT_PX


def _text(figure, x_px: float, y_px: float, text: str, font_px: float, color: str = INK, **options):
    """Write text at a position in px from the figure's top-left corner; returns the text object."""
    # Left-aligned and hanging from y_px unless the caller asks otherwise.
    options.setdefault("ha", "left")
    options.setdefault("va", "top")
    return figure.text(_figure_x(x_px), _figure_y(y_px), text, fontsize=pt(font_px), color=color, **options)


def _add_axes(figure, left_px: float, top_px: float, right_px: float, bottom_px: float):
    """Add a plot area given by its edges in px from the figure's top-left corner, with no frame or ticks."""
    # matplotlib wants (left, bottom, width, height) as fractions of the figure.
    box = (
        _figure_x(left_px),
        _figure_y(bottom_px),
        (right_px - left_px) / FIGURE_WIDTH_PX,
        (bottom_px - top_px) / FIGURE_HEIGHT_PX,
    )
    axes = figure.add_axes(box)
    # No frame: gridlines and the 0 dB line are drawn by hand.
    for spine in axes.spines.values():
        spine.set_visible(False)
    # Tick labels without tick marks, in the secondary ink.
    axes.tick_params(length=0, labelsize=pt(SMALL_FONT_PX), labelcolor=INK_SECONDARY)
    # Gridlines behind the data.
    axes.set_axisbelow(True)
    return axes


def _dashes() -> tuple[float, tuple[float, float]]:
    """The dash pattern of a reference line, in matplotlib's units (multiples of the line width)."""
    on_px, off_px = REFERENCE_DASHES_PX
    return (0.0, (on_px / REFERENCE_LINE_PX, off_px / REFERENCE_LINE_PX))


def rounded_top_bar(x_left: float, width: float, height: float, radius_x: float, radius_y: float, color: str) -> PathPatch:
    """A bar from y = 0 up to height, with its two top corners rounded and its base square.

    All sizes are in data units. The corner radius is given for each axis
    (radius_x along x, radius_y along y), so the corners look round on screen
    even though the two axes have different scales.
    """
    # A corner cannot be wider than half the bar, nor taller than the bar.
    rx = min(radius_x, width / 2)
    ry = min(radius_y, height)
    x_right = x_left + width
    # The outline, counter-clockwise from the bottom-left corner. Each rounded
    # corner is a quadratic curve whose control point is the sharp corner it replaces.
    vertices = [
        (x_left, 0.0),  # bottom-left corner (square)
        (x_right, 0.0),  # bottom-right corner (square)
        (x_right, height - ry),  # top-right corner: start of the curve
        (x_right, height),  # its control point
        (x_right - rx, height),  # its end
        (x_left + rx, height),  # top-left corner: start of the curve
        (x_left, height),  # its control point
        (x_left, height - ry),  # its end
        (x_left, 0.0),  # back to the start (closes the outline)
    ]
    codes = [
        DrawingPath.MOVETO,
        DrawingPath.LINETO,
        DrawingPath.LINETO,
        DrawingPath.CURVE3,
        DrawingPath.CURVE3,
        DrawingPath.LINETO,
        DrawingPath.CURVE3,
        DrawingPath.CURVE3,
        DrawingPath.CLOSEPOLY,
    ]
    return PathPatch(DrawingPath(vertices, codes), facecolor=color, edgecolor="none", zorder=2)


# ------------------------------------------------------------------ panels
def _draw_headroom(figure, data: FigureData) -> None:
    """Left panel: each profile's mean headroom, one bar per catalog, and the gate line."""
    _text(figure, HEADROOM_LEFT_PX, TITLE_TOP_PX, "The CTLE choice matters", TITLE_FONT_PX, weight="bold")
    _text(figure, HEADROOM_LEFT_PX, SUBTITLE_TOPS_PX[0], "Eye SNR gain of the best CTLE over the reference CTLE, dB", TEXT_FONT_PX, INK_SECONDARY)
    _text(
        figure,
        HEADROOM_LEFT_PX,
        SUBTITLE_TOPS_PX[1],
        f"Mean of {data.scenarios} links per receiver, for 3 catalog sizes",
        TEXT_FONT_PX,
        INK_SECONDARY,
    )
    axes = _add_axes(figure, HEADROOM_LEFT_PX, PLOT_TOP_PX, HEADROOM_RIGHT_PX, PLOT_BOTTOM_PX)
    width_px = HEADROOM_RIGHT_PX - HEADROOM_LEFT_PX
    height_px = PLOT_BOTTOM_PX - PLOT_TOP_PX

    # x: one data unit per profile, groups centered at 0, 1, 2, ...; the last
    # GATE_LABEL_ROOM_PX px on the right stay free for the gate line's label.
    count = len(data.profiles)
    x_per_px = count / (width_px - GATE_LABEL_ROOM_PX)
    x_min = -0.5
    x_max = x_min + width_px * x_per_px
    # y: 0 dB up to 15% above the highest bar, rounded up to half a dB, so the value labels fit.
    highest = max(max(values.values()) for values in data.headroom_db.values())
    y_max = max(0.5, math.ceil(highest * 1.15 * 2) / 2)
    y_per_px = y_max / height_px
    axes.set_xlim(x_min, x_max)
    axes.set_ylim(0.0, y_max)

    # Horizontal gridlines at round dB values, and the 0 dB line.
    axes.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    axes.yaxis.grid(True, color=GRID, linewidth=pt(HAIRLINE_PX))
    axes.axhline(0.0, color=BASELINE, linewidth=pt(HAIRLINE_PX), zorder=3)
    axes.set_xticks([])

    # Bar sizes in data units.
    bar = BAR_WIDTH_PX * x_per_px
    gap = BAR_GAP_PX * x_per_px
    group = len(data.catalogs) * bar + (len(data.catalogs) - 1) * gap
    for index, name in enumerate(data.profiles):
        # The group's bars, smallest catalog on the left.
        for slot, catalog in enumerate(data.catalogs):
            value = data.headroom_db[name][catalog]
            x_left = index - group / 2 + slot * (bar + gap)
            axes.add_patch(
                rounded_top_bar(x_left, bar, value, BAR_RADIUS_PX * x_per_px, BAR_RADIUS_PX * y_per_px, CATALOG_COLORS[catalog])
            )
            # Only the largest catalog's bar carries its value (selective labels).
            if slot == len(data.catalogs) - 1:
                axes.annotate(
                    f"{value:.2f}",
                    xy=(x_left + bar / 2, value),
                    xytext=(0, pt(4)),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=pt(TEXT_FONT_PX),
                    color=INK,
                )
        # Under the group: the profile's name and a short description of its receiver.
        axes.annotate(
            name,
            xy=(index, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -pt(8)),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=pt(LABEL_FONT_PX),
            color=INK,
        )
        axes.annotate(
            data.descriptions[index],
            xy=(index, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -pt(27)),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=pt(SMALL_FONT_PX),
            color=INK_SECONDARY,
        )

    # The gate: a dashed line across the groups, ending in its name and value.
    gate_end = count - 0.5
    axes.plot(
        [x_min, gate_end],
        [data.gate_db, data.gate_db],
        color=INK_SECONDARY,
        linewidth=pt(REFERENCE_LINE_PX),
        linestyle=_dashes(),
        zorder=4,
    )
    axes.annotate(
        f"Gate\n{data.gate_db:g} dB",
        xy=(gate_end, data.gate_db),
        xytext=(pt(6), 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=pt(SMALL_FONT_PX),
        color=INK_SECONDARY,
        linespacing=1.1,
    )

    # Legend above the plot, in one row: the catalog colors.
    handles = [Patch(facecolor=CATALOG_COLORS[catalog], edgecolor="none", label=CATALOG_LABELS[catalog]) for catalog in data.catalogs]
    axes.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0 + 10 / height_px),
        ncol=len(handles),
        frameon=False,
        borderpad=0.0,
        borderaxespad=0.0,
        handlelength=0.9,
        handleheight=0.9,
        handletextpad=0.5,
        columnspacing=1.4,
        fontsize=pt(SMALL_FONT_PX),
        labelcolor=INK_SECONDARY,
    )


def _draw_regrets(figure, data: FigureData) -> None:
    """Right panel: each method's mean regret (dot) and its range over the profiles (line), with the V2 target."""
    _text(figure, REGRET_LEFT_PX, TITLE_TOP_PX, "Ways to choose the CTLE", TITLE_FONT_PX, weight="bold")
    _text(figure, REGRET_LEFT_PX, SUBTITLE_TOPS_PX[0], "Eye SNR lost against the best CTLE, dB (lower is better)", TEXT_FONT_PX, INK_SECONDARY)
    _text(figure, REGRET_LEFT_PX, SUBTITLE_TOPS_PX[1], "Dot: mean over the receivers. Line: their range.", TEXT_FONT_PX, INK_SECONDARY)
    rows = len(data.methods)
    row_px = (PLOT_BOTTOM_PX - PLOT_TOP_PX) / rows

    # Row labels, left-aligned in a column: the method (ink) just above the
    # row's center line, and its measurements (secondary ink) just below.
    labels = []
    for row, method in enumerate(data.methods):
        center_px = PLOT_TOP_PX + (row + 0.5) * row_px
        labels.append(_text(figure, REGRET_LEFT_PX, center_px - 1, method.label, LABEL_FONT_PX, INK, va="bottom"))
        labels.append(_text(figure, REGRET_LEFT_PX, center_px + 1, method.detail, SMALL_FONT_PX, INK_SECONDARY, va="top"))
    # Measure the widest label, so the plot starts right after the column whatever the font.
    # The figure is drawn at PX_PER_INCH dots per inch, so one display pixel is one px.
    renderer = figure.canvas.get_renderer()
    widest_px = max(label.get_window_extent(renderer).width for label in labels)
    plot_left_px = REGRET_LEFT_PX + widest_px + REGRET_LABEL_GAP_PX
    axes = _add_axes(figure, plot_left_px, PLOT_TOP_PX, REGRET_RIGHT_PX, PLOT_BOTTOM_PX)

    # x: 0 dB up to the highest range end, rounded up to half a dB.
    highest = max(method.high_db for method in data.methods)
    x_max = max(0.5, math.ceil(highest * 2) / 2)
    axes.set_xlim(0.0, x_max)
    # y: one row per method, the first at the top.
    axes.set_ylim(rows - 0.5, -0.5)
    axes.set_yticks([])

    # Vertical gridlines at round dB values, and the 0 dB line.
    axes.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    axes.xaxis.grid(True, color=GRID, linewidth=pt(HAIRLINE_PX))
    axes.axvline(0.0, color=BASELINE, linewidth=pt(HAIRLINE_PX), zorder=1)
    axes.tick_params(axis="x", pad=pt(8))

    for row, method in enumerate(data.methods):
        # The range over the profiles, as a 2 px line with round ends.
        axes.plot([method.low_db, method.high_db], [row, row], color=DOT_COLOR, linewidth=pt(LINE_PX), solid_capstyle="round", zorder=3)
        # The mean, as a dot with a ring in the background color.
        axes.plot(
            [method.mean_db],
            [row],
            marker="o",
            markersize=pt(DOT_PX),
            markerfacecolor=DOT_COLOR,
            markeredgecolor=SURFACE,
            markeredgewidth=pt(DOT_RING_PX),
            linestyle="none",
            zorder=5,
        )
        # The mean's value, above and to the right of the dot.
        axes.annotate(
            f"{method.mean_db:.2f}",
            xy=(method.mean_db, row),
            xytext=(pt(7), pt(7)),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=pt(TEXT_FONT_PX),
            color=INK,
        )

    # The V2 target: a dashed vertical line, ending at the top in its name and value.
    axes.axvline(data.target_db, color=INK_SECONDARY, linewidth=pt(REFERENCE_LINE_PX), linestyle=_dashes(), zorder=4)
    axes.annotate(
        f"V2 target: ≤ {data.target_db:g} dB",
        xy=(data.target_db, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(pt(5), pt(20)),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=pt(TEXT_FONT_PX),
        color=INK,
    )
    axes.annotate(
        TARGET_COST_TEXT,
        xy=(data.target_db, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(pt(5), pt(4)),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=pt(SMALL_FONT_PX),
        color=INK_SECONDARY,
    )


def draw_figure(data: FigureData, path: str | Path) -> Path:
    """Draw both panels and the footer, and save the figure as a PNG; returns the path."""
    path = Path(path)
    with matplotlib.rc_context(STYLE):
        # Drawn at PX_PER_INCH dots per inch, so one display pixel is one layout px.
        figure = plt.figure(figsize=(FIGURE_WIDTH_PX / PX_PER_INCH, FIGURE_HEIGHT_PX / PX_PER_INCH), dpi=PX_PER_INCH)
        _draw_headroom(figure, data)
        _draw_regrets(figure, data)
        # The footer: what the numbers are, and what they are not.
        _text(
            figure,
            HEADROOM_LEFT_PX,
            FOOTER_TOP_PX,
            f"Simulated PAM4 links, not hardware measurements. Benchmark {data.benchmark_id}, Stage 1b extended family.",
            FOOTER_FONT_PX,
            INK_SECONDARY,
        )
        # Saved at DPI dots per inch: twice the layout resolution.
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=DPI)
        plt.close(figure)
    return path


# ------------------------------------------------------------------ command line
def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: analyze a Stage 1b run (and read a Stage 2 selector run) and draw the results figure."""
    parser = argparse.ArgumentParser(description="Draw the ML results figure of docs/RESULTS.md from a finished Stage 1b run.")
    parser.add_argument(
        "runs",
        type=Path,
        nargs="+",
        help="Stage 1b output directory; for a run split by profile, give every directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="PNG file to write (default: docs/figures/ml_results.png); an older file is replaced",
    )
    parser.add_argument(
        "--selector",
        type=Path,
        default=None,
        help="a finished Stage 2 selector run (ctle_v2_selector output folder): adds the physics selector's row",
    )
    args = parser.parse_args(argv)

    # Analyze the run with the Stage 1b analysis tool: nothing is measured again.
    result = analysis.analyze(analysis.load_stage1b_runs(args.runs))
    # A --quick run has too few scenarios to stand for the results.
    if result["run"]["quick"]:
        parser.error("this is a --quick run; draw the figure from a full Stage 1b run")
    # Take the numbers, with the selector run if one is given. A wrong folder (unfinished,
    # quick, other links) or missing numbers stop with a usage error before anything is drawn.
    try:
        selector_run = None if args.selector is None else load_selector_run(args.selector)
        data = collect_figure_data(result, selector_run)
    except ValueError as error:
        parser.error(str(error))
    draw_figure(data, args.output)
    # Say what was left out, if anything, then where the figure went.
    for label in data.skipped:
        print(f"Left out {label!r}: a profile has no value for it")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
