"""Tests for the README's lead figure (examples/selection_cost_figure.py).

The script lives in examples/, outside the package, so it is loaded from its
file. The data step is checked on a hand-made Stage 3 run folder, where every
expected number can be worked out by hand; the guards are checked on folders
that must be refused (a quick run, another tool's run, a missing receiver).
The drawing step and the command line are checked by writing a PNG.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

# The figure needs matplotlib, an optional dependency: skip these tests without it.
pytest.importorskip("matplotlib")

# Load the script as a module named selection_cost_figure. It must be in
# sys.modules before it runs, because its dataclasses look their module up there.
SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "selection_cost_figure.py"
_SPEC = importlib.util.spec_from_file_location("selection_cost_figure", SCRIPT)
figure = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = figure
_SPEC.loader.exec_module(figure)

# Hand-made numbers for the four receivers P1..P4: symbols before the choice and mean regret (dB).
PHYSICS_SYMBOLS = (17_600, 17_600, 17_600, 17_600)
PHYSICS_REGRET = (0.02, 0.04, 0.03, 0.07)
FAST_SYMBOLS = (1_000_000, 1_100_000, 1_200_000, 1_300_000)
FAST_REGRET = (0.10, 0.08, 0.09, 0.19)
LONG_SYMBOLS = (10_000_000, 11_000_000, 12_000_000, 11_000_000)
LONG_REGRET = (0.05, 0.01, 0.00, 0.14)


def _profile(index: int) -> dict:
    """One receiver's part of a hand-made summary.json, with only the keys the figure reads."""
    return {
        "symbols": {"physics": PHYSICS_SYMBOLS[index], "fast_search": FAST_SYMBOLS[index], "full_search": LONG_SYMBOLS[index]},
        "checks": {"physics": {"regret_db": {"mean": PHYSICS_REGRET[index]}}},
        "tasks": {"search": {"fast_regret_db": {"mean": FAST_REGRET[index]}, "full_regret_db": {"mean": LONG_REGRET[index]}}},
    }


def _write_run(folder: Path, *, version: str = figure.DIAGNOSTIC_VERSION, quick: bool = False, profiles=figure.PROFILES) -> Path:
    """Write a hand-made Stage 3 run folder (manifest.json and summary.json); returns the folder."""
    folder.mkdir(parents=True)
    manifest = {"diagnostic_version": version, "quick": quick}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # Each requested receiver gets the numbers at its index in figure.PROFILES.
    summary = {"profiles": {name: _profile(figure.PROFILES.index(name)) for name in profiles}}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return folder


def test_load_points_reads_each_method_per_receiver(tmp_path):
    """Each method gets its four receivers' numbers, in order, from the right keys of summary.json."""
    points = figure.load_points(_write_run(tmp_path / "run"))
    # Physics first, then the fast search, then the long search (the color order).
    assert [point.key for point in points] == ["physics", "fast_search", "long_search"]
    physics, fast, long = points
    assert physics.symbols == PHYSICS_SYMBOLS and physics.regret_db == PHYSICS_REGRET
    assert fast.symbols == FAST_SYMBOLS and fast.regret_db == FAST_REGRET
    assert long.symbols == LONG_SYMBOLS and long.regret_db == LONG_REGRET
    # The dot is the plain mean over the four receivers.
    assert physics.regret_mean == pytest.approx(0.04)
    assert fast.symbols_mean == pytest.approx(1_150_000)
    assert long.regret_mean == pytest.approx(0.05)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"quick": True}, "quick run"),
        ({"version": "v2-stage2-selector-v1"}, "not a Stage 3"),
        ({"profiles": ("P1", "P2", "P3")}, "P4"),
    ],
)
def test_load_points_refuses_the_wrong_run(tmp_path, options, message):
    """A quick run, another tool's run or a run without every receiver is refused: its numbers would mislead."""
    with pytest.raises(ValueError, match=message):
        figure.load_points(_write_run(tmp_path / "run", **options))


@pytest.mark.parametrize(
    "symbols, regrets",
    [
        ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),  # one receiver missing
        ((1.0, 2.0, 3.0, 0.0), (0.0, 0.0, 0.0, 0.0)),  # zero symbols cannot go on a log axis
        ((1.0, 2.0, 3.0, 4.0), (0.0, 0.0, 0.0, -0.1)),  # a regret below 0 is impossible
        ((1.0, 2.0, 3.0, 4.0), (0.0, 0.0, 0.0, float("nan"))),  # not a number
        ((1.0, 2.0, 3.0, 4.0), (0.0, 0.0, 0.0, True)),  # a bool is not a number here
    ],
)
def test_method_point_rejects_bad_values(symbols, regrets):
    """MethodPoint refuses values that cannot be drawn honestly."""
    with pytest.raises(ValueError):
        figure.MethodPoint("x", "X", symbols, regrets)


def test_symbols_text_rounds_like_the_labels():
    """Below a million the count is exact; from 1 to 10 million one decimal; above that whole millions."""
    def point(symbols):
        """A point whose four receivers all use the given number of symbols."""
        return figure.MethodPoint("x", "X", (symbols,) * 4, (0.0,) * 4)

    assert figure.symbols_text(point(17_600)) == "17,600 symbols"
    assert figure.symbols_text(point(1_160_731)) == "about 1.2 million symbols"
    assert figure.symbols_text(point(10_979_062)) == "about 11 million symbols"


def test_main_draws_a_png(tmp_path, capsys):
    """The command line prints the numbers behind the figure and writes a PNG."""
    output = tmp_path / "figure.png"
    assert figure.main([str(_write_run(tmp_path / "run")), "--output", str(output)]) == 0
    # A PNG file starts with these eight bytes.
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    printed = capsys.readouterr().out
    assert "Physics selector: 17,600 symbols" in printed
    assert "mean 0.040" in printed
