"""Tests for the ML results figure (examples/ml_results_figure.py).

The script lives in examples/, outside the package, so it is loaded from its
file. The data step is checked on a hand-made analysis and a hand-made Stage 2
selector run, where every expected number can be worked out by hand. The
drawing step is checked by writing a PNG. The command line is checked with the
analysis replaced by a fake, and once end to end: the real diagnostic writes a
small synthetic Stage 1b run (with a fake measure function), and the figure is
drawn from it.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

# The figure needs matplotlib, an optional dependency: skip these tests without it.
pytest.importorskip("matplotlib")

from serdes_sim import ctle_v2_selector as selector_diagnostic  # noqa: E402
from serdes_sim import ctle_v2b_diagnostic as diag  # noqa: E402
from serdes_sim.ctle_benchmark_v2 import CandidateEvaluationV2, CtleBenchmarkV2Config  # noqa: E402

# Load the script as a module named ml_results_figure. It must be in
# sys.modules before it runs, because its dataclasses look their module up there.
SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "ml_results_figure.py"
_SPEC = importlib.util.spec_from_file_location("ml_results_figure", SCRIPT)
figure = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = figure
_SPEC.loader.exec_module(figure)

# Row names of the right panel, top to bottom.
ALL_METHODS = ["Reference CTLE", "Best fixed CTLE", "One CTLE per loss level", "Coarse-to-fine search"]


# ------------------------------------------------------------------ a hand-made analysis
def _describe(mean):
    """A describe() result in which every statistic is the given mean (dB)."""
    return {"count": 24, "non_finite": 0, "mean": mean, "median": mean, "p95": mean, "min": mean, "max": mean}


def _profile(headroom, reference, constant, table, search, evaluations):
    """One profile of a hand-made analysis.

    headroom: the gate's mean headroom (dB) for the catalogs 125, 625 and 1715.
    reference, constant, table, search: the extended family's mean regrets (dB)
    of the reference CTLE, the best fixed CTLE, the loss table and coarse-to-fine.
    evaluations: coarse-to-fine's mean number of measured candidates.
    """
    return {
        "gate": {"mean_headroom_db": dict(zip(("125", "625", "1715"), headroom)), "pass": True},
        "families": {
            "extended": {
                "fixed_settings": {
                    "reference": _describe(reference),
                    "loo_constant": _describe(constant),
                    "loo_loss_table": _describe(table),
                },
                "coarse_to_fine": {"regret_db": _describe(search), "mean_evaluations": evaluations},
            }
        },
    }


def _analysis(quick=False, table_p4=0.4):
    """A hand-made analysis of two profiles, P1 and P4, with round numbers.

    table_p4 is P4's mean regret of the loss table (None or NaN: no value).
    """
    return {
        "run": {
            "benchmark_id": "ml-equalizer-3stage-sim-v2b",
            "quick": quick,
            "family_sizes": {"base": 24, "extended": 24, "stress": 24},
            "gate": {"gate_family": "extended", "gate_catalog": "1715", "gate_threshold_db": 0.5},
        },
        "settings": {"mean_regret_limit_db": 0.05},
        "profiles": {
            "P1": _profile((1.5, 2.5, 3.0), reference=3.0, constant=1.0, table=0.2, search=0.0, evaluations=112.0),
            "P4": _profile((0.5, 1.5, 2.0), reference=2.0, constant=0.6, table=table_p4, search=0.1, evaluations=104.0),
        },
    }


def _selector_run(quick=False, version=None, scenarios=24, p4=0.06, profiles=("P1", "P4")):
    """A hand-made Stage 2 selector run, as load_selector_run returns it.

    The gate design (four-setting) has an extended-family mean regret of
    0.02 dB for P1 and p4 dB for P4, over `scenarios` scenarios each.
    """
    means = {"P1": 0.02, "P4": p4}
    return {
        "manifest": {
            "diagnostic_version": selector_diagnostic.DIAGNOSTIC_VERSION if version is None else version,
            "quick": quick,
            "gate": {"design": "four-setting"},
            "acquisition_symbols": {"four-setting": 17600, "three-setting": 13200},
        },
        "summary": {
            "profiles": {
                name: {"four-setting": {"extended": {"scenarios": scenarios, "regret_db": _describe(means[name])}}}
                for name in profiles
            }
        },
    }


# ------------------------------------------------------------------ data
def test_collect_figure_data_takes_the_gate_and_the_baselines():
    """Bars are the gate's headroom; each row is the mean over the profiles, with their lowest and highest value."""
    data = figure.collect_figure_data(_analysis())
    # The profiles, their descriptions and the catalogs, in the analysis's order.
    assert data.profiles == ("P1", "P4")
    assert data.descriptions == ("6-tap FFE", "FFE + DFE")
    assert data.catalogs == ("125", "625", "1715")
    assert data.headroom_db["P4"] == {"125": 0.5, "625": 1.5, "1715": 2.0}
    # The two reference lines and the footer's facts.
    assert data.gate_db == 0.5 and data.target_db == 0.05
    assert data.benchmark_id == "ml-equalizer-3stage-sim-v2b" and data.scenarios == 24
    # Four rows, none skipped.
    assert [method.label for method in data.methods] == ALL_METHODS
    assert data.skipped == ()
    # Reference CTLE: P1 3.0 dB and P4 2.0 dB, so the mean is 2.5 dB.
    reference = data.methods[0]
    assert (reference.mean_db, reference.low_db, reference.high_db) == (2.5, 2.0, 3.0)
    # Coarse-to-fine: mean of 0.0 and 0.1 dB; (112 + 104) / 2 = 108 measurements, about 110.
    search = data.methods[-1]
    assert search.mean_db == pytest.approx(0.05)
    assert search.detail == "about 110 measurements"
    # The fixed choices measure one setting.
    assert data.methods[1].detail == "1 measurement"


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_a_method_without_a_value_for_every_profile_is_left_out(missing):
    """A loss table without a value for P4 (for example one scenario per loss) leaves its row out, by name."""
    data = figure.collect_figure_data(_analysis(table_p4=missing))
    assert [method.label for method in data.methods] == [name for name in ALL_METHODS if name != "One CTLE per loss level"]
    assert data.skipped == ("One CTLE per loss level",)


def test_collect_figure_data_rejects_a_missing_headroom_or_family():
    """A catalog without a headroom, or a gate family the run lacks, gives a clear ValueError."""
    result = _analysis()
    result["profiles"]["P1"]["gate"]["mean_headroom_db"]["625"] = None
    with pytest.raises(ValueError, match="no mean headroom for catalog 625"):
        figure.collect_figure_data(result)
    # The figure reads the gate family; a run without it cannot be drawn.
    result = _analysis()
    result["run"]["gate"]["gate_family"] = "stress"
    with pytest.raises(ValueError, match="no stress scenarios"):
        figure.collect_figure_data(result)


def test_the_physics_selector_row_comes_last():
    """With a selector run, its row follows the four baselines: mean of 0.02 and 0.06 dB, range 0.02 to 0.06 dB."""
    data = figure.collect_figure_data(_analysis(), _selector_run())
    assert [method.label for method in data.methods] == ALL_METHODS + [figure.SELECTOR_LABEL]
    row = data.methods[-1]
    assert (row.mean_db, row.low_db, row.high_db) == (pytest.approx(0.04), 0.02, 0.06)
    # The acquisition length of the gate design, then one training on the chosen setting.
    assert row.detail == "17,600 symbols + 1 measurement"


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"quick": True}, "quick"),  # a smoke run is not a result
        ({"version": "v2-stage1b-diagnostic-v1"}, "not a Stage 2 selector run"),  # another tool's folder
        ({"scenarios": 23}, "23 extended scenarios"),  # other links than the figure's
        ({"profiles": ("P1",)}, "no extended results for profile P4"),  # a profile is missing
        ({"p4": None}, "no mean regret"),  # a profile without a finite mean
    ],
)
def test_a_wrong_selector_run_is_refused(changes, message):
    """Each way a selector run can fail to match the figure gives a ValueError that says why."""
    with pytest.raises(ValueError, match=message):
        figure.collect_figure_data(_analysis(), _selector_run(**changes))


def test_load_selector_run_reads_both_files(tmp_path):
    """The manifest and the summary are read as written; a folder without them is refused."""
    run = _selector_run()
    for name in ("manifest", "summary"):
        (tmp_path / f"{name}.json").write_text(json.dumps(run[name]), encoding="utf-8")
    assert figure.load_selector_run(tmp_path) == run
    with pytest.raises(ValueError, match="no manifest.json"):
        figure.load_selector_run(tmp_path / "missing")


def test_measurement_text_rounds_large_means_to_tens():
    """One measurement is singular; small counts are whole numbers; counts from 20 up are rounded to tens."""
    assert figure.measurement_text(1) == "1 measurement"
    assert figure.measurement_text(1.2) == "1 measurement"
    assert figure.measurement_text(3) == "about 3 measurements"
    assert figure.measurement_text(108.0) == "about 110 measurements"
    assert figure.measurement_text(116.2) == "about 120 measurements"


def test_receiver_descriptions_follow_the_profiles():
    """FFE-only profiles are named by their length (pre + main + post taps); P4 by its DFE; unknown names get none."""
    assert [figure.receiver_description(name) for name in ("P1", "P2", "P3", "P4")] == [
        "6-tap FFE",
        "11-tap FFE",
        "16-tap FFE",
        "FFE + DFE",
    ]
    assert figure.receiver_description("P9") == ""


def test_rows_and_figure_data_are_validated():
    """Bad values are rejected with ValueError: empty text, bool, NaN, negative or unordered regrets, unknown catalogs."""
    good_row = figure.MethodRegret("Reference CTLE", "1 measurement", 1.0, 0.5, 2.0)
    for changes in (
        {"label": ""},  # nothing to draw
        {"mean_db": True},  # bool is not a number of dB
        {"mean_db": float("nan")},  # NaN cannot be drawn
        {"low_db": -0.1},  # a regret cannot be negative
        {"low_db": 1.5},  # the lowest profile is above the mean
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(good_row, **changes)
    good = figure.collect_figure_data(_analysis())
    for changes in (
        {"scenarios": True},  # bool is not a count
        {"scenarios": 0},  # at least one scenario
        {"catalogs": ("125", "999")},  # no color for this catalog
        {"headroom_db": {"P1": {"125": 1.0, "625": 1.0, "1715": float("inf")}, "P4": good.headroom_db["P4"]}},
        {"descriptions": ("6-tap FFE",)},  # one description for two profiles
        {"methods": ()},  # an empty right panel
        {"gate_db": float("nan")},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(good, **changes)
    # Lists given by the caller are stored as tuples.
    assert dataclasses.replace(good, skipped=["x"]).skipped == ("x",)


# ------------------------------------------------------------------ drawing
def test_rounded_top_bar_keeps_a_square_base_and_shrinks_large_corners():
    """The base corners sit at y = 0; a corner radius larger than the bar shrinks to half its width and its height."""
    patch = figure.rounded_top_bar(1.0, 0.2, 0.05, radius_x=0.5, radius_y=0.1, color="#000000")
    vertices = patch.get_path().vertices
    # Square base from x = 1.0 to 1.2.
    assert tuple(vertices[0]) == (1.0, 0.0) and tuple(vertices[1]) == (1.2, 0.0)
    # The top is at the bar's height.
    assert vertices[:, 1].max() == pytest.approx(0.05)
    # The top-right curve ends half a bar width to the left (rx = 0.1) and starts at y = 0 (ry = 0.05).
    assert tuple(vertices[4]) == pytest.approx((1.1, 0.05))
    assert tuple(vertices[2]) == pytest.approx((1.2, 0.0))


def test_draw_figure_writes_a_png_of_the_designed_size(tmp_path):
    """The PNG is written (creating its folder) at the layout size times DPI / PX_PER_INCH."""
    path = figure.draw_figure(figure.collect_figure_data(_analysis()), tmp_path / "figures" / "results.png")
    content = path.read_bytes()
    # The 8-byte PNG signature, then the width and height in the IHDR chunk (bytes 16 to 24, big-endian).
    assert content[:8] == b"\x89PNG\r\n\x1a\n"
    width = int.from_bytes(content[16:20], "big")
    height = int.from_bytes(content[20:24], "big")
    scale = figure.DPI / figure.PX_PER_INCH
    assert (width, height) == (figure.FIGURE_WIDTH_PX * scale, figure.FIGURE_HEIGHT_PX * scale)


# ------------------------------------------------------------------ command line
def _fake_analysis(monkeypatch, result, seen):
    """Replace the analysis tool's loader and analysis: the loader records its directories, analyze returns result."""

    def fake_load(paths):
        """Record the directories and return a stand-in run."""
        seen.extend(paths)
        return "run"

    def fake_analyze(run):
        """Return the hand-made analysis for the stand-in run."""
        assert run == "run"
        return result

    monkeypatch.setattr(figure.analysis, "load_stage1b_runs", fake_load)
    monkeypatch.setattr(figure.analysis, "analyze", fake_analyze)


def test_main_draws_every_directory_into_the_output(tmp_path, monkeypatch, capsys):
    """main() analyzes all the given directories as one run and writes the figure to --output."""
    seen = []
    _fake_analysis(monkeypatch, _analysis(), seen)
    output = tmp_path / "figure.png"
    assert figure.main(["run-p1p2", "run-p3p4", "--output", str(output)]) == 0
    assert seen == [Path("run-p1p2"), Path("run-p3p4")]
    assert output.exists()
    assert "Wrote" in capsys.readouterr().out


def test_main_adds_the_selector_row(tmp_path, monkeypatch):
    """--selector reads the folder and adds the physics row; the figure is drawn with it."""
    _fake_analysis(monkeypatch, _analysis(), [])
    folder = tmp_path / "selector"
    folder.mkdir()
    for name, content in _selector_run().items():
        (folder / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    # Keep the data the figure is drawn from.
    drawn = []
    original = figure.draw_figure
    monkeypatch.setattr(figure, "draw_figure", lambda data, path: drawn.append(data) or original(data, path))
    output = tmp_path / "figure.png"
    assert figure.main(["run", "--selector", str(folder), "--output", str(output)]) == 0
    assert drawn[0].methods[-1].label == figure.SELECTOR_LABEL
    assert output.exists()


def test_main_refuses_a_wrong_selector_folder(tmp_path, monkeypatch):
    """A folder without the selector's files stops with a usage error, and no figure is written."""
    _fake_analysis(monkeypatch, _analysis(), [])
    output = tmp_path / "figure.png"
    with pytest.raises(SystemExit):
        figure.main(["run", "--selector", str(tmp_path / "empty"), "--output", str(output)])
    assert not output.exists()


def test_main_refuses_a_quick_run(tmp_path, monkeypatch):
    """A --quick run stops with a usage error, and no figure is written."""
    _fake_analysis(monkeypatch, _analysis(quick=True), [])
    output = tmp_path / "figure.png"
    with pytest.raises(SystemExit):
        figure.main(["run", "--output", str(output)])
    assert not output.exists()


# ------------------------------------------------------------------ end to end
# Two losses with two scenarios each, so the leave-one-out loss table has a value.
END_TO_END_BASE_IDS = (
    "loss-12-skin-065-noise-low-xt-none",
    "loss-12-skin-065-noise-low-xt-icn3",
    "loss-28-skin-065-noise-low-xt-none",
    "loss-28-skin-065-noise-low-xt-icn3",
)


def _measure(profile, scenario, config):
    """Fake measure: the whole 1715 catalog, in catalog order, on a known surface.

    The score is 20 dB minus the squared code distance to the best codes
    (shelf, low, mid, high): (2, 1, 1, 1) at 12 dB loss and (2, 3, 1, 1) at 28 dB.
    """
    target = (2, 1, 1, 1) if scenario.loss_db < 20 else (2, 3, 1, 1)
    results = []
    for candidate in diag.stage1b_catalog(config.shelf_zero):
        distance = sum((code - goal) ** 2 for code, goal in zip(candidate.indices, target))
        snr = 20.0 - distance
        results.append(
            CandidateEvaluationV2(
                candidate_id=candidate.candidate_id,
                per_eye_snr_db=(snr, snr, snr),
                minimum_eye_snr_db=snr,
                training_mse=0.0,
                sampling_offset_ui=0.0,
                timing_locked=True,
                decision_errors=0,
                measured_symbols=1000,
            )
        )
    return tuple(results)


def test_main_on_a_synthetic_stage1b_run(tmp_path, capsys):
    """End to end on the real diagnostic's output: every number the figure reads exists and is as worked out by hand."""
    config = CtleBenchmarkV2Config(trainer="ls")
    wanted = set(END_TO_END_BASE_IDS) | {f"ext-{name}" for name in END_TO_END_BASE_IDS}
    scenarios = tuple(item for item in diag.diagnostic_scenarios(config) if item.scenario_id in wanted)
    run = tmp_path / "run"
    diag.run_diagnostic(run, profiles=("P1",), config=config, scenarios=scenarios, measure=_measure, progress=None)

    # The data step on the real analysis.
    data = figure.collect_figure_data(figure.analysis.analyze(figure.analysis.load_stage1b_runs([run])))
    assert data.profiles == ("P1",) and data.scenarios == 4
    assert [method.label for method in data.methods] == ALL_METHODS
    # The reference (0, 2, 2, 2) is 2^2 + 1 + 1 + 1 = 7 codes^2 from both targets: 7 dB of headroom with the
    # shelf (625 and 1715). Without the shelf (125, shelf code 0) the best is 2^2 = 4 dB below, so 3 dB.
    assert data.headroom_db["P1"] == pytest.approx({"125": 3.0, "625": 7.0, "1715": 7.0})
    means = {method.label: method.mean_db for method in data.methods}
    assert means["Reference CTLE"] == pytest.approx(7.0)
    # Leave one out, the best fixed CTLE is (2, 2, 1, 1), 1 dB from both targets; the loss table is exact.
    assert means["Best fixed CTLE"] == pytest.approx(1.0)
    assert means["One CTLE per loss level"] == pytest.approx(0.0)

    # The command line draws the same run.
    output = tmp_path / "figure.png"
    assert figure.main([str(run), "--output", str(output)]) == 0
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Left out" not in capsys.readouterr().out
