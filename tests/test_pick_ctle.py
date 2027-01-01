"""Tests for the example examples/pick_ctle.py (one new link: the physics pick against the true best).

The script lives in examples/, outside the package, so it is loaded from its
file. The full 1,715-setting catalog takes about a minute on many processes,
so the tests cut it to 54 settings (shelf 0 or 2, stage codes -2, 2 or 4,
with the reference settings A, B and C among them) and run in one process.

The printed numbers can differ slightly between machines (floating-point
libraries), so no test compares them with stored values. The tests check what
holds on every machine: the true best is the best of all measured settings,
the recording has 17,600 symbols, the link is the one its seed names, the
table built in pieces equals the table built in one piece (same process), and
the report shows every number.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from serdes_sim import ctle_physics_v2 as physics
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import CtleBenchmarkV2Config

# Load the script as a module named pick_ctle. It must be in sys.modules
# before it runs, so that functions defined in it can be found by name.
SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "pick_ctle.py"
_SPEC = importlib.util.spec_from_file_location("pick_ctle", SCRIPT)
pick = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pick
_SPEC.loader.exec_module(pick)

# The benchmark settings the example uses, and its full catalog.
CONFIG = CtleBenchmarkV2Config(trainer="ls")
CATALOG = diag.stage1b_catalog(CONFIG.shelf_zero)
# The 54-setting subset: shelf code 0 or 2, and every stage at code -2, 2 or 4.
SMALL = tuple(
    candidate
    for candidate in CATALOG
    if candidate.indices[0] in (0, 2) and all(code in (-2, 2, 4) for code in candidate.indices[1:])
)


@pytest.fixture
def small_catalog(monkeypatch):
    """Cut the catalog to the 54-setting subset wherever the example asks for it."""
    monkeypatch.setattr(diag, "stage1b_catalog", lambda shelf_zero: SMALL)
    return SMALL


def test_subset_holds_the_reference_settings():
    """The subset has 54 settings, among them the reference settings the selector records (A, B and C)."""
    ids = {candidate.candidate_id for candidate in SMALL}
    settings = physics.SelectorSettings()
    assert len(SMALL) == 54
    assert {settings.reference_id, *settings.noise_reference_ids} <= ids


def test_example_link_is_new_and_refuses_reserved_seeds():
    """The default link is seed 8001 from the continuous generator; probe and prior seeds are refused."""
    item = pick.example_link(CONFIG)
    assert item.scenario.seed == pick.DEFAULT_SEED + 1
    # The continuous links span 12 to 28 dB of channel loss.
    assert 12.0 <= item.scenario.loss_db <= 28.0
    # Root seed 7300 gives the first probe link (7301); 9100 the first prior link (9101).
    for reserved in (7300, 9100):
        with pytest.raises(ValueError):
            pick.example_link(CONFIG, reserved)


def test_table_in_pieces_equals_table_in_one_piece(small_catalog, monkeypatch):
    """The selector's table built in pieces (as the workers build it) equals build_catalog_model's, exactly."""
    item = pick.example_link(CONFIG)
    pick.start_worker("P1", item.scenario, CONFIG)
    ids = [candidate.candidate_id for candidate in small_catalog]
    # Pieces of 10 settings: most hold none of the reference settings, so the missing ones must be added.
    pieces = [ids[k : k + 10] for k in range(0, len(ids), 10)]
    model = pick.assemble_model(ids, [pick.model_rows(piece) for piece in pieces])
    whole = physics.build_catalog_model(small_catalog, CONFIG, physics.SelectorSettings())
    assert model.candidate_ids == whole.candidate_ids
    assert model.reference_index == whole.reference_index
    assert model.noise_reference_indices == whole.noise_reference_indices
    # Same process, same arithmetic: the arrays are equal bit for bit.
    for name in ("transfer_ratios", "input_lags", "hf_lags", "crosstalk_lags"):
        assert np.array_equal(getattr(model, name), getattr(whole, name)), name


def test_run_picks_near_the_true_best(small_catalog):
    """One in-process run on the subset: the numbers are consistent, and the pick is close to the true best."""
    numbers = pick.run(receiver="P1", workers=1)
    assert numbers["link_seed"] == pick.DEFAULT_SEED + 1
    assert numbers["settings"] == 54
    # The four-setting recording: 17,600 known symbols.
    assert numbers["symbols"] == 17_600
    assert numbers["symbols_per_measurement"] == 100_000
    # The chosen, best and reference settings are real settings with finite eye SNRs.
    ids = {candidate.candidate_id for candidate in small_catalog}
    assert {numbers["chosen_id"], numbers["best_id"], numbers["reference_id"]} <= ids
    for key in ("chosen_db", "best_db", "reference_db"):
        assert math.isfinite(numbers[key])
    # The true best is the best measured setting, so neither the pick nor the fixed setting can beat it.
    assert numbers["best_db"] >= numbers["chosen_db"]
    assert numbers["best_db"] >= numbers["reference_db"]
    # The pick is close to the best: a loose bound, so small differences between machines do not matter.
    assert numbers["best_db"] - numbers["chosen_db"] < 0.5
    assert numbers["seconds"] > 0


def test_run_rejects_bad_arguments():
    """An unknown receiver or a worker count that is not a positive integer is refused before any work."""
    with pytest.raises(ValueError, match="receiver"):
        pick.run(receiver="P5")
    for workers in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match="workers"):
            pick.run(workers=workers)


def _numbers(gain_db: float) -> dict[str, object]:
    """Hand-made run() numbers: a pick 0.03 dB below the best, and gain_db above the fixed setting."""
    return {
        "link_seed": 8001,
        "loss_db": 15.92,
        "crosstalk": True,
        "receiver": "P4",
        "settings": 1715,
        "symbols_per_measurement": 100_000,
        "symbols": 17_600,
        "chosen_id": "ctle-S1-L0-M2-H3",
        "chosen_db": 16.75,
        "best_id": "ctle-S1-L0-M4-H0",
        "best_db": 16.78,
        "reference_id": "ctle-S0-L2-M2-H2",
        "reference_db": 16.75 - gain_db,
        "seconds": 61.2,
    }


def test_report_shows_every_number():
    """The report names the link, the receiver, the three settings with their eye SNRs and the symbol counts."""
    text = pick.report(_numbers(1.08))
    assert "15.9 dB channel loss" in text and "with crosstalk" in text and "seed 8001" in text
    assert "Receiver P4: a 4-tap FFE and a 4-tap DFE, bang-bang clock recovery" in text
    assert "ctle-S1-L0-M2-H3" in text and "17,600 known symbols" in text
    assert "all 1,715 settings (171.5 million symbols)" in text
    assert "0.03 dB below the true best and 1.08 dB better than the fixed setting" in text
    assert "Done in 61 s." in text
    # A pick below the fixed setting says "worse", not a negative "better".
    assert "0.20 dB worse than the fixed setting" in pick.report(_numbers(-0.2))


def test_main_prints_the_report(monkeypatch, capsys):
    """The command line passes its arguments to run() (receiver in any case) and prints the report."""
    seen = []

    def fake_run(seed, receiver, workers):
        """Stand-in for run(): records its arguments and returns hand-made numbers."""
        seen.append((seed, receiver, workers))
        return _numbers(1.08)

    monkeypatch.setattr(pick, "run", fake_run)
    assert pick.main(["--seed", "8100", "--receiver", "p4", "--workers", "3"]) == 0
    assert seen == [(8100, "P4", 3)]
    assert "True best      ctle-S1-L0-M4-H0" in capsys.readouterr().out
