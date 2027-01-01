"""Pick the CTLE setting of one new simulated PAM4 link from one short recording.

The physics selector records 17,600 known symbols at four reference settings,
predicts the eye SNR of all 1,715 CTLE settings and picks the best one. To
show how good that pick is, this script also measures every one of the 1,715
settings on the same link with the benchmark's full evaluator (100,000
symbols each) and finds the true best. It prints:

* the link: its channel loss and whether it has crosstalk;
* the physics pick, its measured eye SNR and the symbols it used;
* the true best setting and its eye SNR;
* the fixed reference setting and its eye SNR.

The link is new: the continuous-link generator with its own seed (8000 by
default), apart from every link used to test or tune the selector.

Worker processes share the work: they build the selector's table of the 1,715
settings (in a receiver, that table would be stored with the CTLE design) and
measure every setting, while this process records the link and picks. It
takes about 75 seconds on a 4-core, 8-thread laptop.

Usage:

    python examples/pick_ctle.py
    python examples/pick_ctle.py --seed 8100 --receiver P4

Eye SNR is the CMIS minimum eye SNR in dB, as in the benchmark. The numbers
can differ slightly between machines (floating-point libraries), never by
much.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np

from serdes_sim import ctle_physics_baud_v2 as baud
from serdes_sim import ctle_physics_v2 as physics
from serdes_sim import ctle_v2_baud_rate_probe as probe
from serdes_sim import ctle_v2_validation_labels as labels
from serdes_sim import ctle_v2b_diagnostic as diag
from serdes_sim.ctle_benchmark_v2 import RECEIVER_PROFILES, CtleBenchmarkV2Config, CtleV2Evaluator

# Root seed of the example link: its link seed is 8001, used by no test, calibration, prior or probe link.
DEFAULT_SEED = 8000
# The benchmark's four receiver designs, in plain words.
RECEIVERS = {
    "P1": "a 6-tap FFE, Mueller-Muller clock recovery",
    "P2": "an 11-tap FFE, Mueller-Muller clock recovery",
    "P3": "a 16-tap FFE, Mueller-Muller clock recovery",
    "P4": "a 4-tap FFE and a 4-tap DFE, bang-bang clock recovery",
}
# Settings per worker task: large enough to keep the task overhead small, small enough to share the work evenly.
CHUNK = 40
# Math-library thread limits for the workers: one thread each, so they do not crowd each other out.
THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

# Per-process state of a worker: the settings, its evaluator, the prepared link and the catalog by ID.
_WORKER: dict[str, object] = {}


def example_link(config: CtleBenchmarkV2Config, seed: int = DEFAULT_SEED):
    """The example link: one new continuous link, refused if its seed belongs to a test, prior or probe link."""
    # One draw of the continuous generator: the same ranges as the test links, another seed.
    item = labels.label_scenarios(config, ("continuous",), 1, seed)[0]
    # The test, calibration and prior links must not be reused (their seeds are reserved).
    probe.check_links_apart([item], baud.PRIOR_COUNT)
    # Nor the probe links that checked the selector before its test.
    probe_seeds = set(range(probe.PROBE_SEED + 1, probe.PROBE_SEED + probe.PROBE_COUNT + 1))
    if item.scenario.seed in probe_seeds:
        raise ValueError(f"seed {seed} gives a probe link; choose another seed")
    return item


def start_worker(receiver: str, scenario, config: CtleBenchmarkV2Config) -> None:
    """Set up one worker (once per process): the settings, the full evaluator and the prepared link."""
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES[receiver], config)
    _WORKER["config"] = config
    _WORKER["evaluator"] = evaluator
    # Preparing draws the link's random streams; every setting is then measured on the same streams.
    _WORKER["prepared"] = evaluator.prepare(scenario)
    _WORKER["by_id"] = {candidate.candidate_id: candidate for candidate in diag.stage1b_catalog(config.shelf_zero)}


def model_rows(candidate_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows of the selector's table for some settings: transfer ratios and input, HF and crosstalk noise shapes.

    Each row depends only on its own setting, so rows built in pieces are the
    same as rows built in one piece.
    """
    by_id = _WORKER["by_id"]
    settings = physics.SelectorSettings()
    # The table builder needs the reference settings A, B and C among its settings: add any that are missing.
    reference_ids = (settings.reference_id, *settings.noise_reference_ids)
    missing = [candidate_id for candidate_id in reference_ids if candidate_id not in candidate_ids]
    piece = [by_id[candidate_id] for candidate_id in (*candidate_ids, *missing)]
    part = physics.build_catalog_model(piece, _WORKER["config"], settings)
    # Keep only the rows of the requested settings: they come first.
    count = len(candidate_ids)
    return part.transfer_ratios[:count], part.input_lags[:count], part.hf_lags[:count], part.crosstalk_lags[:count]


def assemble_model(catalog_ids: Sequence[str], parts: Sequence[tuple[np.ndarray, ...]]) -> physics.CatalogModel:
    """The selector's table of the whole catalog, from the pieces of model_rows (given in catalog order)."""
    settings = physics.SelectorSettings()
    catalog_ids = list(catalog_ids)
    return physics.CatalogModel(
        candidate_ids=tuple(catalog_ids),
        # Rows of the reference settings, in the whole catalog.
        reference_index=catalog_ids.index(settings.reference_id),
        noise_reference_indices=tuple(catalog_ids.index(candidate_id) for candidate_id in settings.noise_reference_ids),
        # The pieces, stacked row after row: (settings, frequency bins) and (settings, lags).
        transfer_ratios=np.concatenate([part[0] for part in parts]),
        input_lags=np.concatenate([part[1] for part in parts]),
        hf_lags=np.concatenate([part[2] for part in parts]),
        crosstalk_lags=np.concatenate([part[3] for part in parts]),
    )


def measure(candidate_ids: Sequence[str]) -> list[tuple[str, float]]:
    """Full-evaluator eye SNR (dB) of some settings on the worker's link; -inf for an invalid measurement."""
    evaluator = _WORKER["evaluator"]
    prepared = _WORKER["prepared"]
    by_id = _WORKER["by_id"]
    results = []
    for candidate_id in candidate_ids:
        # 50,000 training and 50,000 measured symbols, on the same streams for every setting.
        result = evaluator.evaluate(prepared, by_id[candidate_id])
        results.append((candidate_id, float(result.minimum_eye_snr_db) if result.valid else float("-inf")))
    return results


def physics_pick(item, receiver: str, config: CtleBenchmarkV2Config, model: physics.CatalogModel):
    """The physics selector's pick for the link: a recording of 17,600 known symbols, then every setting predicted."""
    by_id = {candidate.candidate_id: candidate for candidate in diag.stage1b_catalog(config.shelf_zero)}
    settings = physics.SelectorSettings()
    profile = RECEIVER_PROFILES[receiver]
    # The recording: known symbols at four reference settings, with the link's own noise and crosstalk.
    evaluator = CtleV2Evaluator(profile, config)
    prepared = evaluator.prepare(item.scenario)
    acquisition = physics.simulate_acquisition(evaluator, prepared, by_id, profile.timing, settings)
    # Pulse, noise and level fits, then the predicted eye SNR of every setting, and the best one.
    return physics.run_selector(acquisition, model, profile, config, settings)


def run(seed: int = DEFAULT_SEED, receiver: str = "P1", workers: int | None = None) -> dict[str, object]:
    """Pick the CTLE of the example link and measure every setting; returns the numbers that are printed.

    workers: processes that build the table and measure (default: CPU count
    minus one); 1 does all the work in this process.
    """
    if receiver not in RECEIVERS:
        raise ValueError(f"receiver must be one of {', '.join(RECEIVERS)}")
    # All CPUs but one by default: this process records the link and picks meanwhile.
    workers = max(1, (os.cpu_count() or 2) - 1) if workers is None else workers
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    start = time.perf_counter()
    # The benchmark's evaluator settings: the full evaluator with the least-squares trainer.
    config = CtleBenchmarkV2Config(trainer="ls")
    item = example_link(config, seed)
    catalog_ids = [candidate.candidate_id for candidate in diag.stage1b_catalog(config.shelf_zero)]
    # The catalog in pieces, one worker task each (in catalog order).
    chunks = [catalog_ids[k : k + CHUNK] for k in range(0, len(catalog_ids), CHUNK)]

    measured: dict[str, float] = {}
    if workers == 1:
        # Everything in this process, one piece after another (what the test uses).
        start_worker(receiver, item.scenario, config)
        model = assemble_model(catalog_ids, [model_rows(chunk) for chunk in chunks])
        prediction = physics_pick(item, receiver, config, model)
        for chunk in chunks:
            measured.update(measure(chunk))
    else:
        # Fresh worker processes on every system ("spawn"), so they read the thread limits when they start.
        for name in THREAD_LIMITS:
            os.environ.setdefault(name, "1")
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=context, initializer=start_worker, initargs=(receiver, item.scenario, config)
        ) as pool:
            # The table's pieces first (the pick needs all of them), then the measurements.
            part_futures = [pool.submit(model_rows, chunk) for chunk in chunks]
            measure_futures = [pool.submit(measure, chunk) for chunk in chunks]
            model = assemble_model(catalog_ids, [future.result() for future in part_futures])
            # The pick takes about a second; the workers keep measuring meanwhile.
            prediction = physics_pick(item, receiver, config, model)
            for future in measure_futures:
                measured.update(future.result())

    # The true best: the highest measured eye SNR over all settings.
    best_id = max(catalog_ids, key=lambda candidate_id: measured[candidate_id])
    return {
        "link_seed": item.scenario.seed,
        "loss_db": float(item.scenario.loss_db),
        "crosstalk": item.scenario.crosstalk is not None,
        "receiver": receiver,
        "settings": len(catalog_ids),
        # Symbols one full measurement uses: training plus measured.
        "symbols_per_measurement": config.adaptation_symbols + config.measurement_symbols,
        "symbols": int(prediction.acquisition_symbols),
        "chosen_id": prediction.chosen_id,
        "chosen_db": measured[prediction.chosen_id],
        "best_id": best_id,
        "best_db": measured[best_id],
        "reference_id": physics.REFERENCE_A_ID,
        "reference_db": measured[physics.REFERENCE_A_ID],
        "seconds": time.perf_counter() - start,
    }


def report(numbers: dict[str, object]) -> str:
    """The printed summary of run()'s numbers."""
    crosstalk = "with crosstalk from two neighbor links" if numbers["crosstalk"] else "without crosstalk"
    settings = numbers["settings"]
    # Symbols spent to find the true best: every setting measured once.
    search_millions = settings * numbers["symbols_per_measurement"] / 1e6
    below_best = numbers["best_db"] - numbers["chosen_db"]
    # Gain over the fixed setting, in words ("better" or "worse").
    gain = numbers["chosen_db"] - numbers["reference_db"]
    gain_words = f"{abs(gain):.2f} dB {'better' if gain >= 0 else 'worse'} than the fixed setting"
    lines = [
        f"Link: {numbers['loss_db']:.1f} dB channel loss at half the symbol rate, {crosstalk} (new link, seed {numbers['link_seed']})",
        f"Receiver {numbers['receiver']}: {RECEIVERS[numbers['receiver']]}",
        "",
        f"Physics pick   {numbers['chosen_id']:<20} {numbers['chosen_db']:6.2f} dB eye SNR, from {numbers['symbols']:,} known symbols",
        f"True best      {numbers['best_id']:<20} {numbers['best_db']:6.2f} dB, after measuring all {settings:,} settings "
        f"({search_millions:,.1f} million symbols)",
        f"Fixed setting  {numbers['reference_id']:<20} {numbers['reference_db']:6.2f} dB",
        "",
        f"The physics pick is {below_best:.2f} dB below the true best and {gain_words}.",
        f"Done in {numbers['seconds']:.0f} s.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Pick the CTLE setting of one new simulated PAM4 link from a short recording.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"root seed of the new link (default {DEFAULT_SEED})")
    parser.add_argument("--receiver", type=str.upper, choices=tuple(RECEIVERS), default="P1", help="receiver design (default P1)")
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: CPU count minus one)")
    args = parser.parse_args(argv)
    print("Recording the link, predicting every setting, and measuring all of them to check...", flush=True)
    print(report(run(args.seed, args.receiver, args.workers)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
