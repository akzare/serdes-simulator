"""Development probe for the Stage 5 ML gate: baud-rate physics on new links, scored by the oracle.

The question (a rough probe by the user, rewritten here on the production
code): can physics pick the CTLE without the A/2 record? This tool runs the
ML gate's designs (ctle_v2_ml_gate.DESIGNS: baud-rate, baud-rate-13200,
a-only and four-setting) on new continuous links and scores every choice
against the oracle: the same figure of merit with the link's true pulses and
noise. It needs no labels, so it can run on links that the gate never sees.

Its links are apart from everything else: seed 7300 (scenario seeds 7301
onwards, IDs 'probe-01', ...), while the 80 validation scenarios use 2028-2059
(continuous) and 1 (the fixed Stage 1b lists, stress-drift included), the
Stage 3 calibration 5001-5024 and the baud-rate priors 9101-9164. The tool
refuses links whose seeds overlap those.

Uses (V2 plan, section 9.2):

* check the baud-rate selector before the gate, outside the 80;
* develop the later P4 step outside the 80: --scales 1,2,4 repeats every
  design with 2x and 4x longer records ('four-setting-x2', ...).

Regret here is the oracle's best value minus the oracle's value of the
chosen candidate (dB). It measures the estimation error only; the figure of
merit's own model error (below 0.003 dB in Stage 2) is not in it.

Usage (the output directory must not exist yet):

    python -m serdes_sim.ctle_v2_baud_rate_probe --output <new folder>

Each finished link is kept in '<output>.checkpoint'; after a stop, repeat the
same command with --resume.
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import scipy

from . import __version__
from . import ctle_physics_baud_v2 as baud
from . import ctle_physics_v2 as physics
from . import ctle_v2_diagnostic as stage1a
from . import ctle_v2_fast_diagnostic as fd
from . import ctle_v2_ml_gate as gate
from . import ctle_v2_selector as selector
from . import ctle_v2_validation_labels as labels
from . import ctle_v2b_diagnostic as diag
from .ctle_benchmark_v2 import RECEIVER_PROFILES, CtleBenchmarkV2Config
from .ctle_v2_checkpoint import Checkpoint

# Version of this probe's links, metrics and report.
PROBE_VERSION = "v2-baud-rate-probe-v1"

# Default quick output (a full run needs --output, so it never lands in data/ by accident).
DEFAULT_QUICK_OUTPUT = Path("data/ml_equalizer/v2-baud-rate-probe-quick")

# The probe links: new continuous scenarios, apart from the validation, calibration and prior links.
PROBE_COUNT = 24
PROBE_SEED = 7300
PROBE_PREFIX = "probe"

# Regret thresholds counted in the report (dB): the plan's p95 bar and its failure bar.
REGRET_COUNT_DB = (0.2, 0.5)

# Quick mode: two links, two profiles and a small prior, to check the command.
QUICK_COUNT = 2
QUICK_PROFILES = ("P1", "P4")

# Columns of probe.csv: one row per profile, link and design.
PROBE_FIELDS = (
    "profile",
    "link_id",
    "loss_db",
    "skin_fraction",
    "aggressors",
    "design",
    "scale",
    "acquisition_symbols",
    "chosen_id",
    "oracle_best_id",
    "regret_db",
    "gap_to_reference_db",
    "half_sample_error",
    "offset_b_ui",
    "offset_b_true_ui",
    "offset_c_ui",
    "offset_c_true_ui",
)


# ------------------------------------------------------------------ links
def probe_links(config: CtleBenchmarkV2Config, count: int = PROBE_COUNT, seed: int = PROBE_SEED) -> tuple:
    """The probe links: new continuous scenarios (another seed), renamed 'probe-01', 'probe-02', ...

    The Stage 2 continuous generator draws them, from the same ranges as the
    validation family but with other values and seeds.
    """
    items = labels.label_scenarios(config, ("continuous",), count, seed)
    # New IDs, so a probe link can never be mistaken for a validation scenario ('cont-..').
    return tuple(replace(item, scenario_id=f"{PROBE_PREFIX}-{k + 1:02d}") for k, item in enumerate(items))


def reserved_seeds(prior_count: int) -> dict[str, set[int]]:
    """Scenario seeds the probe must not reuse: the validation, calibration and prior families'.

    A scenario's noise and data streams derive from its seed, so a probe link
    with a validation seed would share that scenario's random numbers.
    """
    # The continuous generator gives scenario k the seed family seed + k + 1.
    return {
        "validation (continuous)": set(range(labels.DEFAULT_SEED + 1, labels.DEFAULT_SEED + labels.DEFAULT_COUNT + 1)),
        # Every Stage 1a and 1b scenario (extended and stress-drift included) uses the Stage 1a root seed.
        "validation (Stage 1b lists)": {stage1a.ROOT_SEED},
        "Stage 3 calibration": set(range(fd.CALIBRATION_SEED + 1, fd.CALIBRATION_SEED + fd.CALIBRATION_COUNT + 1)),
        "baud-rate prior": set(range(baud.PRIOR_SEED + 1, baud.PRIOR_SEED + prior_count + 1)),
    }


def check_links_apart(links: Sequence, prior_count: int) -> None:
    """Refuse probe links whose scenario seeds are those of another family (ValueError)."""
    seeds = {item.scenario.seed for item in links}
    for family, used in reserved_seeds(prior_count).items():
        # The seeds this family and the probe links have in common (the first few go in the message).
        shared = sorted(seeds & used)
        if shared:
            raise ValueError(f"probe links reuse the seeds of the {family} family: {shared[:5]}")


def scaled_designs(designs: dict, scales: Sequence[int]) -> dict:
    """Every design at every scale of its recorded segments: 'name' at scale 1, 'name-x2' at scale 2, ...

    The rounds and the settle stay; only the recorded symbols per visit are
    multiplied, so a scale of 2 doubles the recorded samples of every setting.
    """
    out = {}
    for scale in scales:
        # A scale is a positive integer (True is not 1 here).
        if isinstance(scale, bool) or not isinstance(scale, int) or scale < 1:
            raise ValueError("scales must be positive integers")
        for name, design in designs.items():
            # The same design with `scale` times the recorded symbols per visit.
            settings = replace(design.settings, segment_symbols=design.settings.segment_symbols * scale)
            # Scale 1 keeps the gate's name and role, so the probe and the gate report the same designs.
            label = name if scale == 1 else f"{name}-x{scale}"
            role = design.role if scale == 1 else f"{design.role}, records x{scale}"
            out[label] = gate.Design(settings, design.method, role)
    return out


# ----------------------------------------------------------------- scoring
def probe_rows(
    outcome: gate.ScenarioOutcome,
    item,
    profile: str,
    catalog_ids: Sequence[str],
    designs: dict,
    scales: dict,
    config: CtleBenchmarkV2Config,
) -> list[dict[str, object]]:
    """probe.csv rows of one link and profile: one per design, scored by the oracle.

    scales maps each design name to its record-length scale.
    """
    # The oracle's figure of merit of every candidate (catalog order) and its best candidate.
    oracle = outcome.oracle_db[profile]
    best_column = int(np.argmax(oracle))
    # The simulator's truth of the references under this profile's clock rule.
    truth = outcome.truths[RECEIVER_PROFILES[profile].timing]
    results = outcome.profiles[profile]
    # Regret of the unscaled four-setting design, for the paired gap.
    reference = fd.regret_db(oracle, results[gate.REFERENCE_DESIGN].prediction.chosen_index)
    rows = []
    for name in designs:
        result = results[name]
        # Regret against the oracle: its best value minus its value of the chosen candidate (dB).
        regret = fd.regret_db(oracle, result.prediction.chosen_index)
        row = {
            "profile": profile,
            "link_id": item.scenario_id,
            "loss_db": item.scenario.loss_db,
            "skin_fraction": item.scenario.skin_fraction,
            "aggressors": selector.aggressor_kind(item.scenario),
            "design": name,
            "scale": scales[name],
            "acquisition_symbols": result.prediction.acquisition_symbols,
            "chosen_id": result.prediction.chosen_id,
            "oracle_best_id": catalog_ids[best_column],
            "regret_db": regret,
            # The paired gap to four-setting (NaN if either choice has no finite regret).
            "gap_to_reference_db": regret - reference if np.isfinite(regret) and np.isfinite(reference) else float("nan"),
        }
        # The half-UI error and the fitted and true lock offsets, as in the gate's choices.csv.
        row.update(gate.estimate_columns(result, truth, config))
        rows.append(row)
    return rows


def summarize(rows: Sequence[dict], profiles: Sequence[str], designs: Sequence[str]) -> dict[str, object]:
    """Per profile and design: regret against the oracle, the gap to four-setting, and the estimate errors."""
    summary: dict[str, object] = {"profiles": {}}
    for profile in profiles:
        per_design = {}
        for design in designs:
            # The rows of this profile and design, one per link.
            mine = [row for row in rows if row["profile"] == profile and row["design"] == design]
            if not mine:
                continue
            regrets = np.array([row["regret_db"] for row in mine], dtype=float)
            # Regret, its interval over links, the counts above the plan's bars, the gap and the estimate errors.
            per_design[design] = {
                "links": len(mine),
                "acquisition_symbols": int(mine[0]["acquisition_symbols"]),
                "regret_db": stage1a.describe(regrets),
                "regret_interval": fd.mean_interval(regrets),
                "regret_above_db": {f"{limit:g}": int(np.sum(regrets > limit)) for limit in REGRET_COUNT_DB},
                "gap_interval": fd.mean_interval([row["gap_to_reference_db"] for row in mine]),
                "half_sample_error": stage1a.describe([row["half_sample_error"] for row in mine]),
                "offset_error_b_ui": gate.offset_error_stats(mine, "b"),
                "offset_error_c_ui": gate.offset_error_stats(mine, "c"),
            }
        summary["profiles"][profile] = per_design
    return summary


def render_report(summary: dict, manifest: dict) -> str:
    """report.md: regret against the oracle per profile and design, the estimate errors and the prior."""
    # Number formatting shared with the other V2 reports ("n/a" for a missing value).
    fmt = stage1a._fmt
    interval = fd._interval_text
    lines = [
        "# Baud-rate probe: the ML gate's designs on new links",
        "",
        f"Probe `{manifest['probe_version']}`, baud-rate selector `{manifest['baud_selector_version']}`"
        + (" (**quick run: not for analysis**)" if manifest["quick"] else "")
        + ".",
        "",
        f"{manifest['links']['count']} continuous links (seed {manifest['links']['seed']}), none of them a validation, "
        "calibration or prior link. Regret: the oracle's best minus the oracle's value of the chosen candidate, in dB "
        "(the estimation error only). Intervals: 95% t-intervals over links. `Gap`: the paired difference to `four-setting`.",
        "",
    ]
    # One table per profile: every design over all probe links.
    for profile, designs in summary["profiles"].items():
        lines += [
            f"## {profile}",
            "",
            "| Design | Symbols | Mean regret | p95 | Max | > 0.2 dB | > 0.5 dB | Gap to four-setting | Half-UI error median | Offset error B / C (UI) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for design, row in designs.items():
            regret = row["regret_db"]
            lines.append(
                f"| {design} | {row['acquisition_symbols']:,} | {interval(row['regret_interval'])} | {fmt(regret['p95'], 3)} "
                f"| {fmt(regret['max'], 3)} | {row['regret_above_db']['0.2']} | {row['regret_above_db']['0.5']} "
                f"| {interval(row['gap_interval'])} | {fmt(row['half_sample_error']['median'], 6)} "
                f"| {fmt(row['offset_error_b_ui']['mean'], 4)} / {fmt(row['offset_error_c_ui']['mean'], 4)} |"
            )
        lines.append("")
    # The priors, from the prior links only (offsets in UI).
    prior = manifest["prior"]
    lines += [
        "## Prior",
        "",
        f"From {prior['links']} continuous links (seed {manifest['prior_seed']}).",
        "",
        "| Rule | Scale | Offset B mean / std (UI) | Offset C mean / std (UI) |",
        "|---|---|---|---|",
    ]
    for rule, value in prior["rules"].items():
        means, spreads = value["offset_mean_ui"], value["offset_std_ui"]
        lines.append(f"| {rule} | {fmt(value['scale'], 1)} | {fmt(means[0], 4)} / {fmt(spreads[0], 4)} | {fmt(means[1], 4)} / {fmt(spreads[1], 4)} |")
    lines += ["", "Per-link rows: `probe.csv`. Every number: `summary.json`. The prior: `prior.json`.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------- run
def run_probe(
    output_dir: str | Path,
    count: int = PROBE_COUNT,
    seed: int = PROBE_SEED,
    profiles: Sequence[str] = tuple(RECEIVER_PROFILES),
    scales: Sequence[int] = (1,),
    workers: int = 1,
    quick: bool = False,
    evaluate: gate.Evaluate = gate.evaluate_scenario,
    progress: Callable[[str], None] | None = print,
    resume: bool = False,
    prior: baud.BaudRatePrior | None = None,
    config: CtleBenchmarkV2Config | None = None,
) -> dict[str, object]:
    """Run the probe and write probe.csv, prior.json, manifest.json, summary.json and report.md.

    config defaults to the labels' evaluator settings (the Stage 1b
    benchmark with LS). The prior is built from the prior links unless
    given (tests pass a small one).
    """
    output_dir = Path(output_dir)
    # Fail before any work if the results could not be written.
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    # Known, distinct profiles, and positive integer counts.
    profiles = tuple(profiles)
    if not profiles or len(set(profiles)) != len(profiles) or any(p not in RECEIVER_PROFILES for p in profiles):
        raise ValueError(f"profiles must be distinct names from {tuple(RECEIVER_PROFILES)}")
    for name, value in (("count", count), ("workers", workers)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    # Scale 1 (the gate's own designs) is always run: the gaps are paired with its four-setting design.
    scales = tuple(scales)
    if 1 not in scales or len(set(scales)) != len(scales):
        raise ValueError("scales must be distinct and include 1 (the gate's designs)")
    # The labels' evaluator settings: the Stage 1b benchmark with the LS trainer.
    config = CtleBenchmarkV2Config(trainer=gate.LABEL_TRAINER) if config is None else config
    # The designs at every scale, and the scale of each design.
    designs = scaled_designs(gate.DESIGNS, scales)
    scale_of = {}
    for scale in scales:
        for name in gate.DESIGNS:
            scale_of[name if scale == 1 else f"{name}-x{scale}"] = scale

    # The links, apart from every other family.
    prior_count = gate.QUICK_PRIOR_COUNT if quick else baud.PRIOR_COUNT
    links = probe_links(config, QUICK_COUNT if quick else count, seed)
    check_links_apart(links, prior_count)
    # The 1,715-candidate catalog; the oracle's values come in this order.
    catalog = diag.stage1b_catalog(config.shelf_zero)
    catalog_ids = [candidate.candidate_id for candidate in catalog]
    # The priors, from the prior links only (the gate's).
    if prior is None:
        if progress is not None:
            progress(f"building the prior from {prior_count} links (seed {baud.PRIOR_SEED})")
        by_id = {candidate.candidate_id: candidate for candidate in catalog}
        prior = baud.build_prior(config, by_id, gate.DESIGNS[gate.GATE_DESIGN].settings, baud.prior_links(config, prior_count))

    # Versions, settings and links needed to reproduce the probe.
    manifest = {
        "probe_version": PROBE_VERSION,
        "baud_selector_version": baud.BAUD_SELECTOR_VERSION,
        "selector_version": physics.SELECTOR_VERSION,
        "ml_gate_version": gate.DIAGNOSTIC_VERSION,
        "simulator_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "quick": quick,
        "profiles": list(profiles),
        "evaluator_config": asdict(config),
        "links": {"count": len(links), "seed": seed, "ids": [item.scenario_id for item in links]},
        "link_scenarios": [labels.scenario_metadata(item) for item in links],
        "scales": list(scales),
        "designs": {
            name: {"settings": asdict(design.settings), "method": design.method, "role": design.role}
            for name, design in designs.items()
        },
        "acquisition_symbols": {name: physics.acquisition_symbols(design.settings) for name, design in designs.items()},
        "prior": prior.summary(),
        "prior_seed": baud.PRIOR_SEED,
    }
    # The manifest is the checkpoint's fingerprint (it lists the links).
    checkpoint = Checkpoint.open(output_dir, diag.json_ready(manifest), resume)
    # Outcomes kept by an earlier, stopped run of the same command (empty for a new run).
    finished = checkpoint.load()
    outcomes: dict[str, gate.ScenarioOutcome] = {}
    start = time.perf_counter()

    def record(item, outcome: gate.ScenarioOutcome) -> None:
        """Keep one link's outcome and print its progress line."""
        # A damaged or foreign checkpoint would give another object or another link.
        if not isinstance(outcome, gate.ScenarioOutcome) or outcome.scenario_id != item.scenario_id:
            raise ValueError(f"{checkpoint.folder}: task {item.scenario_id!r} does not hold its own outcome")
        outcomes[item.scenario_id] = outcome
        if progress is None:
            return
        # The gate design's regret against the oracle, per profile.
        text = ", ".join(
            f"{profile} {fd.regret_db(outcome.oracle_db[profile], outcome.profiles[profile][gate.GATE_DESIGN].prediction.chosen_index):.3f}"
            for profile in profiles
        )
        minutes = (time.perf_counter() - start) / 60
        progress(f"[{len(outcomes)}/{len(links)}] {item.scenario_id}: {gate.GATE_DESIGN} regret {text} dB ({minutes:.1f} min)")

    # Links finished by an earlier, stopped run first; then the rest.
    pending = []
    for item in links:
        if item.scenario_id in finished:
            record(item, finished.pop(item.scenario_id))
        else:
            pending.append(item)
    # Every checkpoint file must belong to one of this run's links.
    if finished:
        raise ValueError(f"{checkpoint.folder} holds unknown tasks: {', '.join(sorted(finished))}")

    def finish(item, outcome: gate.ScenarioOutcome) -> None:
        """Keep a new outcome in the checkpoint, then record it."""
        checkpoint.save(item.scenario_id, outcome)
        record(item, outcome)

    def arguments(item) -> tuple:
        """The worker's arguments for one link (with the oracle)."""
        return (item.scenario, item.scenario_id, config, profiles, designs, prior, True)

    if workers == 1:
        # In-process: simplest to debug, and what the tests use.
        for item in pending:
            finish(item, evaluate(*arguments(item)))
    elif pending:
        # Worker processes; results are matched to their link, so completion order does not matter.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluate, *arguments(item)): item for item in pending}
            for future in as_completed(futures):
                finish(futures[future], future.result())

    # Rows in link order, profile-major, so a resumed run writes the same bytes.
    rows: list[dict] = []
    for profile in profiles:
        for item in links:
            rows += probe_rows(outcomes[item.scenario_id], item, profile, catalog_ids, designs, scale_of, config)
    summary = summarize(rows, profiles, list(designs))
    # Worker time per link, to plan later runs.
    summary["task_seconds"] = stage1a.describe([outcome.seconds for outcome in outcomes.values()])

    # Write the outputs.
    output_dir.mkdir(parents=True, exist_ok=False)
    diag.write_csv(output_dir / "probe.csv", PROBE_FIELDS, rows)
    diag.write_json(output_dir / "prior.json", diag.json_ready(prior.to_json()))
    diag.write_json(output_dir / "manifest.json", diag.json_ready(manifest))
    diag.write_json(output_dir / "summary.json", diag.json_ready(summary))
    with (output_dir / "report.md").open("x", encoding="utf-8") as stream:
        # json_ready turns NaN and infinity into None, which the report prints as "n/a".
        stream.write(render_report(diag.json_ready(summary), manifest))
    # The outputs are complete, so the checkpoint is no longer needed.
    checkpoint.remove()
    return summary


def _parse_scales(text: str) -> tuple[int, ...]:
    """'1,2,4' -> (1, 2, 4); anything else is an argparse error."""
    try:
        return tuple(int(part) for part in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("scales must be comma-separated integers, e.g. 1,2,4") from error


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Baud-rate probe: the ML gate's designs on new links, scored by the oracle.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"new output directory, must not exist (required for a full run; default {DEFAULT_QUICK_OUTPUT} with --quick)",
    )
    parser.add_argument("--links", type=int, default=PROBE_COUNT, help=f"number of probe links (default {PROBE_COUNT})")
    parser.add_argument("--seed", type=int, default=PROBE_SEED, help=f"root seed of the probe links (default {PROBE_SEED})")
    parser.add_argument(
        "--profiles",
        type=lambda text: diag.parse_names(text.upper(), tuple(RECEIVER_PROFILES), "profiles"),
        default=None,
        help="comma-separated receiver profiles (default P1,P2,P3,P4; P1,P4 with --quick)",
    )
    parser.add_argument("--scales", type=_parse_scales, default=(1,), help="record-length scales, e.g. 1,2,4 (default 1)")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="worker processes (default: CPU count minus one)",
    )
    parser.add_argument("--resume", action="store_true", help="continue a stopped run of the same command from its checkpoint")
    parser.add_argument("--quick", action="store_true", help=f"{QUICK_COUNT} links, profiles {','.join(QUICK_PROFILES)}; not for analysis")
    args = parser.parse_args(argv)
    # A full run must name its folder, so its results never land in data/ by accident.
    if args.output is None and not args.quick:
        parser.error("--output is required (a new folder, for example in your scratch space)")
    output = args.output or DEFAULT_QUICK_OUTPUT
    # Profiles: as given, else P1 and P4 in quick mode, else all four.
    profiles = args.profiles or (QUICK_PROFILES if args.quick else tuple(RECEIVER_PROFILES))
    print(f"baud-rate probe: profiles {','.join(profiles)}, scales {args.scales}, {args.workers} workers -> {output}", flush=True)
    summary = run_probe(
        output,
        count=args.links,
        seed=args.seed,
        profiles=profiles,
        scales=args.scales,
        workers=args.workers,
        quick=args.quick,
        progress=lambda line: print(line, flush=True),
        resume=args.resume,
    )
    # Short console summary: the mean regret of every design; the full tables are in report.md.
    for profile, designs in summary["profiles"].items():
        text = ", ".join(f"{name} {stage1a._fmt(row['regret_db']['mean'], 3)}" for name, row in designs.items())
        print(f"{profile}: mean regret {text} dB")
    print(f"Report: {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
