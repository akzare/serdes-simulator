# Package guide: the PAM4 link simulator

The `serdes_sim` package is a behavioral PAM4 SerDes simulator: channel,
transmitter, CTLE, FFE and DFE, clock recovery, eye and SNR metrics, and
error correction. The CTLE-selection study in the [README](../README.md) is
built on it. This page lists what is in the package and how it is checked.

- [The tutorials](#the-tutorials)
- [Quick start](#quick-start)
- [What is in the package](#what-is-in-the-package)
- [Validation and limits](#validation-and-limits)
- [Project layout](#project-layout)
- [Video and history](#video-and-history)

## The tutorials

Seven tested tutorials (Jupyter notebooks in [notebooks/](../notebooks/))
answer one question step by step: **what does channel loss do to a PAM4
link, and how much can equalization and error correction recover?** They use
a synthetic channel; real IEEE 802.3ck channel files are optional.

![Eyes before and after equalization, pulse response, BER by receiver, FEC cliff](figures/overview.png)

*A synthetic channel with 26 dB loss. Drawn by `python examples/overview_figure.py`.
Not measured-channel data or a hardware result.*

## Quick start

From the repository root:

```bash
python -m pip install -e ".[dev,notebooks]"
python -m pytest -q
python examples/overview_figure.py
python scripts/fetch_ieee_channel.py  # optional; check the IEEE terms of use first
```

The tests include unit tests and a clean run of all seven tutorials. The full
suite takes 8 to 10 minutes on a 4-core laptop.

## What is in the package

**The DSP library**

| Area | Modules |
|---|---|
| PRBS, Gray-coded PAM4, and BER statistics | `prbs`, `signal`, `metrics` |
| Channel loss, pulse response, Touchstone, optional datasets | `channel`, `touchstone`, `datasets` |
| TX FIR, CTLE, and noise-aware CTLE tuning | `tx`, `ctle`, `ctle_tuning` |
| Slicing, FFE/DFE, adaptation, and MLSE | `equalizers`, `adapt`, `slicer`, `mlse` |
| Link simulation, eyes, and peak-distortion analysis | `link`, `eye`, `pda` |
| Fixed-point coefficient quantization | `fixed_point` |
| Reed-Solomon study model and FEC analysis | `fec` |
| FFE + MLSE hybrid and figures | `hybrid`, `plotting` |

**The CTLE-selection study.** V1 is the first study (finished and frozen);
V2 is the current one, built in stages. The results are in
[RESULTS.md](RESULTS.md).

| Part | Modules |
|---|---|
| V1 (frozen): catalog, evaluator, dataset, ranker, held-out test | `ctle_cascade`, `ctle_benchmark`, `ctle_dataset`, `ctle_ranker`, `ctle_test_eval` |
| V2 model: catalogs (625 and 1,715 settings), front end and chip corners; receivers P1 to P4, crosstalk, clock rules, impairments and the full evaluator | `ctle_cascade_v2`, `ctle_benchmark_v2` |
| Does the choice matter? (Stages 1a and 1b, range probe) | `ctle_v2_diagnostic`, `ctle_v2_analysis`, `ctle_v2_range_probe`, `ctle_v2b_diagnostic`, `ctle_v2b_analysis` |
| Physics selector, its labels and its test (Stage 2) | `ctle_physics_v2`, `ctle_v2_validation_labels`, `ctle_v2_selector` |
| Short tries and the fast search (Stage 3) | `ctle_fast_v2`, `ctle_v2_fast_diagnostic` |
| Physics from one sample per symbol, its test and its probe (Stage 5) | `ctle_physics_baud_v2`, `ctle_v2_ml_gate`, `ctle_v2_baud_rate_probe` |
| Checkpoints for runs of an hour or more | `ctle_v2_checkpoint` |

**Examples** (in [examples/](../examples/))

| Script | What it does |
|---|---|
| `pick_ctle.py` | One new link: the physics pick against the true best of all 1,715 settings (about 75 seconds on a 4-core laptop) |
| `selection_cost_figure.py` | The README's figure, from the recorded Stage 3 run |
| `ml_results_figure.py` | The figure in [RESULTS.md](RESULTS.md), from the Stage 1b and Stage 2 runs |
| `overview_figure.py` | The tutorial overview figure above |
| `demo_equalization.py` | A short equalization demo |

## Validation and limits

- **Checked against independent references:** closed-form PAM4 theory,
  brute-force search for the worst-case eye and for the best detector, the
  error-correction decoder against the binomial formula, the analytic CTLE
  tuner against simulation, and Touchstone file round trips.
- **Tests that catch bugs:** 25 bugs were planted on purpose, and the tests
  caught every one. The tests also found defects in earlier versions. See
  [validation details](VALIDATION.md).
- **Limits:** the tutorial link model uses one sample per symbol. The V2
  benchmark adds an oversampled receiver with clock recovery, crosstalk and
  random jitter. Neither models CDR loop dynamics, ADC quantization or
  nonlinear circuits, and neither is a standards-compliance tool or a
  validated hardware model.
- **Idealizations:** least-squares training is an ideal reference, and the
  BER confidence intervals assume independent bit errors. See
  [model assumptions and limits](MODEL_AND_LIMITS.md).

## Project layout

| Folder | What it holds |
|---|---|
| `src/serdes_sim/` | The simulation library and the CTLE-selection study |
| `tests/` | Unit, integration and notebook tests |
| `notebooks/` | The seven tutorials |
| `examples/` | The example and the scripts that draw the figures |
| `docs/` | Results, this guide, validation, model limits, provenance and the [migration guide](MIGRATION_GUIDE.md) |
| `docs/design_doc/` | The study's proposal, plan, benchmark definitions, commands and audit |
| `scripts/` | Optional utilities |
| `legacy/` | The archived exploratory notebooks |

## Video and history

[![Watch the SerDes simulator overview](https://img.youtube.com/vi/1cnc2NmMRk0/hqdefault.jpg)](https://youtu.be/1cnc2NmMRk0)

- The video shows the original simulator, from before this tested package and
  its validation work.
- The original exploratory notebooks are kept in [legacy/](../legacy/) as
  references, not as supported tutorials. Their saved outputs were cleared.
- Routines copied or adapted from serdespy are credited in
  [provenance](PROVENANCE.md) and the
  [third-party notices](../THIRD_PARTY_NOTICES.md). The `serdes_sim` package
  is a separate implementation.

Contributions are welcome, especially measured channels, other receiver
designs, and new methods to test against the benchmark.
