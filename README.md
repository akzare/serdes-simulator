# SerDes-ML: physics-guided machine learning for PAM4 SerDes equalization

[![Tests](https://github.com/akzare/serdes-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/serdes-simulator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)

**Can a receiver pick its best equalizer setting from a short look at the
signal, instead of trying the settings one by one?**

This repository is an open simulator and benchmark that tests this question
with exact, repeatable numbers. It also contains a general PAM4 link simulator
with seven tutorials.

![Left: the eye-SNR gain of the best CTLE over the reference CTLE, per receiver and catalog size. Right: the eye SNR four ways of choosing the CTLE lose against the best one, with the V2 target of 0.05 dB](docs/figures/ml_stage1b_results.png)

*Simulated results (Stage 1b). In short: the best CTLE setting is, on
average, 0.9 to 2.7 dB better than a fixed one, and only a search that tries about 110
settings comes close to the target. P1 to P4 are four receiver designs.
[How to read this figure](#how-to-read-the-figure).*

**Who it is for:** SerDes and signal-integrity engineers who want to know
where ML really helps, ML researchers who want a realistic test bed, and
students who want to see how a PAM4 receiver is tuned.

## The problem in one minute

A **SerDes** (serializer/deserializer) is the circuit that sends data very
fast over one pair of wires, for example 100 gigabits per second in Ethernet.
New words are explained in [Words you will see](#words-you-will-see). The
signal takes this path:

```mermaid
flowchart LR
    TX["Transmitter<br/>sends PAM4 symbols"] --> CH["Channel<br/>board trace or cable"]
    CH --> CTLE["CTLE<br/>analog filter"]
    CTLE --> EQ["FFE and DFE<br/>digital filters"]
    EQ --> OUT["Received data"]
```

| Block | What it does |
|---|---|
| Channel | Weakens the high frequencies, so each symbol smears into its neighbors |
| CTLE | Boosts the high frequencies back. It has many settings, and the best one depends on the channel |
| FFE and DFE | Remove the smear that is left. They tune themselves, but only after the CTLE setting is chosen |

**The catch.** The receiver must choose the CTLE setting first, and it cannot
see which one is best. The usual answer is a **search**: try a setting, let
the FFE and DFE tune, measure the signal quality, and repeat. A good search
here tries about 110 of the 1,715 settings, and every try costs start-up
time.

**The idea.** Listen to the link for a moment. **Predict** the signal quality
of every setting with a physics model, plus a little machine learning where
physics is blind. Then try only the best 1 to 3 settings.

```mermaid
flowchart LR
    subgraph SEARCH["Today: search"]
        direction TB
        S1["Try a setting"] --> S2["Tune FFE and DFE,<br/>measure the quality"]
        S2 --> S3{"About 110<br/>tried?"}
        S3 -- no --> S1
        S3 -- yes --> S4["Keep the best"]
    end
    subgraph PREDICT["Goal: predict"]
        direction TB
        Q1["Listen:<br/>3 short bursts"] --> Q2["Predict the quality<br/>of all 1,715 settings"]
        Q2 --> Q3["Try only<br/>the best 1 to 3"]
    end
```

## Words you will see

| Word | Meaning |
|---|---|
| PAM4 | Each symbol takes one of 4 levels, so it carries 2 bits. The 4 levels leave 3 gaps between them, called eyes |
| dB | Decibels, a log scale: +3 dB is about twice the signal-to-noise power |
| Eye SNR | The signal quality: signal power over noise power, in dB, for the worst of the 3 eyes. Higher is better |
| Setting | One combination of the CTLE's four controls: a low-frequency shelf and three peaking stages. There are 1,715 settings |
| Reference setting | One fixed setting, `ctle-S0-L2-M2-H2`, used as the default for comparison |
| Regret | The eye SNR that a chosen setting loses against the best setting, in dB. 0 dB means it picked the best |
| Coarse-to-fine search | Try a coarse grid of settings, then try the settings near the best one |
| Taps | The coefficients of an FFE or DFE. More taps can remove more smear |
| Clock recovery | Finds the moment to sample each symbol. Mueller–Müller (MM) samples once per symbol; bang-bang (BB) also samples between symbols |
| Gate | A pass-or-fail check, fixed before a stage runs |
| V1, V2 | The first ML study (finished) and the current one |

## The four receivers

**P1 to P4** are four simulated receiver designs. Every result is given for
each of them, because the best method can differ between receivers.

| Receiver | Digital filters | Clock recovery |
|---|---|---|
| P1 | FFE with 6 taps | Mueller–Müller |
| P2 | FFE with 11 taps | Mueller–Müller |
| P3 | FFE with 16 taps | Mueller–Müller |
| P4 | FFE with 4 taps, plus a DFE with 4 taps | Bang-bang |

## Results so far

### The test links

Each receiver is tested on 24 simulated links, one for every mix of:

| Factor | Values |
|---|---|
| Channel loss, at half the symbol rate | 12, 20 and 28 dB |
| Loss shape | 2 shapes |
| Noise | Low and high |
| Crosstalk from two neighbor links | Off and on |

Every link also has transmitter noise, level mismatch, noise inside the CTLE
and jitter; with crosstalk on, the neighbors' clocks drift.

### How to read the figure

The figure is at the top of this page.

- **Left: does the choice matter?** For each receiver, how much better the
  best setting is than the reference setting (the mean of its 24 links).
  - Every bar is above the dashed 0.5 dB gate, so the choice matters.
  - The colors are three lists of settings: 125 (the V1 list), 625 (adds the
    low-frequency shelf) and 1,715 (two stronger codes for each peaking
    stage). A longer list finds a better setting.
- **Right: what must a new method beat?** How much eye SNR each way of
  choosing loses against the best setting. Lower is better.
  - The dot is the mean over P1 to P4; the line runs from the best receiver
    to the worst.
  - The dashed line is the V2 target, 0.05 dB. Only the search comes close,
    and it tries about 110 settings per link.

### The numbers

The right panel, receiver by receiver (mean regret in dB, lower is better):

| Way of choosing the CTLE | P1 | P2 | P3 | P4 | Settings tried |
|---|---|---|---|---|---|
| Reference CTLE | 2.74 | 1.41 | 0.94 | 1.93 | 1 |
| Best fixed CTLE | 1.16 | 0.68 | 0.47 | 0.63 | 1 |
| One CTLE per loss level | 0.14 | 0.07 | 0.08 | 0.41 | 1 |
| Coarse-to-fine search | 0.04 | 0.02 | 0.00 | 0.13 | About 110 |

- **Reference CTLE:** the same fixed setting for every link.
- **Best fixed CTLE:** the one setting that is best on average. It is chosen
  on the other 23 links, so it is never tested on the link it was chosen on.
- **One CTLE per loss level:** a small table with one setting per channel
  loss, chosen on the other links with the same loss. It needs to know the
  loss.
- **Coarse-to-fine search:** tries about 110 settings on each link and keeps
  the best.
- Even the search misses the target on P4: 0.13 dB on average, and more than
  0.2 dB on a third of the links.

### Progress by stage

V2 moves in small stages. Each stage has a gate, fixed before it runs.

| Stage | Question | Answer |
|---|---|---|
| V1 (finished) | Can a small neural network pick among 125 settings from one short look? | It saved nothing: it was as good as the search only because it fell back to the search on 93% of the test links. Kept as a lesson; it shaped V2 |
| V2 Stage 1a | Does the CTLE choice matter in a realistic receiver? | Yes: the best setting beats the reference by 1.1 to 3.0 dB on average |
| Range probe | Do the settings need more boost? | A little (0.10 to 0.35 dB on average), so each stage got two more codes: 1,715 settings |
| V2 Stage 1b | Does it still matter with more real-world effects? | Yes: 0.9 to 2.7 dB (the figure above) |
| V2 Stage 2 | Can physics alone pick the setting from three short bursts? | Next |

## The plan for V2

```mermaid
flowchart LR
    L["Listen:<br/>3 short bursts<br/>of known symbols"] --> P["Physics:<br/>predict the eye SNR<br/>of every setting"]
    P --> ML["ML:<br/>correct the prediction<br/>where physics is blind"]
    ML --> T["Try the<br/>best 1 to 3"]
    T --> C{"As good as<br/>predicted?"}
    C -- yes --> V["Verify the choice<br/>on new data"]
    C -- no --> F["Fall back<br/>to the search"]
    F --> V
```

- **Listen.** Three short bursts of known symbols, about 4,000 each.
- **Physics.** From the bursts, estimate the pulse response, the noise and
  the timing, then compute the eye SNR of every setting.
- **ML.** With one sample per symbol, physics cannot see aliasing, or where
  clock recovery will lock. A small model learns only that correction.
- **Check.** Try the best 1 to 3 settings. If they disappoint, fall back to
  the search. Either way, verify the final choice on new data.

COM (the Channel Operating Margin of the IEEE 802.3 Ethernet standard)
already computes the best CTLE from a known pulse response. The new part here
is measuring that pulse on the live link, with only a few symbols.

The target, fixed before any result:

| Goal | Target |
|---|---|
| Quality | Mean regret at most 0.05 dB, and at most 0.2 dB on 95% of the links |
| Cost | At least 5 times fewer symbols than a fast coarse-to-fine search |

## What makes this project different

- **The true best answer is known.** Every one of the 1,715 settings is
  measured on every test link, so any method is graded against the real best.
- **Physics first, ML second.** ML is used only for what the physics model
  cannot see.
- **Realistic receivers.** Crosstalk that passes through the CTLE, two kinds
  of clock recovery, receivers with and without a DFE, noise, jitter,
  reflections and chip process corners.
- **Honest tests.** Goals are fixed before the results, failed ideas are
  reported, and each new version gives exactly the old results when its new
  effects are turned off.
- **Readable code.** Every step is commented and tested, on Python 3.10 and
  3.12.

## Try it

From the repository root, with Python 3.10 or newer:

```bash
python -m pip install -e ".[dev,ml,demo]"
python -m serdes_sim.ctle_v2b_diagnostic --quick   # 3–5 minutes: checks that everything works
python -m serdes_sim.ctle_v2b_diagnostic           # the full run: 2–3 hours on 8 cores
python -m serdes_sim.ctle_v2b_analysis data/ml_equalizer/v2-stage1b-diagnostic
python examples/ml_results_figure.py data/ml_equalizer/v2-stage1b-diagnostic
```

- The full run writes its results to `data/ml_equalizer/v2-stage1b-diagnostic/`.
  Start with `report.md`.
- The analysis adds `analysis.md` to that folder; the last command redraws
  the figure at the top of this page.
- Every command, for Windows PowerShell and for Linux (WSL), is in
  [ML_EQUALIZER_COMMANDS.md](docs/design_doc/ML_EQUALIZER_COMMANDS.md).

## Learn more

| Document | What it explains |
|---|---|
| [Proposal](docs/design_doc/ML_EQUALIZER_PROPOSAL.md) | The idea, the hypotheses, the rules and the status |
| [V2 plan](docs/design_doc/ML_EQUALIZER_V2_PLAN.md) | The stages, their gates and the target |
| [V2 benchmark](docs/design_doc/ML_EQUALIZER_BENCHMARK_3STAGE_V2.md) | The exact receiver model |
| [Reference notes](docs/design_doc/PAM4_SERDES_REFERENCE_NOTES.md) | What the PAM4, CTLE and COM papers say |
| [V1 audit](docs/design_doc/ML_EQUALIZER_V1_AUDIT.md) | What V1 got right and wrong |

Contributions are welcome, especially measured channels, other receiver
designs, and new methods to test against the benchmark.

## The DSP library and tutorials

The package is also a general PAM4 link simulator. Seven tested tutorials
(Jupyter notebooks) answer one question step by step: **what does channel
loss do to a PAM4 link, and how much can equalization and error correction
recover?** They use a synthetic channel; real IEEE 802.3ck channel files are
optional.

![Eyes before and after equalization, pulse response, BER by receiver, FEC cliff](docs/figures/overview.png)

*A synthetic channel with 26 dB loss. Drawn by `python examples/overview_figure.py`.
Not measured-channel data or a hardware result.*

### Start here

1. [Channel and pulse response](notebooks/01_channel_and_pulse_response.ipynb): loss, ISI, peak-distortion analysis, and eyes
2. [Equalization](notebooks/02_equalization.ipynb): noise-aware CTLE tuning, FFE, DFE, and MLSE
3. [BER and confidence intervals](notebooks/03_ber_and_confidence.ipynb): simulation, theory, and uncertainty
4. [Adaptation and fixed point](notebooks/04_adaptation_and_fixed_point.ipynb): NLMS trade-offs, tap count, and coefficient precision
5. [DFE error bursts and FEC](notebooks/05_dfe_mlse_error_bursts_and_fec.ipynb): why BER alone does not predict FEC performance
6. [Reed-Solomon (KP4-style) FEC](notebooks/06_fec_kp4_reed_solomon.ipynb): decoder behavior and the waterfall
7. [Adaptive slicing and the FFE + MLSE hybrid](notebooks/07_adaptive_slicer_and_lms_mlse_hybrid.ipynb): tracking gain, offset, and drift

### Quick start

From the repository root:

```bash
python -m pip install -e ".[dev,notebooks]"
python -m pytest -q
python examples/overview_figure.py
python scripts/fetch_ieee_channel.py  # optional; check the IEEE terms of use first
```

The tests include unit tests and a clean run of all seven tutorials.

### What is in the package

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
| ML track V1 (frozen): catalog, evaluator, dataset, ranker, held-out test | `ctle_cascade`, `ctle_benchmark`, `ctle_dataset`, `ctle_ranker`, `ctle_test_eval` |
| ML track V2: catalog, AFE and PVT; receiver profiles, impairments and evaluator | `ctle_cascade_v2`, `ctle_benchmark_v2` |
| ML track V2: diagnostics and analysis | `ctle_v2_diagnostic`, `ctle_v2_range_probe`, `ctle_v2b_diagnostic`, `ctle_v2_analysis`, `ctle_v2b_analysis` |

### Validation and limits

- **Checked against independent references:** closed-form PAM4 theory,
  brute-force search for the worst-case eye and for the best detector, the
  error-correction decoder against the binomial formula, the analytic CTLE
  tuner against simulation, and Touchstone file round trips.
- **Tests that catch bugs:** 25 bugs were planted on purpose, and the tests
  caught every one. The tests also found defects in earlier versions. See
  [validation details](docs/VALIDATION.md).
- **Limits:** the tutorial link model uses one sample per symbol. The V2
  benchmark adds an oversampled receiver with clock recovery, crosstalk and
  random jitter. Neither models CDR loop dynamics, ADC quantization or
  nonlinear circuits, and neither is a standards-compliance tool or a
  validated hardware model.
- **Idealizations:** least-squares training is an ideal reference, and the
  BER confidence intervals assume independent bit errors. See
  [model assumptions and limits](docs/MODEL_AND_LIMITS.md).

## Video, history and license

[![Watch the SerDes simulator overview](https://img.youtube.com/vi/1cnc2NmMRk0/hqdefault.jpg)](https://youtu.be/1cnc2NmMRk0)

- The video shows the original simulator, from before this tested package and
  its validation work.
- The original exploratory notebooks are kept in [legacy/](legacy/) as
  references, not as supported tutorials. Their saved outputs were cleared.
- Routines copied or adapted from serdespy are credited in
  [provenance](docs/PROVENANCE.md) and the
  [third-party notices](THIRD_PARTY_NOTICES.md). The `serdes_sim` package is a
  separate implementation.
- The code is under the [MIT License](LICENSE). IEEE channel data is not
  included; check its terms before you share the data or anything made from
  it.

## Project layout

- `src/serdes_sim/`: the simulation library and the ML track
- `tests/`: unit, integration and notebook tests
- `notebooks/`: the tutorials
- `docs/design_doc/`: the ML proposal, plan, benchmark definitions, commands and audit
- `docs/`: validation, model limits, provenance and migration notes ([migration guide](docs/MIGRATION_GUIDE.md))
- `examples/`: the scripts that draw the figures
- `scripts/`: optional utilities
- `legacy/`: the archived exploratory notebooks
