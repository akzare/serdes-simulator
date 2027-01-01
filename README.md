# SerDes-ML: physics-guided machine learning for PAM4 SerDes equalization

[![Tests](https://github.com/akzare/serdes-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/serdes-simulator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)

**Can a receiver pick its best equalizer setting from a short look at the
signal, instead of trying the settings one by one?**

This repository is an open simulator and benchmark that tests this question
with exact, repeatable numbers. It also contains a general PAM4 link simulator
with seven tutorials.

![Left: the eye-SNR gain of the best CTLE over the reference CTLE, per receiver and catalog size. Right: the eye SNR five ways of choosing the CTLE lose against the best one, including the Stage 2 physics selector, with the V2 target of 0.05 dB](docs/figures/ml_results.png)

*Simulated results on 24 test links per receiver. Left: the best CTLE setting
is, on average, 0.9 to 2.7 dB better than a fixed one. Right: the new physics
selector picks a setting from one short recording and loses only 0.04 dB on
average, as little as a search that tries about 110 settings. P1 to P4 are
four receiver designs. [How to read this figure](#how-to-read-the-figure).*

**Latest results (Stages 2 and 3).** A physics model picks the CTLE setting
from a short recording of 17,600 known test symbols. Over 80 test links it
loses only 0.02 to 0.06 dB of signal quality on average; the pass mark, fixed
in advance, was 0.1 dB. A search with short tries of about 10,000 symbols
needs about 65 times more symbols before it chooses (about 41 times,
counting one short try to check the physics pick), and it loses more on every
receiver: 0.08 to 0.19 dB. That fast search failed its own test: it was
meant to choose as well as a long search (100,000 symbols per try, about 600
times the recording), and it did not. [Stage 2](#stage-2-physics-picks-the-ctle),
[Stage 3](#stage-3-short-tries-cannot-replace-a-long-search).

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

**The idea.** Listen to the link for a moment: record known symbols at a few
settings. **Predict** the signal quality of every setting with a physics
model. Then try only the best few settings. Machine learning is added only
where physics turns out to be blind.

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
        Q1["Listen:<br/>17,600 known symbols<br/>at 4 settings"] --> Q2["Predict the quality<br/>of all 1,715 settings"]
        Q2 --> Q3["Try only<br/>the best few"]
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
| 95th percentile | 95% of the links lose this much or less. It shows the bad cases that a mean hides |
| Known symbols | A test pattern the receiver knows in advance, so it can compare what it receives with what was sent |
| Physics selector | Predicts the eye SNR of every setting from a short recording of known symbols, with formulas instead of trial runs |
| Coarse-to-fine search | Try a coarse grid of settings, then try the settings near the best one |
| Long try, short try | One trial of a setting: tune the FFE and DFE, then measure. A long try uses 100,000 symbols. A short try uses about 10,000 and sees new noise each time, as a real receiver would |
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

Stage 2 tests the physics selector on 56 more links, 80 in all per receiver:

| New links | Count | What they are |
|---|---|---|
| Random mixes | 32 | Every factor at a random value in its range: loss 12–28 dB, both loss shapes and everything between, noise, crosstalk (a quarter without), noise inside the CTLE, level mismatch, transmitter noise and jitter |
| Stress links | 24 | Two base links (12 and 28 dB loss, with crosstalk), each alone and with one effect made strong: reflections, transmitter FFE, level mismatch, transmitter noise, noise inside the CTLE, jitter, or a chip process corner |

### How to read the figure

The figure is at the top of this page.

- **Left: does the choice matter?** For each receiver, how much better the
  best setting is than the reference setting (the mean of its 24 links).
  - Every bar is above the dashed 0.5 dB gate, so the choice matters.
  - The colors are three lists of settings: 125 (the V1 list), 625 (adds the
    low-frequency shelf) and 1,715 (two stronger codes for each peaking
    stage). A longer list finds a better setting.
- **Right: how well does each way of choosing do?** How much eye SNR each
  way of choosing loses against the best setting. Lower is better.
  - The dot is the mean over P1 to P4; the line runs from the best receiver
    to the worst.
  - The dashed line is the V2 target, 0.05 dB. The search reaches it on
    average by trying about 110 settings per link. The physics selector
    (Stage 2) reaches it on average too, after one recording of 17,600 known
    symbols, and trains the receiver only once, on its pick.

### The numbers

The right panel, receiver by receiver (mean regret in dB, lower is better):

| Way of choosing the CTLE | P1 | P2 | P3 | P4 | Settings tried |
|---|---|---|---|---|---|
| Reference CTLE | 2.74 | 1.41 | 0.94 | 1.93 | 1 |
| Best fixed CTLE | 1.16 | 0.68 | 0.47 | 0.63 | 1 |
| One CTLE per loss level | 0.14 | 0.07 | 0.08 | 0.41 | 1 |
| Coarse-to-fine search | 0.04 | 0.02 | 0.00 | 0.13 | About 110 |
| **Physics selector (Stage 2)** | **0.03** | **0.04** | **0.04** | **0.06** | **1, after a 17,600-symbol recording** |

- **Reference CTLE:** the same fixed setting for every link.
- **Best fixed CTLE:** the one setting that is best on average. It is chosen
  on the other 23 links, so it is never tested on the link it was chosen on.
- **One CTLE per loss level:** a small table with one setting per channel
  loss, chosen on the other links with the same loss. It needs to know the
  loss.
- **Coarse-to-fine search:** tries about 110 settings on each link and keeps
  the best.
- **Physics selector:** records known symbols at four settings, computes the
  eye SNR of all 1,715 settings, and picks the best. It tries no other
  setting.
- Even the search misses the target on P4: 0.13 dB on average, and more than
  0.2 dB on a third of the links.

### Stage 2: physics picks the CTLE

The physics selector was tested on all 80 links per receiver. Its gate, fixed
before the run: a mean regret of at most 0.1 dB for every receiver.

| Way of choosing the CTLE (80 links) | P1 | P2 | P3 | P4 | Cost before the choice |
|---|---|---|---|---|---|
| **Physics selector** | **0.024** | **0.037** | **0.035** | **0.060** | 17,600 known symbols |
| Physics, then try its 5 best picks (long tries) | 0.009 | 0.019 | 0.020 | 0.030 | 17,600 symbols + 5 tries of 100,000 |
| Coarse-to-fine search | 0.050 | 0.012 | 0.004 | 0.124 | About 110 tries: about 11 million symbols |
| One CTLE per loss level | 0.195 | 0.104 | 0.103 | 0.282 | The loss must be known |
| Reference CTLE | 2.80 | 1.42 | 0.97 | 1.99 | None |

Mean regret in dB, lower is better. What this shows:

- **The gate passed for all four receivers:** 0.02 to 0.06 dB against the
  0.1 dB limit, and no pick was an invalid setting.
- **About 600 times fewer symbols than the long search:** 17,600 against
  about 11 million (about 110 tries of 100,000 symbols each). Against a
  search with short tries, measured in Stage 3, it is about 65 times.
- **Better than the search where the search is weakest:** for P4, 0.060
  against 0.124 dB, with 5 links above 0.2 dB against 22 (of 80). For P1,
  0.024 against 0.050 dB. For P2 and P3 the search loses less (0.012 and
  0.004 dB), at the cost of its 11 million symbols.
- **Trying the 5 best picks with long tries meets the V2 quality target** on
  all four receivers: a mean of 0.009 to 0.030 dB, and a 95th percentile of at
  most 0.14 dB (target: 0.05 and 0.2 dB). With short tries it does not help
  (Stage 3). The final test on new links is Stage 7.
- **The formula is nearly exact; the short recording causes almost all of
  the loss.** Given the true pulse and noise, the same formula loses less
  than 0.003 dB on average. The rest comes from estimating the noise. The hardest link for
  P1 to P3 has strong noise inside the CTLE (0.27 to 0.43 dB lost): the
  recording takes that noise for input noise.

Limits:

- **Neighbor clocks locked to the link's clock** are an artificial case from
  Stage 1b: the best setting then samples where the neighbors are quiet, and
  the selector, which averages over the neighbors' phase, loses 0.30 to
  0.41 dB for P1 to P3. Real neighbor clocks drift, so the gate leaves this
  case out. P4 is not affected (0.08 dB).
- **Pass or fail:** with 11 dB as the eye SNR below which a link counts as
  failing, the physics pick changed the verdict once in 234 cases that can
  pass (P4: 10.96 dB instead of 11.12 dB).

### Stage 3: short tries cannot replace a long search

A receiver measures one setting at a time, briefly, and each try sees new
noise. Stage 3 tests such a **short try**: 256 symbols to settle, 2,000 to
train the FFE and DFE, and 8,000 to measure, about 10,000 in all. Its test,
fixed before the run: choices made with short tries may lose at most 0.05 dB
more than choices made with long tries.

| What the short tries choose (80 links) | P1 | P2 | P3 | P4 | Test |
|---|---|---|---|---|---|
| The best of the physics selector's 5 best picks | 0.029 | 0.025 | 0.026 | 0.029 | Passed |
| A whole coarse-to-fine search | 0.069 | 0.071 | 0.081 | 0.059 | **Failed** |

Extra loss against long tries, in dB. Then each way of choosing, against the
best setting:

| Way of choosing the CTLE (80 links) | P1 | P2 | P3 | P4 | Symbols before the choice |
|---|---|---|---|---|---|
| **Physics selector** | **0.024** | **0.037** | **0.035** | **0.060** | 17,600 |
| Physics, then the best of its 5 picks by short tries | 0.038 | 0.044 | 0.047 | 0.060 | 17,600 + 5 short tries |
| Search with short tries | 0.120 | 0.084 | 0.085 | 0.189 | About 1.15 million |
| Search with long tries | 0.050 | 0.014 | 0.005 | 0.130 | About 11 million |

Mean regret in dB, lower is better. What this shows:

- **One short try is too noisy to rank close settings.** Its error is about
  0.12 to 0.14 dB, and up to 0.28 dB when the neighbor links' clocks drift.
  The search keeps the best of about 114 such tries, so noise picks the
  winner, and the winner's own score reads 0.19 to 0.28 dB too high.
- **Extra short tries do not improve the physics pick.** For P1 to P3 they
  make it slightly worse. The recommendation is one short try: it checks the
  chosen setting, but does not second-guess it.
- **Physics needs about 65 times fewer symbols than the short-try search**
  (about 41 times with that one check), and it loses less on every receiver.
- The test failed as fixed in advance, and the short try was not changed
  afterwards. It stays the realistic baseline: what a receiver could do
  without physics.

### Progress by stage

V2 moves in small stages. Each stage has a gate, fixed before it runs.

| Stage | Question | Answer |
|---|---|---|
| V1 (finished) | Can a small neural network pick among 125 settings from one short look? | It saved nothing: it was as good as the search only because it fell back to the search on 93% of the test links. Kept as a lesson; it shaped V2 |
| V2 Stage 1a | Does the CTLE choice matter in a realistic receiver? | Yes: the best setting beats the reference by 1.1 to 3.0 dB on average |
| Range probe | Do the settings need more boost? | A little (0.10 to 0.35 dB on average), so each stage got two more codes: 1,715 settings |
| V2 Stage 1b | Does it still matter with more real-world effects? | Yes: 0.9 to 2.7 dB (the figure above) |
| V2 Stage 2 | Can physics alone pick the setting from a short recording? | Yes: it loses 0.02 to 0.06 dB on average (gate: 0.1 dB), from 17,600 known symbols |
| V2 Stage 3 | Can a short, fast measurement check the top picks as well as a long one? | For the top 5 picks, yes; for a whole search, no (test failed). Extra tries do not improve the physics pick |
| V2 Stage 5 (ML gate) | Without the recording half a symbol later, can physics still pick the setting? If it can, ML has no room | Test fixed and built; not run yet |

## The plan for V2

```mermaid
flowchart LR
    L["Listen:<br/>known symbols<br/>at 4 settings"] --> P["Physics:<br/>predict the eye SNR<br/>of every setting"]
    P --> ML["ML:<br/>correct the prediction<br/>where physics is blind"]
    ML --> T["Try the<br/>best 1 to 3"]
    T --> C{"As good as<br/>predicted?"}
    C -- yes --> V["Verify the choice<br/>on new data"]
    C -- no --> F["Fall back<br/>to the search"]
    F --> V
```

- **Listen (done, Stage 2).** 17,600 known symbols, recorded in turn at four
  CTLE settings; one of them samples half a symbol later.
- **Physics (done, Stage 2).** From the recording, estimate the pulse
  response, the noise and the level mismatch; then compute where each
  setting's clock recovery locks and what eye SNR its FFE and DFE reach.
- **ML (Stage 5).** A receiver that cannot sample half a symbol later cannot
  see aliasing or the lock point. A small model would learn only that
  correction; Stage 5 first checks whether it is needed.
- **Check (Stages 3 and 6).** Try the physics pick once with a short
  measurement (Stage 3 found that more tries do not help). If it
  disappoints, fall back to the search. Either way, verify the final choice
  on new data.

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
python -m serdes_sim.ctle_v2b_diagnostic           # Stage 1b: 2–3 hours on 8 cores
python -m serdes_sim.ctle_v2b_analysis data/ml_equalizer/v2-stage1b-diagnostic
python -m serdes_sim.ctle_v2_validation_labels     # Stage 2 labels: about 4 hours
python -m serdes_sim.ctle_v2_selector --labels data/ml_equalizer/v2-stage1b-diagnostic \
    data/ml_equalizer/v2-stage2-labels --output data/ml_equalizer/v2-stage2-selector   # about 40 minutes
python examples/ml_results_figure.py data/ml_equalizer/v2-stage1b-diagnostic \
    --selector data/ml_equalizer/v2-stage2-selector
```

- Each run writes its results to a new folder under `data/ml_equalizer/`.
  Start with its `report.md`.
- The analysis adds `analysis.md` to the Stage 1b folder; the last command
  redraws the figure at the top of this page.
- Runs of hours: read "Long runs" in the commands document first. The
  Stage 2 tools save each finished task and continue with `--resume`.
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
| ML track V2: physics selector, its labels and its test; checkpoints for long runs | `ctle_physics_v2`, `ctle_v2_validation_labels`, `ctle_v2_selector`, `ctle_v2_checkpoint` |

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
