# SerDes-ML: physics-guided machine learning for PAM4 SerDes equalization

[![Tests](https://github.com/akzare/serdes-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/serdes-simulator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)

**Can a receiver choose its CTLE from a short look at the link, instead of
searching?**

A PAM4 receiver must pick its CTLE setting before its FFE and DFE can train.
Searching the settings costs acquisition time, and that cost grows with the
number of settings. This repository is an open simulator and benchmark that
tests, with care, whether physics and machine learning can replace that
search. It also includes a tested DSP library and seven tutorials.

![Left: the eye-SNR gain of the best CTLE over the reference CTLE, per receiver and catalog size. Right: the eye SNR four ways of choosing the CTLE lose against the best one, with the V2 target of 0.05 dB](docs/figures/ml_stage1b_results.png)

*Stage 1b: 24 simulated links per receiver, with TX noise, level mismatch,
HF-stage noise, jitter and drifting aggressors. P1–P3 are FFE receivers with
Mueller–Müller clock recovery; P4 is a 4-tap FFE + 4-tap DFE receiver with
bang-bang clock recovery. Drawn by `python examples/ml_results_figure.py
data/ml_equalizer/v2-stage1b-diagnostic`. Simulation results, not hardware
measurements.*

It is written for SerDes DSP, analog front-end and link-training engineers who
want to know where ML can really help, and for ML researchers who want a
realistic, honest testbed.

## What makes it different

- **A ground-truth benchmark for link tuning.** 1,715 CTLE settings (a
  low-frequency shelf and three peaking stages), each scored with a trained
  FFE or FFE + DFE, in every scenario, for four receiver profiles. Any
  selector is graded by its regret against the exhaustive best.
- **Physics first, ML only where physics is blind.** The selector starts from
  a COM-like analytic score, computed online from a short observation. ML
  learns only what physics cannot see with one sample per UI: aliasing, and
  where each setting makes clock recovery lock.
- **The receiver effects that change the answer.** NEXT and FEXT pass through
  the victim's CTLE. Mueller–Müller and bang-bang clock recovery. FFE-only and
  FFE + DFE receivers. HF-stage noise, TX FFE, level mismatch (RLM), TX noise,
  fractional reflections, drifting aggressor clocks and PVT corners.
- **Results you can check.** Gates and a pass bar fixed in advance, splits by
  channel family, fresh holdouts, and negative results kept. With its new
  terms off, each benchmark version reproduces the previous one bit for bit.
- **Code you can read line by line.** Every step is commented, settings are
  validated frozen dataclasses, and CI runs the full test suite on Python 3.10
  and 3.12.

## How the selector works

```mermaid
flowchart LR
    O["Three short bursts<br/>of known symbols"] --> P["Physics: pulse, noise,<br/>timing and SNR<br/>of every setting"]
    P --> ML["ML correction<br/>(baud-rate receivers)"]
    ML --> R["Rank all<br/>1,715 settings"]
    R --> M["Measure<br/>the top 1–3"]
    M --> C{"Agrees with<br/>the prediction?"}
    C -- yes --> D["Verify on<br/>new data"]
    C -- no --> F["Fallback:<br/>coarse-to-fine"]
    F --> D
```

The target, fixed in advance: mean regret at most 0.05 dB and 95th
percentile at most 0.2 dB, with at least 5× fewer acquisition symbols than
fast coarse-to-fine search. COM (the IEEE 802.3 Channel Operating Margin)
already picks CTLE and TX FFE settings by an analytic search on a known pulse
response; the new part is estimating that
pulse online, within a small symbol budget.

## Results so far

| Step | Question | Answer |
|---|---|---|
| V1 (frozen) | Can an MLP rank 125 CTLE settings from one short observation? | It matched coarse-to-fine quality, but fell back to search in 93% of the held-out links, so it saved nothing. Kept as a negative result; it shaped V2 |
| V2 Stage 1a | Does the CTLE choice matter in a realistic receiver? | Yes: the best setting beats a fixed reference by 1.1–3.0 dB of eye SNR on average, depending on the receiver |
| Range probe | Does the catalog need more peaking? | A little (0.10–0.35 dB on average): two more codes per stage, 1,715 settings |
| V2 Stage 1b | Does it still matter with TX noise, RLM, HF-stage noise, jitter and drifting aggressors? | Yes: 0.9–2.7 dB |
| V2 Stage 2 | Can physics alone pick the setting from three short bursts? | Next |

**The bar to beat.** Stage 1b realistic links, mean regret in dB (lower is
better):

| Method | P1 | P2 | P3 | P4 | Measurements |
|---|---|---|---|---|---|
| Fixed reference CTLE | 2.74 | 1.41 | 0.94 | 1.93 | 1 |
| Best fixed CTLE, chosen on other links | 1.16 | 0.68 | 0.47 | 0.63 | 1 |
| One CTLE per loss level (loss known) | 0.14 | 0.07 | 0.08 | 0.41 | 1 |
| Coarse-to-fine search | 0.04 | 0.02 | 0.00 | 0.13 | About 110 |

- P1, P2 and P3 are FFE receivers with 4, 8 and 12 post-cursor taps and
  Mueller–Müller clock recovery. P4 is an FFE + 4-tap DFE receiver with
  bang-bang clock recovery.
- Even coarse-to-fine misses the 0.2 dB target on P4 in a third of the links.
- All numbers are simulation results, not hardware measurements.

## Run the ML benchmark

```bash
python -m pip install -e ".[dev,ml]"
python -m serdes_sim.ctle_v2b_diagnostic --quick   # 3–5 minutes: checks that the command works
python -m serdes_sim.ctle_v2b_diagnostic           # the full run: about 2–3 hours on 8 cores
python -m serdes_sim.ctle_v2b_analysis data/ml_equalizer/v2-stage1b-diagnostic
```

Every command, for PowerShell and WSL, is in
[ML_EQUALIZER_COMMANDS.md](docs/design_doc/ML_EQUALIZER_COMMANDS.md).

| Document | Content |
|---|---|
| [Proposal](docs/design_doc/ML_EQUALIZER_PROPOSAL.md) | The idea, the hypotheses, the rules and the status |
| [V2 plan](docs/design_doc/ML_EQUALIZER_V2_PLAN.md) | Stages, gates and the pass bar |
| [V2 benchmark](docs/design_doc/ML_EQUALIZER_BENCHMARK_3STAGE_V2.md) | The exact receiver model |
| [Reference notes](docs/design_doc/PAM4_SERDES_REFERENCE_NOTES.md) | What the PAM4, CTLE and COM references say |
| [V1 audit](docs/design_doc/ML_EQUALIZER_V1_AUDIT.md) | What V1 got right and wrong |

Contributions are welcome, especially measured channels, receiver
architectures, and new selectors to test against the benchmark.

## The DSP library and tutorials

**What does channel loss do to a PAM4 link, and how much can equalization and
error correction recover?** Reproducible Python simulations and seven tested
tutorials explore that. The committed examples use a synthetic channel;
IEEE 802.3ck channel data is an optional local input.

![Eyes before and after equalization, pulse response, BER by receiver, FEC cliff](docs/figures/overview.png)

*Synthetic 26 dB lossy channel. The figure is generated by `python examples/overview_figure.py`; it is not measured-channel data or a hardware result.*

### Start here

1. [Channel and pulse response](notebooks/01_channel_and_pulse_response.ipynb): loss, ISI, peak-distortion analysis, and eyes
2. [Equalization](notebooks/02_equalization.ipynb): noise-aware CTLE tuning, FFE, DFE, and MLSE
3. [BER and confidence intervals](notebooks/03_ber_and_confidence.ipynb): simulation, theory, and uncertainty
4. [Adaptation and fixed point](notebooks/04_adaptation_and_fixed_point.ipynb): NLMS trade-offs, tap count, and coefficient precision
5. [DFE error bursts and FEC](notebooks/05_dfe_mlse_error_bursts_and_fec.ipynb): why BER alone does not predict FEC performance
6. [Reed-Solomon (KP4-style) FEC](notebooks/06_fec_kp4_reed_solomon.ipynb): decoder behavior and the waterfall
7. [Adaptive slicing and the FFE + MLSE hybrid](notebooks/07_adaptive_slicer_and_lms_mlse_hybrid.ipynb): tracking gain, offset, and drift

### Quick start

Run these commands from the repository root:

```bash
python -m pip install -e ".[dev,notebooks]"
python -m pytest -q
python examples/overview_figure.py
python scripts/fetch_ieee_channel.py  # optional; check IEEE posting terms first
```

The test suite includes unit tests and clean-kernel execution of all seven tutorials.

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

Correctness is checked against independent references: closed-form PAM4 theory, brute-force enumeration for worst-case eye and maximum-likelihood detection, the decoder against the binomial formula, the analytic CTLE tuner against simulation, and Touchstone round trips. Twenty-five deliberately planted bugs were caught by tests, which also found defects in earlier versions. See [validation details](docs/VALIDATION.md).

The tutorial link model is symbol-spaced. The V2 benchmark adds an oversampled receiver with clock-recovery proxies, crosstalk and random jitter. CDR loop dynamics, ADC quantization and nonlinear blocks are not modeled. Neither model is a standards-compliance tool or a validated hardware model. Least-squares training is an ideal reference, and BER confidence intervals assume independent bit errors. See [model assumptions and limits](docs/MODEL_AND_LIMITS.md).

## Video, provenance, and license

[![Watch the SerDes simulator overview](https://img.youtube.com/vi/1cnc2NmMRk0/hqdefault.jpg)](https://youtu.be/1cnc2NmMRk0)

The video covers the original simulator and predates this tested package and its validation work. The original exploratory notebooks remain under [legacy/](legacy/) as references, not supported tutorials. Their saved outputs were cleared; copied or adapted serdespy routines are acknowledged in [provenance](docs/PROVENANCE.md) and [third-party notices](THIRD_PARTY_NOTICES.md). The new `serdes_sim` package is a separate implementation.

This repository is licensed under the [MIT License](LICENSE). IEEE channel data is not redistributed; check its terms before sharing data or data-derived material.

## Project layout

- `src/serdes_sim/`: simulation library and the ML track
- `tests/`: unit, integration, and notebook tests
- `notebooks/`: executable tutorials
- `docs/design_doc/`: ML proposal, plan, benchmark definitions, commands and audit
- `docs/`: validation, model limits, provenance, and migration notes
- [Migration guide](docs/MIGRATION_GUIDE.md): migration map and project boundaries
- `examples/` and `scripts/`: figures and optional utilities
- `legacy/`: archived exploratory notebooks
