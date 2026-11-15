# serdes-sim

A small, **tested** Python package for studying PAM4 SerDes receivers: how a lossy channel closes the eye, how a CTLE, FFE, DFE and MLSE open it again, what that costs in noise and bits, and how forward error correction changes the delivered error rate. Seven reproducible notebooks explore the model; tests check core algorithms and the documentation states what is not validated.

![Eyes before and after equalization, pulse response, BER by receiver, FEC cliff](docs/figures/overview.png)

*Synthetic 26 dB lossy channel. Top: eye before and after equalization. Bottom: pulse response, BER of three receivers with 95% intervals, and a Reed-Solomon failure curve. Reproduce with `python examples/overview_figure.py`.*

## What is in it

| If you want to… | Look at |
|---|---|
| understand ISI, pulse response and the 1/3 worst-case rule | notebook 1 |
| tune a CTLE for noise as well as loss, and **see the prediction checked against simulation** | notebook 2 |
| compare FFE, DFE and MLSE on one link | notebook 2 |
| know how many errors a BER measurement needs | notebook 3 |
| see what adaptation speed and coefficient word length cost | notebook 4 |
| see how DFE error bursts break the "independent errors" shortcut for FEC | notebook 5 |
| use or study a from-scratch Reed-Solomon (KP4-style) codec | notebook 6, `serdes_sim.fec` |
| track gain, offset and drift with an adaptive slicer, or decide between an equalizer and a sequence detector | notebook 7 |

### Notebooks (`notebooks/`, all executed, all runnable)

| # | Notebook | You learn |
|---|---|---|
| 1 | `01_channel_and_pulse_response` | loss → pulse response → ISI; peak-distortion analysis; sampling phase; synthetic channel; eye diagrams |
| 2 | `02_equalization` | CTLE tuning with colored noise (prediction vs simulation within a fraction of a percent); eyes stage by stage; FFE vs DFE vs MLSE |
| 3 | `03_ber_and_confidence` | simulation vs PAM4 theory; how wide a BER interval is for *k* errors; BER vs noise with proper error bars |
| 4 | `04_adaptation_and_fixed_point` | NLMS step-size trade-off against the least-squares floor; how many taps; how many coefficient bits |
| 5 | `05_dfe_mlse_error_bursts_and_fec` | error bursts, RS symbol errors per codeword, observed vs "independent-model" codeword failures |
| 6 | `06_fec_kp4_reed_solomon` | RS(544, 514): decoder behavior, formula vs decoder Monte Carlo, the waterfall |
| 7 | `07_adaptive_slicer_and_lms_mlse_hybrid` | tracking gain, offset and drift with a decision-directed slicer; threshold rules; robust level estimation; the FFE + MLSE hybrid, why the original experiment measured nothing, and when a hybrid pays |

The committed notebook outputs and figures use the synthetic channel. The IEEE 802.3ck channel is optional for local experiments; its posting terms are not asserted here, and it is not redistributed.

## Modules (`src/serdes_sim/`)

| Module | What it does |
|---|---|
| `prbs`, `signal` | PRBS generators; PAM4 Gray mapping (bits, symbol indices, levels) |
| `metrics` | dtype-safe bit-error counting; exact (Clopper-Pearson) BER intervals; error-run lengths |
| `channel` | lossy minimum-phase channel; symbol-spaced pulse response with sampling-phase selection |
| `touchstone`, `datasets` | Touchstone reader/writer, differential S21, impulse response from a measured channel; optional IEEE 802.3ck example |
| `tx`, `ctle`, `ctle_tuning` | TX FIR; CTLE and its aliased output noise; noise-aware CTLE search (MMSE objective) |
| `equalizers`, `adapt`, `mlse` | slicer, FFE, DFE; NLMS and least-squares training, partial-response targets; Viterbi detector |
| `pda`, `eye` | peak-distortion analysis; statistical and oversampled eye diagrams |
| `fixed_point` | coefficient quantization |
| `slicer`, `hybrid` | adaptive slicer (decision-directed, window thresholds, level estimators); FFE + MLSE hybrid with explicit alignment |
| `fec` | Reed-Solomon codec, KP4 study model, codeword-failure formula, per-codeword error counting |
| `link` | end-to-end symbol-spaced simulation with held-out test data |
| `plotting` | eye (density), pulse and BER-with-intervals plots (optional matplotlib) |

## Quick start

```bash
python -m pip install -e ".[dev,notebooks]"
python -m pytest -q                        # unit tests, plus notebook execution tests
python scripts/fetch_ieee_channel.py       # optional: the measured channel (read the IEEE terms first)
python examples/overview_figure.py         # regenerate the figure above
```

```python
from serdes_sim.channel import lossy_channel_impulse, ui_pulse_response
from serdes_sim.link import LinkConfig, simulate_link

pulse, cursor = ui_pulse_response(lossy_channel_impulse(14.0, samples_per_ui=16), 16)
result = simulate_link(LinkConfig(pulse=pulse, cursor=cursor, noise_sigma=0.1,
                                  ffe_pre=3, ffe_post=8, dfe_taps=3, adaptation="ls"))
print(result.ber, result.ci)          # BER and its 95 % interval
```

## Why you can trust it

Correctness is checked against independent references: closed-form theory (PAM4 BER, MMSE, CTLE response), brute-force enumeration (worst-case eye, maximum-likelihood detection), NLMS against least squares, and the decoder against the binomial formula. Twenty-five deliberate bugs were caught by tests, which also found defects in earlier versions of this repository. Details: [`docs/VALIDATION.md`](docs/VALIDATION.md).

## Scope and limits (read before quoting a number)

Symbol-spaced, linear, time-invariant link; ideal driver and sampler; white Gaussian input noise; floating-point equalizers; no crosstalk, jitter or clock recovery. Least-squares training is an *ideal reference*; notebook 4 shows what a simple adaptive algorithm costs. The KP4 parameters are used as commonly published and must be checked against the IEEE clause before any compliance claim. The full list is in [`docs/MODEL_AND_LIMITS.md`](docs/MODEL_AND_LIMITS.md).

## Provenance

The legacy notebooks contain code copied or adapted from the open-source [serdespy](https://github.com/richard259/serdespy) project. The new `serdes_sim` package is a separate implementation. See [`docs/PROVENANCE.md`](docs/PROVENANCE.md), [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md), and [`serdes-refactor-guide.md`](serdes-refactor-guide.md).

## Development

* Add a function the way the guide describes: test first, against an independent reference, then check the test can fail (`python scripts/mutation_check.py` automates this for the existing modules; extend its list).
* Notebooks are committed with outputs; re-execute them after code changes (`python -m pytest tests/test_notebooks.py`).
* [`CHANGELOG.md`](CHANGELOG.md) lists what changed in each version.
