# SerDes Equalizer Lab: pick the best PAM4 CTLE setting without a search

[![Tests](https://github.com/akzare/serdes-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/serdes-simulator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)

**Can a receiver choose its equalizer setting from one short recording? In
this simulator, yes.** A physics model picks from 1,715 settings and loses
only 0.02 to 0.06 dB on average, with about 65 times fewer symbols than a
fast search. Machine learning was tested for and not needed: on a receiver
that cannot record half a symbol later, the physics pick still loses only
0.03 to 0.08 dB, under the 0.1 dB bar set in advance.

<p align="center">
  <img src="docs/figures/selection_cost.png" width="560" alt="Eye SNR lost against the symbols used before the choice, on a log scale. Physics selector: 17,600 symbols, 0.04 dB lost on average. Fast search: about 1.2 million symbols, 0.12 dB. Long search: about 11 million symbols, 0.05 dB.">
</p>

How to read the figure (simulation results, 80 test links for each of four
receiver designs):

- **CTLE:** the receiver's analog input filter. It boosts the high
  frequencies that the channel (a board trace or cable) weakens. Which of
  its 1,715 settings is best depends on the link.
- **Eye SNR lost** (dB, lower is better): how far the chosen setting's
  signal quality falls below the best setting's. Every setting is simulated
  on every link, so the best is known.
- **Symbols:** known PAM4 test symbols (4 levels, 2 bits each) used before
  the choice.
- **Physics selector:** records 17,600 symbols at four settings (one of them
  half a symbol later) and computes the eye SNR of all 1,715.
- **Fast and long search:** try about 110 settings one by one, with about
  10,000 or 100,000 symbols per try.
- Dots: the mean over the four receivers. Bars: their range.

## Three practical results

1. **The setting matters.** The best of the 1,715 settings beats one fixed
   setting by 0.9 to 2.7 dB of eye SNR on average, depending on the
   receiver.
2. **Physics matches a long search at a fraction of the cost.** The long
   search uses about 11 million symbols and loses 0.005 to 0.13 dB; physics
   uses 17,600 (about 600 times fewer) and loses 0.02 to 0.06 dB. On the
   receiver that is hardest for the search, physics loses half as much:
   0.06 against 0.13 dB.
3. **Short tries cannot replace a search, but one can check the pick.** One
   try of about 10,000 symbols misjudges a setting by 0.12 to 0.14 dB, more
   than the gaps between the best settings. A search of about 114 such tries
   therefore keeps a lucky setting and loses 0.08 to 0.19 dB. One short try
   confirms the physics pick; more tries did not improve it.

## Try it

With Python 3.10 or newer, from the repository root, install once with
`python -m pip install -e ".[dev,demo]"`. Then:

```bash
python examples/pick_ctle.py                             # one new link, about 75 seconds
python examples/pick_ctle.py --receiver P4 --seed 8100   # receiver design P4 (of P1 to P4), another link
python -m pytest -q                                      # every test, 8 to 10 minutes
```

The first command simulates a link that no test used, lets the physics
selector pick, and measures all 1,715 settings to find the true best. On a
4-core laptop it printed:

```text
Recording the link, predicting every setting, and measuring all of them to check...
Link: 15.9 dB channel loss at half the symbol rate, with crosstalk from two neighbor links (new link, seed 8001)
Receiver P1: a 6-tap FFE, Mueller-Muller clock recovery

Physics pick   ctle-S1-L0-M2-H3      16.75 dB eye SNR, from 17,600 known symbols
True best      ctle-S1-L0-M4-H0      16.78 dB, after measuring all 1,715 settings (171.5 million symbols)
Fixed setting  ctle-S0-L2-M2-H2      15.67 dB

The physics pick is 0.03 dB below the true best and 1.08 dB better than the fixed setting.
Done in 76 s.
```

The four receiver designs are described in the
[results](docs/RESULTS.md#the-four-receivers). The data runs behind the
results take hours; see the
[commands document](docs/design_doc/ML_EQUALIZER_COMMANDS.md).

## Tutorials

The package is also a general PAM4 link simulator. Seven tested Jupyter
notebooks ask: what does channel loss do to a PAM4 link, and how much can
equalization and error correction recover?

| Notebook | What it shows |
|---|---|
| [1. Channel and pulse response](notebooks/01_channel_and_pulse_response.ipynb) | Loss, intersymbol interference, worst-case eyes |
| [2. Equalization](notebooks/02_equalization.ipynb) | Noise-aware CTLE tuning, the digital equalizers (FFE, DFE) and a sequence detector (MLSE) |
| [3. BER and confidence intervals](notebooks/03_ber_and_confidence.ipynb) | Bit error rate by simulation and by theory, with its uncertainty |
| [4. Adaptation and fixed point](notebooks/04_adaptation_and_fixed_point.ipynb) | How the equalizers adapt (NLMS), how many taps they need, and coefficient precision |
| [5. DFE error bursts and FEC](notebooks/05_dfe_mlse_error_bursts_and_fec.ipynb) | Why the bit error rate alone does not predict error correction (FEC) |
| [6. Reed-Solomon (KP4-style) FEC](notebooks/06_fec_kp4_reed_solomon.ipynb) | The error-correcting decoder and its waterfall curve |
| [7. Adaptive slicing and the FFE + MLSE hybrid](notebooks/07_adaptive_slicer_and_lms_mlse_hybrid.ipynb) | Tracking gain, offset and drift |

Install `".[dev,notebooks]"` to run them; `python -m pytest -q` also runs
each one.

## Learn more

| Document | What it explains |
|---|---|
| [Results](docs/RESULTS.md) | Terms, receivers, test links and every result |
| [Package guide](docs/PACKAGE_GUIDE.md) | Modules, validation and project layout |
| [Proposal](docs/design_doc/ML_EQUALIZER_PROPOSAL.md) | Idea, hypotheses, rules and status |
| [Plan](docs/design_doc/ML_EQUALIZER_V2_PLAN.md) | The steps, each with a pass-or-fail test fixed in advance |
| [Benchmark](docs/design_doc/ML_EQUALIZER_BENCHMARK_3STAGE_V2.md) | The exact receiver and link model |
| [Commands](docs/design_doc/ML_EQUALIZER_COMMANDS.md) | Every run, for Windows PowerShell and Linux |
| [Reference notes](docs/design_doc/PAM4_SERDES_REFERENCE_NOTES.md) | What the PAM4 and CTLE reference papers say |
| [First study's audit](docs/design_doc/ML_EQUALIZER_V1_AUDIT.md) | Why an earlier neural-network selector saved nothing |

## Limits

- **Simulation only.** Every number comes from a behavioral simulator with
  synthetic channels, not from hardware. It has no clock-recovery loop
  dynamics, ADC quantization or nonlinear circuits, and it is not a
  standards-compliance tool.
- **The project's own target is not met everywhere.** It asks for at most
  0.05 dB lost on average and at most 0.2 dB on 95% of links. On the hardest
  receiver the physics pick loses 0.060 dB on average and up to 0.28 dB on
  95% of links.
- **One artificial case is weak:** neighbor links whose clocks are locked to
  the link's own clock. There the pick loses 0.30 to 0.41 dB on three of the
  four receivers. Real neighbor clocks drift, as on the test links.
- **Still to do:** a fallback to a search when the check disappoints, and a
  final test on new links. Details:
  [model assumptions and limits](docs/MODEL_AND_LIMITS.md).

## License and citation

- The code is under the [MIT License](LICENSE). IEEE channel data is not
  included; check its terms before you share the data or anything made from
  it.
- Routines adapted from serdespy are credited in
  [provenance](docs/PROVENANCE.md) and the
  [third-party notices](THIRD_PARTY_NOTICES.md).
- To cite this work, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this
  repository" button reads it).
