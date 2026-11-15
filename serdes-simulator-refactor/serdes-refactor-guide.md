# SerDes simulator refactor

The supported project is the tested `serdes_sim` package plus seven focused
tutorial notebooks. The earlier exploratory notebooks are kept in `../legacy/`
for reference; they are not the supported API or tutorial path.

## What moved into the package

| Topic | Package modules |
|---|---|
| PRBS, Gray-coded PAM4, and BER statistics | `prbs`, `signal`, `metrics` |
| Channel loss, pulse response, Touchstone input, and optional datasets | `channel`, `touchstone`, `datasets` |
| TX FIR, CTLE, and noise-aware CTLE tuning | `tx`, `ctle`, `ctle_tuning` |
| Slicing, FFE/DFE, adaptation, and MLSE | `equalizers`, `adapt`, `slicer`, `mlse` |
| Link simulation, eyes, and peak-distortion analysis | `link`, `eye`, `pda` |
| Fixed-point coefficient quantization | `fixed_point` |
| Reed-Solomon study model and FEC analysis | `fec` |
| FFE + MLSE hybrid and figures | `hybrid`, `plotting` |

These are supported package APIs, not line-for-line ports of every old
notebook class. The package was implemented separately; the historical
notebooks contain code copied or adapted from serdespy. See
[`docs/PROVENANCE.md`](docs/PROVENANCE.md) and
[`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Tutorials

| Notebook | Focus |
|---|---|
| `01_channel_and_pulse_response` | Channel loss, ISI, pulse response, and eye diagrams |
| `02_equalization` | CTLE, FFE, DFE, and MLSE |
| `03_ber_and_confidence` | BER simulation and uncertainty |
| `04_adaptation_and_fixed_point` | NLMS adaptation and coefficient quantization |
| `05_dfe_mlse_error_bursts_and_fec` | Error bursts and their effect on FEC |
| `06_fec_kp4_reed_solomon` | KP4-style Reed-Solomon study model |
| `07_adaptive_slicer_and_lms_mlse_hybrid` | Adaptive slicing and the FFE + MLSE hybrid |

All committed outputs use the synthetic channel. IEEE 802.3ck data is an
optional local input and is not included in the repository. Its terms are not
asserted; see the provenance document before redistributing data or
data-derived material.

## Known boundaries

- The model is educational and symbol-spaced; it does not claim IEEE
  compliance or hardware accuracy.
- Clock recovery, crosstalk, sampling jitter, and a complete oversampled
  receiver are outside the current package scope.
- The KP4-style field parameters need verification against the relevant IEEE
  clause before making a compliance claim.
- Legacy notebook outputs are cleared, and those notebooks are not part of
  the clean-kernel test suite. RF PA/DPD material is kept separately from the
  wireline tutorials.

## Development and verification

From this directory:

```bash
python -m pip install -e ".[dev,notebooks]"
python -m pytest -q
python examples/overview_figure.py
```

The test suite includes unit tests and clean-kernel execution of all seven
tutorials. CI runs Python 3.10 and 3.12; local results and remote Actions
results should be reported separately.
