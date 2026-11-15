# SerDes Simulator

[![Tests](https://github.com/akzare/serdes-simulator/actions/workflows/serdes-simulator-refactor.yml/badge.svg)](https://github.com/akzare/serdes-simulator/actions/workflows/serdes-simulator-refactor.yml)

**What does channel loss do to a PAM4 link, and how much can equalization and error correction recover?**
This project explores that with reproducible Python simulations and seven tested tutorials. Committed examples use a synthetic channel. An IEEE 802.3ck channel is an optional local input.

![Eyes before and after equalization, pulse response, BER by receiver, FEC cliff](serdes-simulator-refactor/docs/figures/overview.png)

The figure is produced by `examples/overview_figure.py` (seeded). The BER points are simulation experiments, not hardware results or compliance claims.

*Synthetic 26 dB lossy channel. The figure illustrates the eye, pulse response,
BER intervals, and Reed-Solomon failure curve; it is not measured-channel data.*

## Start here

1. [Channel and pulse response](serdes-simulator-refactor/notebooks/01_channel_and_pulse_response.ipynb): loss, ISI, peak-distortion analysis, eyes
2. [Equalization](serdes-simulator-refactor/notebooks/02_equalization.ipynb): noise-aware CTLE tuning (checked against simulation), FFE, DFE, MLSE
3. [BER and confidence intervals](serdes-simulator-refactor/notebooks/03_ber_and_confidence.ipynb): how many errors a BER needs
4. [Adaptation and fixed point](serdes-simulator-refactor/notebooks/04_adaptation_and_fixed_point.ipynb): NLMS trade-offs, taps, coefficient bits
5. [DFE error bursts and FEC](serdes-simulator-refactor/notebooks/05_dfe_mlse_error_bursts_and_fec.ipynb): why BER alone does not predict FEC performance
6. [Reed-Solomon (KP4-style) FEC](serdes-simulator-refactor/notebooks/06_fec_kp4_reed_solomon.ipynb): a from-scratch codec and its waterfall
7. [Adaptive slicing and the FFE + MLSE hybrid](serdes-simulator-refactor/notebooks/07_adaptive_slicer_and_lms_mlse_hybrid.ipynb): tracking gain, offset and drift; threshold rules; why the original hybrid experiment measured nothing

```bash
cd serdes-simulator-refactor
python -m pip install -e ".[dev,notebooks]"
python -m pytest -q                         # unit tests and notebook execution
python scripts/fetch_ieee_channel.py        # optional local data; check IEEE posting terms first
python examples/overview_figure.py
```

## How do we know it is right?

By independent references rather than plausibility: closed-form PAM4 theory, brute-force enumeration for the worst-case eye and maximum-likelihood detection, the decoder against the binomial formula, the analytic CTLE tuner against simulation, and Touchstone write/read round trips. Twenty-five deliberately planted bugs were caught by tests, which also found real defects in earlier versions. See [`docs/VALIDATION.md`](serdes-simulator-refactor/docs/VALIDATION.md).

## Scope

An educational, symbol-spaced model, not a standards-compliance tool or a validated hardware model. It does not yet model clock recovery, sampling jitter, crosstalk, or a full oversampled receiver. Least-squares training is an ideal reference. Confidence intervals assume independent bit errors and understate uncertainty when errors are correlated (notebook 5 shows when). The Reed-Solomon code parameters must be checked against the IEEE clause before any compliance claim. Full list: [`docs/MODEL_AND_LIMITS.md`](serdes-simulator-refactor/docs/MODEL_AND_LIMITS.md).

<<<<<<< HEAD
YouTube: https://youtu.be/1cnc2NmMRk0?si=wmhQZmho5rk5roHt

=======
## Project map

- [`serdes-simulator-refactor/src/serdes_sim/`](serdes-simulator-refactor/src/serdes_sim/): the tested simulation building blocks
- [`serdes-simulator-refactor/tests/`](serdes-simulator-refactor/tests/): unit, integration and notebook tests
- [`serdes-simulator-refactor/notebooks/`](serdes-simulator-refactor/notebooks/): the executed tutorials
- [`serdes-simulator-refactor/docs/`](serdes-simulator-refactor/docs/): validation, model limits, and provenance
- [`serdes-simulator-refactor/serdes-refactor-guide.md`](serdes-simulator-refactor/serdes-refactor-guide.md): migration map with status
- [`legacy/`](legacy/): original exploratory notebooks with saved outputs cleared

### Video overview

[![Watch the SerDes simulator overview](https://img.youtube.com/vi/1cnc2NmMRk0/hqdefault.jpg)](https://youtu.be/1cnc2NmMRk0)

[Watch on YouTube](https://youtu.be/1cnc2NmMRk0). A narrated overview of the original simulator, generated with NotebookLM; it predates the tested package and does not cover the validation work.

## Provenance

The original notebooks remain under [`legacy/`](legacy/) as exploratory references; they are not the supported tutorial path. Saved outputs have been cleared, copied/adapted serdespy routines are acknowledged, and the large Reed-Solomon source cell now imports the published package. See [PROVENANCE.md](serdes-simulator-refactor/docs/PROVENANCE.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License and acknowledgement

This repository is licensed under the [MIT License](LICENSE). Portions of the legacy notebooks were copied or adapted from Richard Barrie's [serdespy](https://github.com/richard259/serdespy); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the [provenance record](serdes-simulator-refactor/docs/PROVENANCE.md). The new package is a separate implementation of the documented algorithms.
>>>>>>> 7f68619 (refactor: prepare SerDes simulator v0.2)
