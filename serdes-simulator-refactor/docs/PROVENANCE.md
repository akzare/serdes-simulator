# Provenance and acknowledgements

Reviewed 2026-11-15 against the public `richard259/serdespy` source and its
MIT license. This is a focused source comparison, not a legal opinion or a
claim that every historical notebook statement has been independently traced.

## Legacy notebooks and serdespy

The legacy notebooks contain code copied or adapted from Richard Barrie's
[serdespy](https://github.com/richard259/serdespy). This is more than
inspiration. The comparison found exact or near-identical implementations in
the first notebook, including:

| Legacy notebook content | Corresponding serdespy source |
|---|---|
| Transmission-line ABCD helpers, frequency-to-impulse conversion, and zero padding | [`serdespy/chmodel.py`](https://github.com/richard259/serdespy/blob/main/serdespy/chmodel.py) |
| PAM4/NRZ mapping, decisions, signal generation, and FFE helpers | [`serdespy/signal.py`](https://github.com/richard259/serdespy/blob/main/serdespy/signal.py) |
| PRBS/PRQS generators and checkers | [`serdespy/prs.py`](https://github.com/richard259/serdespy/blob/main/serdespy/prs.py) |
| Transmitter FIR, oversampling, jitter, and resampling methods | [`serdespy/transmitter.py`](https://github.com/richard259/serdespy/blob/main/serdespy/transmitter.py) |
| Receiver FFE/DFE and noise methods | [`serdespy/receiver.py`](https://github.com/richard259/serdespy/blob/main/serdespy/receiver.py) |
| Eye plotting helpers and four-port differential conversion | [`serdespy/eye_diagram.py`](https://github.com/richard259/serdespy/blob/main/serdespy/eye_diagram.py), [`serdespy/four_port_to_diff.py`](https://github.com/richard259/serdespy/blob/main/serdespy/four_port_to_diff.py) |

The upstream repository's [MIT license](https://github.com/richard259/serdespy/blob/main/LICENSE)
permits this use when its required notice and permission terms are retained.
See [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md). Historical
notebook outputs have been cleared. The lecture-slide exercise text was
replaced with a short, original description.

The new `serdes_sim` package was written as a separate implementation. A
targeted comparison of corresponding package modules found no multi-line exact
code matches; common algorithms and mathematical formulas are expected to
overlap. This comparison does not establish independent authorship for every
line.

## Reed-Solomon implementation in the legacy notebook

The original legacy `serdes_model_sim.ipynb` contained a copy of
[`serdespy/reedsolo.py`](https://github.com/richard259/serdespy/blob/1bfdf8f008a57769640a68318418f4503bdfc772/serdespy/reedsolo.py),
added to serdespy in commit
[`1bfdf8f`](https://github.com/richard259/serdespy/commit/1bfdf8f008a57769640a68318418f4503bdfc772).
The notebook version is 70,999 characters compared with 71,000 upstream; its
first shebang was replaced by `import numpy as np`, and the remaining source
matched. That large source cell has now been removed; the archived experiment
imports the published `reedsolo` package instead.

The upstream serdespy MIT notice is included in
[`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md). The Reed-Solomon
package is an optional dependency of the archived notebook only; it is not
bundled. The package's `serdes_sim.fec` implementation is separate code and
does not import `reedsolo`.

## IEEE 802.3ck example channel

The IEEE 802.3ck task-force tools page publicly links the example channel
archive, but the page does not state a clear license or redistribution grant.
No channel data is included in this repository. The downloader is opt-in and
stores data locally. Committed notebook outputs and figures are regenerated
using the synthetic channel so they do not depend on redistribution rights or
on the local presence of the IEEE file.

Before distributing the data or publishing plots specifically derived from
it, check the current IEEE posting terms and cite the source. The optional
channel-specific test runs only if a user has supplied the file locally.

## Standards and algorithms

PAM4 mapping, PRBS conventions, and KP4-style parameters follow commonly
published standards descriptions. Exact standards clauses have not been
independently checked. The project is educational and makes no compliance
claim; see [`MODEL_AND_LIMITS.md`](MODEL_AND_LIMITS.md).

NLMS, least-squares/Wiener filtering, Viterbi detection, minimum-phase
cepstral construction, confidence intervals, and the Reed-Solomon package
implementation are standard algorithms. Their package implementations are
tested against independent references described in
[`VALIDATION.md`](VALIDATION.md).

## AI assistance

AI tools assisted with parts of the refactor under the repository author's
direction. The author is responsible for reviewing the source, tests, and
provenance and for following any applicable organizational policies.

## Project license

The root [MIT license](../../LICENSE) applies to original project material.
Third-party code and data remain subject to their own terms.
