# How do we know the results are right?

A simulator is only worth presenting if you can say *why* its numbers deserve trust. This page lists the independent checks behind the package: what is compared with what, where to find the test, and what it showed. It also records the bugs this process caught, including three in earlier versions of this very repository.

The core checks are reproducible: `python -m pytest -q` runs the unit tests and clean-kernel tutorial executions. The optional external-channel smoke test is skipped unless a user supplies the data locally. Numbers quoted from tutorials are printed by their committed synthetic-channel outputs.

## 1 · Checks against closed forms and theory

| Claim | Independent reference | Result | Where |
|---|---|---|---|
| Ideal-channel BER follows Gray-coded PAM4 theory | 0.75 · Q(1/σ) | simulation / theory = 1.03, 0.95, 0.98, 0.99, 1.00, 1.00, 1.00 for σ = 0.30 … 0.60 (600 000 symbols each; 0.95 sits inside its own sampling noise); unit tests require 0.96 … 1.04 at σ = 0.5 and 0.6 with 300 000 symbols | `tests/test_link.py`, notebook 3 |
| Worst-case PAM4 eye opening (peak-distortion formula) | exhaustive enumeration of every data pattern | equal to 1e-9 for 25 random pulses; also equals the decision samples of an oversampled eye built from 200 000 random symbols | `tests/test_pda.py` |
| Channel loss at Nyquist | the requested dB value | exact to 1e-9 for every loss / skin-dielectric split | `tests/test_channel.py` |
| Minimum-phase impulse response | its target magnitude response | matches to 1e-3, DC gain 1, energy front-loaded | `tests/test_channel.py` |
| Digital CTLE | analytic H(s) | within 0.05 dB up to Nyquist | `tests/test_tx_ctle.py` |
| Single-tap MMSE | P·v/(P+v) | exact to 1e-12 | `tests/test_ctle_tuning.py` |
| Colored-noise MMSE | invariance: an invertible filter applied to signal and noise leaves the MMSE unchanged | within 1 % with 60 taps | `tests/test_ctle_tuning.py` |
| RS code failure probability | binomial tail P(errors > t) | the real decoder's Monte Carlo failure rate contains the formula within a 99 % interval | `tests/test_fec.py`, notebook 6 |
| PRBS sequences | independent recurrence written separately in the test; ±1 autocorrelation of an m-sequence is −1 at every lag | exact | `tests/test_prbs.py` |

## 2 · Checks of one implementation against another

| Claim | Reference implementation | Result | Where |
|---|---|---|---|
| NLMS converges to the right taps | batch least squares (Wiener solution) | taps differ by less than 0.02 | `tests/test_adapt.py` |
| Least squares is exact without noise | known pulse | taps recovered to 1e-9, residual below 1e-18 | `tests/test_adapt.py` |
| Viterbi detector is maximum likelihood | brute-force search over all 4^6 sequences and all start states | same path metric on 8 random heavy-noise cases | `tests/test_mlse.py` |
| Reed-Solomon decoder is correct | generator roots, exhaustive random patterns | every pattern of 1 … t errors corrected (600 trials on a small code), beyond t never returns the original word, KP4 corrects 15 and flags 16 and 25 | `tests/test_fec.py` |
| Touchstone reader | write-then-read in RI, MA and dB, 2- and 4-port | exact to 1e-9 | `tests/test_touchstone.py` |
| Adaptive slicer and window thresholds are faithful ports | the **original notebook code**, executed side by side on 12 random inputs, and a golden file produced by running it | decisions identical; thresholds equal to 4e-16 (slicer) and 7e-14 (window thresholds); `Slicer` class paths (histogram levels, soft slice, fine tune, SNR) identical on 10 random inputs | `tests/test_slicer.py` (golden file `tests/data/legacy_slicer_golden.npz`) |
| Window thresholds | a naive per-sample loop | match to 1e-9 for four window / weight combinations | `tests/test_slicer.py` |
| `equal_q` threshold rule | its definition: equal distance in standard deviations from each level | satisfied to 1e-9 on adaptively estimated statistics | `tests/test_slicer.py` |
| Hybrid receiver is aligned and out of sample | noise-free ISI channel, all four receiver variants | zero errors; scoring starts after the training span | `tests/test_hybrid.py` |
| Raw-sample MLSE with the full channel is the maximum-likelihood receiver | it must beat every equalizer-based receiver | 20 to 25 times fewer errors than FFE plus slicer; estimated-channel detector within a factor of two | `tests/test_hybrid.py`, notebook 7 |
| Confidence intervals at very large bit counts | chi-square (Poisson) relation, accurate for small p | agree to 1e-4 relative for 1 … 10 000 errors in 10⁹ bits | `tests/test_metrics.py` |

## 3 · Tuner prediction against simulation

The CTLE tuner scores candidates with an analytic MMSE. The tests compare its
prediction with the residual error of a least-squares FFE trained in the
simulator on the same synthetic pulse and noise. This checks the noise model
without relying on measured-channel data. `tests/test_ctle_tuning.py` enforces
agreement within 5 %.

## 4 · Optional external channel data

The repository does not include IEEE channel data or measured-data golden
values. If a user supplies the optional IEEE 802.3ck file locally,
`tests/test_touchstone.py` performs a structural smoke test of parsing,
differential conversion, and impulse generation. It deliberately does not
assert or publish measurements derived from that file. Check the current
posting terms before redistributing the data or data-derived plots.

## 5 · Mutation checks

A passing test suite proves little if the tests cannot fail. For every new module, a line was deliberately broken, one at a time, and the relevant tests were run (`python scripts/mutation_check.py` repeats the experiment (it needs pytest and restores every file it touches)):

* slicer: equal-Q weights · exponential-average weights · sliding-window off by one · legacy correction sign · fine-tune direction · hybrid: decision delay · cascade tap · detector start without an FFE · scoring including the training span
* traceback predecessor in the Viterbi detector · worst-case ISI factor · noise term removed from the MMSE · autocovariance factor · band edge counted twice · Forney exponent · failure-threshold off by one · SDD21 sign · dB conversion · MLSE misalignment by one symbol · one-sided confidence tail · DFE feedback rows not reversed · ISI ratio without removing the main cursor · eye decision instant · missing saturation · pulse amplitude divided by the oversampling factor

All 25 deliberate bugs were caught by at least one test (v0.2 added the slicer and hybrid modules to the list). Earlier in the work a test of mine also failed to catch a changed PRBS tap (the reciprocal polynomial is also maximal-length); an independent-recurrence test was added.

## 6 · Bugs this process found

These are real defects, some in code that had already been published in this repository:

1. **Unsigned wraparound in the original bit-error counter** (`prqs_checker` of the original notebooks): subtracting `uint8` symbols wraps (0 − 2 = 254), so a received symbol two levels low was counted as one bit error instead of two. `metrics.count_bit_errors` compares Gray bits instead and has a regression test.
2. **Wrong pulse amplitude scaling** in an earlier `ui_pulse_response` (an extra division by the oversampling factor, visible only with `normalize=False`). Fixed and tested with a unit-amplitude check.
3. **Wrong confidence interval at large bit counts** in an earlier `ber_confidence_interval`: `scipy.stats.beta.ppf` returned a lower bound *above* the estimate for 1000 errors in 10⁹ bits. Found while drawing a table in notebook 3; replaced by a root finder on `betainc` and checked against the chi-square relation.
4. **Band-edge double counting** in the aliased noise spectrum, caught by the flat-spectrum test.
5. **A flawed modeling assumption** in the first CTLE tuner (treating colored noise as white made a low-pass filter look like free gain). Caught by a test, replaced by exact colored-noise MMSE, then validated against simulation (section 3).

6. **Three defects in the original adaptive and hybrid code** (found while porting; the port reproduces the original on request and documents each): the original hybrid experiment has no decision-delay alignment and scores against the same-index symbol, so every stage reports a symbol error rate of about 0.75 (chance) and the trained FFE taps are near zero; the original threshold correction `(s1 - s0)**2 / (2 * (m1 - m0))` is non-negative whichever level is noisier and negligible in practice; and the "four tallest histogram bins" level estimator found the right levels in only 3 to 16 of 20 trials at every noise level from 0.05 to 0.5 (smoothed peaks and k-means: 20 of 20). A flaw in my own first version of the maximum-likelihood baseline (it dropped the channel's precursor tap) was caught by comparing it with the estimated-channel detector.

## 7 · Claims corrected after measurement

While writing the notebooks, three sentences drafted from expectation were contradicted by the data and rewritten: MLSE errors are *not* isolated (mean run 2.4 symbols, longest 9); 6 coefficient bits are *not* enough on this link (the BER is about twice the float value; 7 to 8 bits come within about 15 %); and the "independent errors" shortcut for FEC is *pessimistic*, not optimistic, for these receivers (notebook 5).

## 8 · What is not validated

* Absolute agreement with any hardware or with a commercial simulator.
* The KP4 code parameters (field polynomial and root offset) against the IEEE 802.3 clause.
* Behavior with crosstalk, jitter, clock recovery, sampler bandwidth, or non-white noise: none of these are modeled. See `docs/MODEL_AND_LIMITS.md`.
