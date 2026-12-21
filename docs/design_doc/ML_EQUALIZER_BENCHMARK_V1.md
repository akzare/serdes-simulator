# ML-assisted equalization benchmark V1

## Status and scope

This document defines an earlier single-stage **simulator-only** pilot
profile. It is retained as a legacy control and does not define the current
Phase 0 direction, which uses a three-stage high/mid/low CTLE cascade as
described in the [ML equalizer proposal](ML_EQUALIZER_PROPOSAL.md). It is not
a hardware profile, device CTLE codebook, CMIS-compliance test, or claim that
this scenario set represents deployment conditions.

Use benchmark ID `ml-equalizer-sim-v1` and record it with every generated
scenario, result, and metric record.

The simulator currently lacks the SNR/LTP evaluator, a PRBS link source and
checker, a candidate evaluator with separate adaptation and measurement
sequences, and an ADC model. These are Phase 1 implementation work. The
benchmark below fixes their intended inputs and procedures before they are
implemented. Held-out acceptance margins remain deliberately unset until a
baseline pilot has been run on training/validation channel families only.
Freeze those margins before any final held-out evaluation.

## Fixed pilot profile

| Item | V1 definition |
|---|---|
| Channel | `lossy_channel_impulse`, with synthetic loss and skin-effect fraction below |
| Samples per UI | 16 |
| Reference CTLE | `(fz, fp1, fp2) = (0.10, 0.30, 0.90)` cycles/UI |
| Reference observation | 4,096 known PAM4 symbols through the reference CTLE |
| Initial model features | 16-tap least-squares pulse estimate (3 precursor, cursor, 12 postcursor) plus fit-residual RMS, extracted only from the reference observation |
| CTLE candidate catalog | The 49 strictly ordered candidates from the grid below with Nyquist peaking `>= 0 dB` |
| FFE | 3 precursor taps and 12 postcursor taps, floating point |
| Adaptation | NLMS, `mu=0.01`, 50,000 known PAM4 training symbols per candidate |
| Tuning measurement | 50,000 new known PAM4 symbols after adaptation, separate from the adaptation sequence |
| ADC | Ideal, unquantized floating-point samples; no clipping or ADC headroom constraint in V1 |
| Final BER measurement | PRBS-15 with seed 1, 400,000 checked bits per run, three independent noise seeds |
| Settling or hardware cost | None; do not model or report a hardware delay |

The channel/noise matrix is the Cartesian product of:

- Nyquist loss: `12`, `16`, and `20 dB`;
- `skin_fraction`: `0.35`, `0.50`, and `0.65`;
- `noise_sigma`: `0.05`, `0.10`, and `0.15` in PAM4-level units;
- random seeds: `1`, `2`, and `3`.

This gives 81 pilot scenarios across nine channel families: 45 train, 18
validation, and 18 test. The loss values are synthetic model inputs, not
measured insertion-loss claims. For each root seed, derive separate reference-observation, adaptation,
tuning-measurement, and test-noise streams using
`numpy.random.SeedSequence`; record the resulting child seeds and NumPy
version. Use the same reference observation, adaptation symbols and noise
realization, and tuning-measurement symbols and noise realization for every
CTLE candidate within a scenario (common random numbers).

### Leakage-safe channel-family split

Assign all noise levels and seeds for a channel family to the same split:

| Split | `(loss_db, skin_fraction)` families |
|---|---|
| Train | `(12, 0.35)`, `(12, 0.65)`, `(16, 0.50)`, `(20, 0.35)`, `(20, 0.65)` |
| Validation | `(12, 0.50)`, `(20, 0.50)` |
| Test | `(16, 0.35)`, `(16, 0.65)` |

Do not move scenarios between splits based on model or baseline results. This
small held-out set is a pilot for pipeline correctness and initial comparison,
not sufficient evidence for broad channel generalization.

## CTLE candidate catalog

Generate candidates deterministically from the current `tune_ctle` grid:

```text
fz  = (0.05, 0.10, 0.15, 0.20, 0.30)
fp1 = (0.20, 0.30, 0.40, 0.50)
fp2 = (0.60, 0.90, 1.30) cycles/UI
```

Keep a tuple only when `fz < fp1 < fp2` and
`ctle_peaking_db(fz, fp1, fp2) >= 0`. Sort lexicographically by `(fz, fp1,
fp2)` and assign IDs as `ctle-fz-{fz:.2f}-fp1-{fp1:.2f}-fp2-{fp2:.2f}`.
This yields 49 candidates;
the reference CTLE is in the catalog. The catalog is a simulation abstraction,
not a set of legal or safe device codes.

## Candidate evaluation and metrics

Every method uses the same reference observation, candidate catalog, NLMS
adaptation, tap counts, adaptation budget, tuning-measurement sequence, and
selection policy. The candidate evaluator must not use the true channel
impulse response or simulation seed as model input. Those values may only
generate scenarios, preserve reproducibility, or support explicitly labeled
oracle comparisons.

Fit the initial model's context features from the 4,096-symbol reference
observation only: estimate a 16-tap symbol-spaced pulse response spanning
three precursor taps, the cursor, and twelve postcursor taps, and append the
least-squares fit-residual RMS. Preserve the estimated absolute scale. The
candidate-conditioned model also receives the versioned simulated CTLE
candidate ID. Do not expose loss, `skin_fraction`, `noise_sigma`, random
seeds, or the true channel response as input features.

Calculate tuning metrics only at the ideal symbol-decision instant after the
FFE and before the slicer, using the separate post-adaptation measurement
sequence. Normalize its output using a scale estimated from the adaptation
sequence only. The primary quality metric is the minimum of the three
electrical-eye SNRs, using the electrical-lane definition in OIF-CMIS-05.3
§7.1.4:

```text
SNR_i = 0.5 * (mu[i+1] - mu[i])**2 / (std[i+1]**2 + std[i]**2)
SNR   = 10 * log10(min(SNR_i))
```

Use the [OIF-CMIS-05.3.pdf](OIF-CMIS-05.3.pdf) §7.1.4 LTP definition
as a secondary metric and guardrail:

```text
LTP_i = (P[i+1] + P[i]) / (2 * V[i])
LTP   = 10 * log10(min(LTP_i))
```

For this simulator-only profile, use a fixed 256-bin amplitude histogram over
normalized output levels `[-8, 8]`; use the same range and edges for every
candidate in a scenario. Identify the four highest-count local maxima, sorted
by amplitude, as the peak bins. For each peak, calculate its location and
standard deviation from the bin centers and counts in the peak bin and its
two neighboring bins on each side, using counts as weights; calculate peak
height as the mean count in those five bins. For each eye, valley height is
the minimum raw bin count strictly between its adjacent peak bins. If four
distinct ordered peak bins cannot be identified, mark the measurement
invalid. Record peak and valley counts and out-of-range samples. Treat a
zero-valley LTP as censored/saturated, not as an unbounded numeric reward.
These histogram settings are benchmark conventions, not CMIS-mandated
binning. Label results “CMIS-style” only; do not claim CMIS compliance.

Candidate selection may use tuning-measurement SNR/LTP and known training
errors. Final PRBS BER is evaluation-only and must never feed candidate
selection, model fitting, hyperparameter selection, or stopping-rule tuning.
Report BER with checked-bit and bit-error counts, the existing independent-bit
confidence interval, and symbol error-run statistics. Interpret that interval
cautiously because equalizer errors may be bursty.

The current PRBS generator supports order 15 with taps `(15, 14)`. Use PRBS
seed `1` for every final-test run; use noise seeds `101`, `102`, and `103` for
the three repeats. Different LFSR seeds are cyclic shifts of the same
maximal-length sequence, not independent patterns. Map consecutive PRBS bits
to PAM4 with the package's existing MSB-first Gray mapping. Generate 400,064
bits and discard the first 64 warm-up bits (32 aligned symbols), leaving
400,000 checked bits. Check the known sequence without resynchronization and
apply the same alignment and warm-up rule to every candidate. PRBS integration
into the link path is Phase 1 work.

## Baselines and search budget

Compare these policies on identical scenarios and per-candidate FFE budgets:

1. **Fixed reference:** use the reference CTLE and conventional NLMS FFE.
2. **Coarse-to-fine search:** evaluate every other index on each CTLE-grid
   axis (8 valid coarse candidates). Select the best coarse candidate by
   minimum-eye SNR, then LTP, then stable candidate ID. Evaluate all remaining
   full-catalog candidates within Chebyshev grid-index distance 1 of that
   winner. This deterministic baseline uses at most 25 full candidate
   evaluations.
3. **Full-grid search:** evaluate all 49 candidates with the same evaluator;
   this is the exhaustive simulation reference, not the preferred runtime
   baseline.
4. **Existing CTLE MMSE tuner:** report separately as an idealized oracle
   reference only. It has access to the channel impulse response and predicts
   Wiener-FFE MMSE-SNR, so it is not a fair observable-input search baseline.

The ML policy may score all catalog entries in software, but its full
candidate-evaluation count must include only candidates actually run through
the common adaptation and tuning-measurement procedure. Report both counts,
training symbols consumed, and host runtime. Do not assign a synthetic
settling penalty in V1.

## Pilot and acceptance gate

First implement the evaluator and required observables, then run the fixed and
coarse-to-fine baselines on training and validation families. Use those runs
to check reproducibility, metric behavior, candidate cost, and measurement
variability. Before opening the held-out test families, record the numerical
cost-reduction target and quality noninferiority margins in the experiment
results. The ML policy must be compared against the coarse-to-fine baseline
with paired scenarios and equal measurement budgets; inference time alone is
not evidence of savings.

For this legacy single-stage V1 pilot, the profile is frozen when the
scenario split, evaluator, and coarse-to-fine baseline are reproducible and
the acceptance margins are frozen before held-out evaluation. This does not
complete Phase 0 of the current three-stage direction; that profile and its
benchmark are defined in the
[three-stage benchmark specification](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md).
