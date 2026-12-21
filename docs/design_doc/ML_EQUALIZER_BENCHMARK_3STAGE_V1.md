# Three-stage CTLE benchmark V1

## Status and scope

This document defines the first three-stage, simulator-only CTLE benchmark
for the [ML equalizer proposal](ML_EQUALIZER_PROPOSAL.md). Its benchmark ID is
`ml-equalizer-3stage-sim-v1`. It compares a conventional coarse-to-fine
search with a deterministic candidate-conditioned ranker over a finite
high/mid/low CTLE catalog.

The stage responses, channel families, and noise source below are explicit
behavioral assumptions, not a transistor-level model, device codebook,
hardware recommendation, CMIS test, or claim about deployment performance.
The single-stage [`ML_EQUALIZER_BENCHMARK_V1.md`](ML_EQUALIZER_BENCHMARK_V1.md)
remains a separate legacy control and is not mixed into this benchmark.

Phase 1A covers the cascade, reference observation, minimum-eye SNR,
candidate evaluator, and conventional baseline. Phase 1B adds LTP, PRBS
validation, and selected impairment families after the Phase 1A results are
reproducible. Neither phase models an ADC, clipping, CDR, or hardware
settling.

## Receiver and signal model

The modeled chain is:

```text
known PAM4 symbols -> ideal TX pulse -> synthetic LTI channel
    -> receiver-input AWGN -> low CTLE -> mid CTLE -> high CTLE
    -> fixed unity-gain buffer -> ideal sampler -> floating-point FFE
```

Use 16 samples/UI and frequencies in cycles/UI. Each CTLE section is the
existing one-zero/two-pole analog behavioral form:

```text
H_i(s) = (1 + s/(2*pi*fz_i))
         / ((1 + s/(2*pi*fp1_i)) * (1 + s/(2*pi*fp2_i)))
```

Here `s` is in radians/UI. Each section has unity DC gain, is discretized
with the bilinear transform without pre-warping, and uses the same
samples/UI. The cascade transfer is `H_L(s) * H_M(s) * H_H(s)`. The fixed
buffer has gain `1.0` (0 dB), no frequency response, and no added noise.
Preserve absolute signal scale through the cascade; do not normalize each
section or the combined pulse to its cursor before evaluation.

The buffer and stages are ideal linear blocks. There is no inter-stage
loading, saturation, quantization, or independent CTLE-stage noise. The
noise source is white Gaussian noise added at the receiver input, after the
channel and before the CTLE cascade. A candidate's noise therefore passes
through the same three CTLE sections and buffer as its signal. For
oversampled input-noise standard deviation `sigma_in`, the one-sided
symbol-rate output PSD is:

```text
S_v(f) = (sigma_in**2 / samples_per_ui)
         * sum_m |H_L(f+m) * H_M(f+m) * H_H(f+m)|**2
```

Include only aliases where `-samples_per_ui/2 <= f+m <
samples_per_ui/2`, for `0 <= f <= 0.5`. Equivalently, Phase 1A may generate
the same white-noise realization at the oversampled input and filter it
through each candidate cascade before sampling. Use common random numbers
across candidates within a scenario; do not replace the colored output noise
with candidate-independent symbol-rate AWGN. `sigma_in` is specified in
PAM4-level units per oversampled sample. This source excludes transmitter
noise, channel-generated noise, and noise from physical CTLE stages.

The symbol-spaced evaluator uses a 96-tap minimum-phase spectral factor of
this folded PSD, calculated on a 2,048-point frequency grid. It filters the
same symbol-rate white innovations for every candidate; the finite FIR is an
approximation to the declared PSD and its length/grid are part of this
benchmark version.

## Finite CTLE catalog

The catalog contains five complete settings for each stage. The first
zero-frequency setting has the strongest peaking; increasing `fz` reduces
peaking. Pole frequencies are fixed per stage to establish distinct
low-, mid-, and high-frequency response regions.

| Stage | `fp1` | `fp2` | `fz` settings, cycles/UI | Gain at 0.5 cycles/UI, dB |
|---|---:|---:|---|---|
| Low | 0.15 | 0.60 | 0.070, 0.078, 0.085, 0.093, 0.100 | 4.04, 3.12, 2.39, 1.64, 1.03 |
| Mid | 0.35 | 1.00 | 0.140, 0.158, 0.175, 0.193, 0.210 | 5.59, 4.62, 3.82, 3.07, 2.44 |
| High | 0.70 | 1.50 | 0.280, 0.315, 0.350, 0.385, 0.420 | 3.97, 3.22, 2.58, 2.04, 1.59 |

Each row's gain values correspond to its `fz` settings in order and are
relative to that section's DC gain. The cascade's gain at Nyquist ranges
from approximately 5.05 to 13.60 dB. These values document this synthetic
catalog; they are not specifications for physical stages.

Index each stage's settings from 0 to 4 in table order. A complete candidate
is `(L_i, M_j, H_k)` with stable ID `ctle-L{i}-M{j}-H{k}`. All
`5 * 5 * 5 = 125` tuples are valid: every section has `fz < fp1 < fp2`,
and no additional combination constraint is applied. Retain all 125 in the
benchmark, including weak and strong peaking combinations, to avoid
result-driven pruning.

Candidate IDs are lookup and logging keys only. Give a model the normalized
physical zero-frequency descriptors:

```text
u_L = (fz_L - 0.070) / (0.100 - 0.070)
u_M = (fz_M - 0.140) / (0.210 - 0.140)
u_H = (fz_H - 0.280) / (0.420 - 0.280)
```

Do not use the tuple ID or its integer encoding as a continuous feature. The
fixed pole frequencies are part of the benchmark version. Changing a stage
response, codebook, constraint, or buffer definition requires a new
benchmark version.

The reference CTLE uses the center setting `(L_2, M_2, H_2)`, with
`fz = (0.085, 0.175, 0.350)` cycles/UI. It is included in the catalog.

## Channel and scenario matrix

Use the existing minimum-phase lossy-channel model, with synthetic
Nyquist-frequency loss and skin-effect fraction:

- loss at 0.5 cycles/UI: `12`, `16`, or `20 dB`;
- `skin_fraction`: `0.35`, `0.50`, or `0.65`;
- receiver-input `noise_sigma`: `0.05`, `0.10`, or `0.15`;
- noise/root seeds: `1`, `2`, or `3`.

The channel is loss-only and single-ended in Phase 1A. Do not add echoes,
aggressor coupling, jitter, RLM, TX FFE, or nonlinearities to this matrix.
Each `(loss_db, skin_fraction)` pair is a channel family; the nine noise and
seed combinations within it always remain in the same data split.

| Split | `(loss_db, skin_fraction)` families |
|---|---|
| Train | `(12, 0.35)`, `(12, 0.65)`, `(16, 0.50)`, `(20, 0.35)`, `(20, 0.65)` |
| Validation | `(12, 0.50)`, `(20, 0.50)` |
| Test | `(16, 0.35)`, `(16, 0.65)` |

This yields 81 scenarios: 45 train, 18 validation, and 18 test. These small
partitions check the pipeline and initial generalization behavior; they are
not broad evidence about channel populations. Do not move families between
splits after inspecting results.

Derive independent reference-observation, adaptation, tuning-measurement,
and final-test streams from each root seed with `numpy.random.SeedSequence`.
Record child seeds, NumPy version, benchmark ID, simulator version, scenario
parameters, and candidate catalog version. Use the same input symbol/noise
streams for every candidate in one scenario. The CTLE-filtered noise outputs
will differ because the candidate transfer functions differ.

## Reference features and candidate evaluation

For each scenario, capture one 4,096-symbol known-PAM4 reference observation
through the center CTLE. Estimate a 16-tap symbol-spaced pulse response
(three precursor taps, cursor, twelve postcursor taps) and append the
least-squares fit-residual RMS. Extract context only from this observation;
do not expose `loss_db`, `skin_fraction`, `noise_sigma`, random seeds, or the
true channel response as ML inputs.

For each candidate, cascade the three sections and extract an unnormalized
symbol-spaced pulse response using a 4-UI precursor and 40-UI postcursor
window. Train the same 3-precursor/12-postcursor floating-point FFE with
NLMS (`mu=0.01`) on 50,000 known PAM4 symbols. Measure minimum-eye SNR on
50,000 new known PAM4 symbols after adaptation. No candidate may use the
reference observation as adaptation or measurement data.

The primary Phase 1A metric is minimum electrical-eye SNR at the ideal
symbol-decision instant after the FFE and before the slicer. For adjacent
PAM4 levels `i` and `i+1`, calculate:

```text
SNR_i = 0.5 * (mu[i+1] - mu[i])**2
        / (std[i+1]**2 + std[i]**2)
SNR   = 10 * log10(min(SNR_i))
```

Use the known transmitted symbols to group measurement samples by level.
Preserve the per-eye values and invalid-measurement status. Do not use
histogram LTP in Phase 1A; Phase 1B must define and add it as a guardrail
before any LTP-based candidate acceptance rule is evaluated. BER is
independent validation, not a Phase 1A candidate-selection signal.

Every method uses the same reference features, candidate catalog, channel
scenarios, adaptation and measurement sequences, FFE configuration, and
selection rule. Do not give the conventional search access to true channel
parameters or the exhaustive oracle scores. Score higher minimum-eye SNR
first; break exact ties by stable candidate ID. Freeze any practical
acceptance threshold or noninferiority margin using training/validation data
before opening the test split.

## Conventional and ML policies

### Coarse-to-fine baseline

Index each stage setting from 0 through 4. Evaluate the 27 coarse tuples
from `{0, 2, 4} x {0, 2, 4} x {0, 2, 4}`. Select the highest measured
minimum-eye SNR, breaking exact ties by candidate ID. Then evaluate every
not-yet-measured catalog tuple whose Chebyshev index distance from the
coarse winner is at most 1:

```text
max(|i-i_best|, |j-j_best|, |k-k_best|) <= 1
```

This is a deterministic joint three-knob coarse-to-fine procedure. It uses
at most 27 additional candidate evaluations and at most 54 total per
scenario. Reuse earlier measurements if the fine neighborhood overlaps the
coarse grid. Do not adapt the grid or add more refinement passes based on
held-out results.

### Exhaustive oracle

Evaluate all 125 candidates with the common evaluator. This establishes the
finite-catalog optimum for offline training labels and post-hoc ranking
metrics. It is not a deployable search baseline. On test scenarios, compute
oracle outcomes only after the model and policy are frozen; do not feed test
oracle outcomes back into training, model selection, confidence criteria,
stopping rules, or recommendations.

### Deterministic ML shortlist

Train linear, tree-based, and small MLP candidate-conditioned scorers to
predict minimum-eye SNR from reference context plus the normalized `(u_L,
u_M, u_H)` descriptor. Begin with deterministic ranking and `K=5`: evaluate
the top five candidates using the common evaluator and select the best
measured result. The scorer may score all 125 catalog entries in software;
count only full candidate evaluations as acquisition measurements, and
report scoring runtime separately.

Set a simple validation-based confidence criterion and fallback rule before
test evaluation. If the criterion fails, use the conventional coarse-to-fine
policy; reuse any already-measured candidate outcomes. Do not implement
probabilistic uncertainty models, Bayesian optimization, or RL in this
benchmark version.

## Partitions, metrics, and measurement budgets

Generate full-catalog labels for training and validation scenarios. Use
validation families for model selection and for freezing the confidence,
acceptance, and noninferiority criteria. Keep test families untouched until
those choices are recorded. After the test run, report ranking quality separately
from acquisition performance:

- **Top-K recall:** for a test scenario with at least one acceptable
  candidate, the fraction of all candidates meeting the predeclared
  minimum-eye-SNR acceptance threshold present in the model's top-K list.
  Report scenarios with no acceptable catalog candidate separately as
  infeasible.
- **Top-K success rate:** among feasible test scenarios, the percentage in
  which at least one acceptable candidate appears in the model's top-K list.
  This is the primary shortlist-quality metric; Top-K recall above is an
  optional candidate-set diagnostic.
- **Top-1 ranking regret:** exhaustive-catalog optimum minimum-eye SNR minus
  the minimum-eye SNR of the model's top-ranked candidate, in dB.
- **Prediction error:** MAE and RMSE of predicted minimum-eye SNR over
  held-out test candidates and channel families.
- **Acquisition:** candidate evaluations, adaptation symbols, measurement
  symbols, reference symbols, inference/scoring runtime, and fallback rate.
- **Link quality:** per-eye/minimum SNR and, after Phase 1B, LTP and
  independent PRBS BER with checked-bit/error counts and repeated-run
  variability.

| Policy | Full candidate evaluations per scenario | Adaptation + tuning symbols per candidate |
|---|---:|---:|
| ML top-5, before fallback | 5 | 100,000 |
| Coarse-to-fine | At most 54 | 100,000 |
| Exhaustive oracle | 125 | 100,000 |

The common 4,096-symbol reference observation is counted once per scenario.
The table excludes final independent verification, which must be reported
separately. At 81 scenarios, exhaustive labels require at most 10,125
candidate evaluations; the 18 held-out scenarios require 2,250 oracle
evaluations for post-hoc ranking metrics. These held-out exhaustive
measurements occur only after the model and policy are frozen, are used only
for final offline ranking/regret/prediction scoring, and are excluded from
acquisition cost. Never feed their outcomes back into training, model
selection, confidence or acceptance criteria, stopping rules, or
recommendations. Report simulation wall-clock separately from modeled link
measurements. Do not claim that simulator runtime equals hardware training
latency.

## Phase 2 dataset artifacts

Generate Phase 2 labels with:

```text
python -m serdes_sim.ctle_dataset --output data/ml_equalizer/phase2-v1
```

For environment setup, platform-specific command variants, and output
behavior, see [`ML_EQUALIZER_COMMANDS.md`](ML_EQUALIZER_COMMANDS.md).

The output directory must not already exist. The generator processes only the
45 training and 18 validation scenarios; it records the held-out test-family
definitions in the manifest but emits no test labels or test feature rows.
For each scenario it runs coarse-to-fine first, then evaluates the remaining
catalog candidates, reusing measurements already made by the conventional
search. This produces 7,875 candidate-label rows and 63 scenario-baseline
rows at the full profile.

`candidate_labels.csv` separates fields by prefix: only the `feature_*`
columns listed in `manifest.json` are model inputs; `meta_*` fields, including
scenario parameters and candidate IDs, are identifiers/metadata; `target_*`
fields are labels; and `diagnostic_*` fields record eye, LTP, validity, and
training outcomes. Do not include metadata or diagnostics in training inputs.
`scenario_baselines.csv` records the exhaustive catalog optimum, the
coarse-to-fine result and optimality gap, valid/invalid candidate counts, and
the corresponding modeled symbol budgets. `manifest.json` records the
benchmark/dataset/catalog versions, split policy, feature and target schema,
evaluator configuration, software versions, scenario parameters, and
reconstructible child-seed metadata. No FFE-tap initialization targets or ML
model artifacts are generated in Phase 2.

## Phase 3 ranker training

The Phase 3 trainer reads only `candidate_labels.csv`,
`scenario_baselines.csv`, and `manifest.json` from the Phase 2 output. It uses
only the manifest's `model_feature_columns` as inputs and rejects any rows
outside the train/validation splits. It compares:

- standardized Ridge regression (`alpha=1`);
- Extra Trees (`100` trees, `min_samples_leaf=2`, `max_leaf_nodes=32`);
- a standardized MLP with hidden layers `(16, 16)`.

All model fitting uses training scenarios only for comparison. Validation
reports candidate-level prediction MAE/RMSE, top-1 regret, top-5 shortlist
regret, fallback-aware policy regret, candidate evaluation and symbol budgets,
and per-family results. Model selection minimizes mean validation top-5 policy
regret, then validation RMSE, then stable model ID. The selected model is
refit on train plus validation only after model selection. The output stores
only the selected artifact; the report records fit/inference time, its model
size, library versions, model settings, source artifact hashes, and the
selection decision. The report lists common reference-symbol counts separately
and uses conservative candidate/adaptation/measurement upper bounds when
fallback follows invalid shortlist measurements.

The deterministic policy ranks predicted scores descending with candidate ID
as the tie-break, measures the top five, and selects the best valid measured
candidate. It falls back to coarse-to-fine when any input is outside the
inclusive training feature min/max envelope, or when all measured shortlist
outcomes are invalid. This support-envelope rule is a simple OOD check, not a
calibrated probability of correctness. No fixed SNR acceptance or LTP
guardrail threshold is specified; therefore, Phase 3 does not report
threshold-dependent Top-K success/recall or claim link acceptance.

The trainer does not load, generate, or score test-family outcomes. After
freezing the produced `model_selection.json` and comparison report, the
separate `serdes_sim.ctle_test_eval` command evaluates the policy on the
held-out families and writes test outcomes separately. Optional selected-
candidate PRBS31 checks are reported independently from acquisition cost.
Test outcomes must not feed training, model selection, fallback criteria, or
policy changes.

## Phase 1B extension profiles

Phase 1B adds secondary measurements and controlled stress models without
changing Phase 1A candidate ranking or its 27-to-54 evaluation budget. Keep
the base, echo-only, and aggressor-only profiles separate; do not train on
combined impairment cases until each individual profile has been validated.
These profiles are simulator experiments, not CMIS compliance tests.

### Histogram LTP

Measure the post-FFE symbol-rate samples from the same 50,000-symbol
measurement stream used for minimum-eye SNR; this adds no samples to the
candidate budget. Use 512 fixed-width bins over `[-32, 32]` PAM4-level units
and a five-bin moving-average histogram only to locate peaks. A peak must
have prominence of at least the larger of 1% of the tallest smoothed bin or
0.5 count; require four distinct peaks separated by at least four bins.
Select the four strongest peaks in voltage order; if another local peak is
at least half the weakest selected peak, mark the peak assignment ambiguous
and the LTP invalid.
Non-finite or out-of-range samples also make LTP invalid; do not clip them.

For each adjacent peak pair, let `P` be the smaller raw count at the two peak
bins and `V` the minimum raw histogram count strictly between those bins:

```text
LTP_eye_dB = 10 * log10(P / V)
```

Cap values at 60 dB. A zero valley is a censored 60 dB result, not an
unbounded reward; also flag any nonzero result that reaches the cap. Report
all four peak counts, all three valley counts, per-eye LTP, minimum-eye LTP,
censor flags, and invalid status/reason. This
is a fixed-procedure simulator-specific peak/valley ratio, not an assertion
that the measurement point or calculation is CMIS-compliant. Phase 1B reports
LTP as a guardrail only; it defines no LTP acceptance threshold and does not
blend LTP into the SNR ranking.

### PRBS BERT-style verification

Use the existing PRBS31 generator, PAM4 Gray mapping (MSB first within each
bit pair), training seed `1`, and independent test seed `2`. Training uses
the configured 50,000 symbols. Verify exactly 1,048,576 checked bits
(524,288 PAM4 symbols) after the equalizer pipeline settling and an additional
128-symbol warm-up. Alignment is known from the simulator; do not search or
resynchronize the checker. Compare pre-FEC decided bits with the known test
pattern and report checked bits, bit errors, BER, the exact 95% binomial
confidence interval, and symbol-error run lengths. This remains a
PRBS BERT-style simulator metric, not CMIS §7.1.5 FEC-corrected BER.

Run PRBS verification only after candidate selection, on the selected
candidate(s); it is not an acquisition measurement and must not feed back
into the CTLE ranking. Keep PRBS order, length, training/test seeds, and
checker alignment the same when comparing candidates. For repeated runs,
change the scenario/noise seed and PRBS test seed; distinct seeds of one
maximal-length polynomial are phase shifts, so report them as repeated
pattern phases rather than statistically independent polynomial sequences.

### Controlled channel impairments

The echo profile modifies the oversampled victim-channel impulse response:

```text
h_echo[n] = h[n] + rho * h[n - delay_ui * samples_per_ui]
```

Use `rho` in `{-0.10, +0.10}` and `delay_ui` in `{2, 5}`. The aggressor
profile uses one independent equiprobable PAM4 symbol stream and the
symbol-rate coupling FIR `[0.08, 0.04]`:

```text
i[n] = 0.08 * a[n] + 0.04 * a[n - 1]
```

The first delayed aggressor symbol is zero. Add this reduced-model
interference to the victim's symbol-rate samples before the FFE; it is not a
multiport or frequency-dependent crosstalk model. Use separate, reproducible
reference, adaptation, measurement, and PRBS-verification aggressor streams.
Within each scenario, reuse each stream across all candidate CTLE settings.

Base, echo-only, and aggressor-only scenarios each retain the Phase 1A
per-candidate budget: 4,096 reference symbols, 50,000 adaptation symbols,
and 50,000 SNR/LTP measurement symbols. LTP reuses the SNR measurement;
PRBS verification adds 50,000 training symbols and 1,048,576 checked test
bits only for a selected candidate. Report PRBS verification separately
from acquisition cost. Do not mix the impairment profiles into the Phase 1A
81-scenario train/validation/test split without defining new family-level
partitions first.

Full multiport crosstalk, timing recovery, jitter, nonlinear transmit/receive
behavior, ADC effects, CMIS FEC telemetry, and hardware claims remain out of
scope.
