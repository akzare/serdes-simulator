# Proposal: closed-loop ML-assisted SerDes equalization

## Executive proposal

Version 1 is an explicitly **simulator-only** study. Use an offline-trained
model to rank entries in a finite simulated CTLE candidate catalog by their
performance through the complete CTLE-to-FFE path, using observations from a
fixed reference configuration. Initially retain conventional FFE adaptation
for each candidate; evaluate learned FFE initialization only after the
ranking experiment is established. Use simulated measurements to guide
bounded, validation-gated refinement.

The model is a warm start for conventional receiver training, not a neural
replacement for the whole SerDes chain. Keep NLMS/least-squares FFE adaptation,
the existing CTLE tuner, and conventional search as baselines and algorithmic
fallbacks. Independent held-out evaluation remains necessary; one model
inference does not prove that a setting is optimal.

**Research hypothesis:** across representative simulated channel and
impairment conditions, a model can use a short training observation to rank
simulated CTLE candidates by the resulting CTLE/FFE quality, then use
feedback to reach a predeclared target with fewer candidate evaluations than
conventional search, without unacceptable BER or simulated resource cost.
This tests algorithm feasibility only; it is not evidence of performance on
any physical receiver.

**Recommendation after review:** this is a worthwhile direction to pursue as
a staged simulator research prototype, but do not begin with a neural
replacement for LMS or a large joint CTLE-plus-tap search. First prove that a
learned ranking of simulated CTLE candidates—scored through the same
conventional FFE adaptation—reduces candidate-evaluation effort. Add
Bayesian refinement and predicted FFE taps only if controlled comparisons
show additional benefit.

For the architecture-oriented comparison, the target catalog is a cascade
of **three tunable CTLE stages: high-, mid-, and low-frequency**. Each
catalog entry is a complete joint setting for all three stages, not one
setting for an isolated stage. Keep the output buffer/gain block separate
from the three CTLEs. The existing single-stage V1 benchmark remains a
legacy control; the three-stage profile is the Phase 0 target and has its
own versioned benchmark specification. Phase 0 defines the cascade and how
the conventional search establishes its best catalog metrics before any ML
training.

This follows the high-level control pattern proposed for the
[Radar project](https://github.com/akzare/radar-system-notebooks): an offline
warm start, metric feedback, bounded refinement, independent verification,
and conventional fallback. The companion Radar proposal is named
`docs/ML_RADAR_DETECTION_PROPOSAL.md`. The two projects must keep their
action spaces, objectives, and domain validation separate.

## What this repository does today

The current simulator models a symbol-spaced PAM4 link:

1. Generate random PAM4 symbols and pass them through a supplied pulse
   response.
2. Add white noise or optionally CTLE-shaped noise.
3. Optionally select idealized CTLE parameters using a deterministic grid
   tuner. The tuner scores predicted FFE MMSE-SNR; it does not represent a
   legal hardware codebook or an end-to-end hardware acquisition procedure.
4. Train floating-point FFE and optional DFE taps using NLMS or block least
   squares.
5. Decide with a slicer/DFE or an MLSE/Viterbi detector.
6. Measure pre-FEC BER by comparing decided bits with known transmitted test
   bits, then report error counts and a confidence interval.

The relevant implementation is in `src/serdes_sim/ctle_tuning.py`,
`src/serdes_sim/adapt.py`, and `src/serdes_sim/link.py`.
[`MODEL_AND_LIMITS.md`](../MODEL_AND_LIMITS.md) documents the assumptions.

**Signal flow:** transmitted PAM4 symbols -> channel pulse response ->
optional CTLE/noise -> symbol-spaced samples -> trained FFE -> slicer/DFE or
MLSE -> held-out BER and confidence interval. The optional deterministic
CTLE grid tuner selects candidates using predicted FFE MMSE-SNR.

### Scope and simulator limitations

The current model is useful for algorithm studies but is not a hardware
training environment. Version 1 has no target transceiver or evaluation
platform. It does not implement a realistic ADC, a device-specific CTLE
codebook, a firmware acquisition flow, CMIS-style histogram SNR/LTP, CMIS
§7.1.5 interval-based FEC telemetry, an integrated PRBS BERT source/checker,
or a changing hardware channel. It also omits sampling jitter, clock
recovery, and crosstalk. The optional IEEE channel is local user-supplied
data, not a validated hardware dataset.

Any finite CTLE catalog, ADC behavior, clipping/headroom limit, settling
cost, or quantization used in Version 1 is a **declared simulation
abstraction**, not a claim about legal or safe device settings. Do not call a
simulated starting point hardware-safe or firmware-accessible.

Therefore:

- Keep all Version 1 conclusions explicitly within the documented simulator.
- Add and validate each impairment and receiver constraint before using it as
  evidence for robustness to that impairment.
- Make no hardware-performance, production-readiness, or CMIS-compliance
  claim. Such claims require a separately defined target platform and
  validation on that platform.

## Shared ML control pattern; SerDes-specific realization

| Shared control stage | SerDes realization |
|---|---|
| Reference observation | Fixed simulated CTLE configuration plus a short known PAM4 training sequence |
| Offline learned warm start | Rank entries in a simulated CTLE catalog by the complete path using a common FFE procedure; evaluate learned FFE initialization later |
| Candidate evaluation | Apply a simulated CTLE response and run bounded conventional FFE training |
| Simulated metric feedback | Minimum-eye SNR, LTP, known-training error evidence, invalid-measurement status, and candidate-evaluation cost |
| Bounded refinement | Version 1 uses deterministic top-K and bounded metric feedback; contextual optimization is deferred |
| Independent verification | Repeat the simulation on separate symbols, seeds, or scenarios |
| Simulated fallback | Restore last-known-good configuration or use conventional search and LMS/NLMS |

This is the same *control architecture* as the Radar proposal, not a common
reward or common model. Radar tunes processing profiles using target-truth
detection quality and false-alarm exposure. This simulator study tunes
simulated SerDes equalization using electrical eye quality and bit errors.
Each domain needs its own simulator, metrics, and verification.

## Receiver architecture

CTLE and FFE choices are coupled. In a physical receiver the CTLE changes
signal shape, noise enhancement, and ADC headroom before the FFE processes
sampled output. V1 models only the signal/noise and equalization path with an
ideal unquantized sampler; ADC behavior is not represented. A CTLE that has
high peaking is not necessarily the best setting for the complete receiver.

The first ML model should rank **entries in a finite simulated CTLE catalog**,
scored by the outcome of the complete CTLE-to-FFE path under a common
conventional FFE adaptation procedure. These candidate IDs are simulation
labels, not hardware codes. Conventional LMS/NLMS remains responsible for
per-tap adaptation. Once this baseline is validated, evaluate a
model-predicted FFE initialization as an additional simulated output. Keep
the outer optimizer's action space bounded; do not search an unrestricted
high-dimensional tap vector.

### Three-stage CTLE catalog for the direct comparison

Define separate finite stage codebooks `C_H`, `C_M`, and `C_L` for the
high-, mid-, and low-frequency CTLEs. One catalog candidate is the complete
tuple `(c_H, c_M, c_L)` and is evaluated as the cascade
`H_H(f; c_H) * H_M(f; c_M) * H_L(f; c_L)`. The buffer and any common gain
setting are held fixed across candidates initially. Candidate values and
constraints are simulator abstractions, not device register codes.

Each stage setting must retain its actual normalized control values and/or
declared response descriptors (for example, gain at selected frequencies in
cycles/UI). The candidate ID is for catalog lookup and logging; do not feed
an integer ID as a continuous feature that implies ordinal distance between
settings. If a model uses candidate identity, encode it as categorical.
Record the unconstrained product `|C_H|*|C_M|*|C_L|`, the valid tuple count
after constraints, and measured evaluation cost before freezing the catalog.
Keep the first codebook deliberately bounded; do not assume large transistor
trim spaces are required for this behavioral study.

The legacy-style baseline must search this **joint** space: evaluate a
coarse set of full tuples, then refine around the best tuple or top few
tuples. Do not independently pick the best setting for each stage using
isolated stage scores; cascade interactions and accumulated noise can change
the best combined setting. The ML policy ranks the same full tuples from the
same pre-search observations, then evaluates its recommendation through the
same CTLE-to-FFE path.

For a fair comparison, both methods use the same profile, catalog,
constraints, reference observation, FFE/DFE adaptation, candidate-evaluation
budget, measurement symbols, and held-out verification. Report actual
full-chain candidate evaluations, not just model inference time. The current
`ctle_tuning.py` implementation is a deterministic single-stage grid tuner;
the three-stage coarse-to-fine search and its ML counterpart are future work,
not existing repository features.

| Step | Version 1 action | Branch |
|---|---|---|
| 1 | Acquire a reference observation through the fixed reference CTLE and ideal sampler; extract pre-candidate features. | Invalid features trigger the conventional fallback. |
| 2 | Rank the finite CTLE catalog with the offline-trained model and select a top-K shortlist. | A validation-defined confidence failure triggers the conventional fallback. |
| 3 | Apply a shortlisted CTLE candidate and run the same bounded LMS/NLMS FFE adaptation used by the baseline. | Reject invalid measurements or candidates that violate simulated constraints. |
| 4 | Measure minimum-eye SNR, LTP when available, training errors, and candidate cost. | If the target is met, perform independent simulator verification. |
| 5 | Continue to the next ranked candidate while the evaluation budget remains. | On verification failure or exhausted budget, restore the last-known-good simulated configuration or use coarse-to-fine search and LMS/NLMS. |

The model must only use information available before its recommendation.
Exact channel impulse responses, simulator seeds, and latent noise parameters
may be used to generate offline targets or evaluate performance, but must
not be inference inputs unless a separate oracle upper-bound experiment is
clearly labeled.

Candidate simulated-observation features include:

- short post-sampling training samples or a compact channel estimate from those
  samples;
- correlations between observed samples and the known training sequence;
- reference receiver profile/configuration and symbol rate;
- normalized per-stage candidate controls or compact response descriptors;
- per-level distributions or histogram summaries, if the measurement
  procedure is defined and enough training samples exist;
- invalid-sample indicators, fit residuals, and estimator confidence.

Any feature that requires evaluating every catalog CTLE first defeats the
warm-start objective. If channel estimates are noisy, expose the estimate
and its uncertainty, and use the same estimation procedure in training and
evaluation. Whether these simulated features can be obtained in real
firmware is unknown until a target platform is selected.

## Receiver-quality objectives

Do not optimize CTLE peaking alone, or hide trade-offs in an arbitrary
weighted sum. For each simulated candidate:

1. Reject candidates not in the versioned simulation catalog, invalid
   measurements, and configurations outside declared simulated tap or
   runtime limits. Use candidate IDs for validation and lookup.
2. Use the **minimum of the three electrical PAM4 eye SNRs** as the primary
   quality objective where the applicable measurement definition is
   implemented.
3. Use minimum-eye LTP as a predeclared guardrail; it may be a tie-breaker
   only if specified in advance. Do not optimize SNR and LTP as an
   unexplained blended reward.
4. Evaluate pre-FEC BER on independent held-out symbols as the link-level
   outcome, with error counts and confidence intervals; do not use final
   held-out BER to choose a candidate.
5. Record simulated acquisition cost: candidate evaluations, training
   symbols, host computation time, and any explicitly modeled settling
   penalty.

OIF-CMIS 5.3 §7.1.4 describes electrical-lane PAM4 SNR and LTP observables.
Its electrical-lane SNR is based on adjacent-level means and variances, and
the minimum of the three eyes determines the aggregate result. Its optical
lane equation is different. LTP uses histogram peak and valley occupancy;
the binning and peak/valley procedure must be specified. A result at an
internal simulated FFE output is **CMIS-style** only unless the measurement
point and procedure match the applicable specification.

SNR and LTP are optimization observables, not guarantees of lower BER. Report
per-eye and minimum values alongside BER; confirm any chosen setting on
independent data. Do not treat a short-window BER estimate as precise when
its error count is small.

LTP also needs a guard against a deceptively empty histogram valley. Finite
measurement exposure and histogram binning can make a valley appear empty by
chance. Fix the acquisition length and histogram procedure, treat zero-valley
values as censored/saturated observations rather than unbounded numeric
rewards, and report the underlying peak/valley counts. Use LTP as a guardrail
or tie-breaker, not as a reward that can be maximized by changing bins or
collecting too few samples.

### Initial BER benchmark: PRBS BERT-style measurement

For the first ML experiment, use a **PRBS BERT-style pre-FEC BER** as the
simple, repeatable bit-error benchmark instead of implementing CMIS FEC
telemetry. Compare the receiver's decided bit stream against the known PRBS
reference before FEC, and report bit errors, checked bits, and the observation
length. Specify the PRBS polynomial/order, seed, bit ordering, PAM4 mapping,
checker alignment/resynchronization, and warm-up exclusion. Use the same
pattern and length when comparing candidate settings, and repeat across
independent noise/channel seeds or patterns to avoid optimizing to one
deterministic sequence.

The simulator already has the core truth-based BER calculation for random
test bits, and a standalone PRBS generator, but its link simulation does not
yet accept a PRBS source or provide a PRBS checker. Integrating those would
make the test pattern reproducible; it is a small, well-scoped extension.
Candidate selection may use known training-pattern errors and the declared
SNR/LTP observables. Final PRBS BERT measurements must use independent
sequences/seeds and must not feed back into candidate or model selection.

PRBS BERT BER is **not the same observable as CMIS §7.1.5 pre-FEC BER**.
CMIS defines that BER from bits corrected by the FEC decoder during a
sampling interval. It also defines FERC as uncorrectable FEC frames per
interval in RS(544,514)-equivalent units, and SEWmax as the largest
correctable FEC-symbol weight observed in any frame in the interval (with
uncorrectable frames represented by \(t+1\)). Its statistics use repeated
sampling intervals and interval summaries such as minimum, maximum, average,
and total. The simulator has RS codec and codeword-error study utilities, but
does not produce these CMIS-style interval counters from the end-to-end link.
Add them only if FEC telemetry or post-FEC behavior becomes a project
requirement.

The existing exact BER confidence interval assumes independent bit errors;
equalizer errors may be correlated or bursty. Keep counts and error-run
statistics, and base comparisons on repeated independent runs or an
appropriate block-level uncertainty method rather than treating every bit
error as independent evidence. PRBS provides a known reference, not
independent error samples by itself.

## Offline recommendation and simulated metric refinement

### Recommended first implementation

Keep the **joint receiver objective**, but stage the action space so the first
experiment can establish whether ML helps:

1. For each candidate in the versioned simulation catalog, use the same
   ideal, unquantized sampling assumption, training sequence, and
   fixed-budget LMS/NLMS FFE adaptation. Calculate minimum-eye SNR as the
   primary metric; record LTP as a guardrail and training error as a
   diagnostic.
2. Train a **candidate-conditioned scorer**: input reference-state features
   and normalized per-stage controls or response descriptors; estimate that
   candidate's result after the same conventional FFE adaptation budget.
   Keep the candidate ID as a catalog key, not an ordinal numeric feature.
   Rank candidates by minimum-eye SNR subject to the LTP guardrail, not by
   CTLE peaking alone.
3. Use deterministic predicted outcomes to select a small top-K shortlist
   for candidate evaluation; retain LMS/NLMS as the per-tap adaptation
   method.
4. Add predicted FFE taps only as a later ablation. Keep that output only if
   it reduces training symbols or simulated acquisition cost versus starting
   LMS from the conventional initialization, without harming held-out link
   quality.

This still optimizes the coupled receiver: the model ranks CTLE choices by
their calculated downstream FFE result, and may later recommend a compatible
FFE warm start. It avoids starting with a difficult regression problem where
different tap vectors can have nearly identical performance or LMS quickly
converges away from the predicted taps.

For Version 1, use deterministic ranking and top-K selection with a
validation-based confidence/fallback criterion. Defer probabilistic
uncertainty modeling and contextual Bayesian optimization until this simpler
baseline has been measured. Only expand the search to a low-dimensional FFE
tap basis or controls after CTLE-only outer selection has been validated.

### Model output

Start with a small candidate-conditioned model that takes reference-state
simulation features and the candidate's **normalized per-stage control or
response descriptors** as input. Keep the candidate ID as the lookup and
logging key, not as a continuous numeric feature. In the first model,
predict minimum-eye SNR only. Measure LTP as a guardrail and training error
and adaptation cost as evaluator diagnostics; add separate prediction heads
only if an ablation shows that they improve candidate selection. Apply the
predeclared selection policy rather than predicting one winner class or
combining unrelated outcomes into an unexplained scalar. Keep conventional
FFE adaptation identical for all candidates.

Compare an MLP against simple linear and tree-based models; the MLP is not
assumed to be necessary. Use a deterministic scorer, evaluate all catalog
entries cheaply, and select a top-K shortlist for full candidate evaluation.
Set a simple validation-based confidence criterion and include an
abstain/fallback path. Defer calibrated prediction intervals, deeper
uncertainty modeling, and constrained contextual Bayesian optimization.

Add a compatible, normalized FFE initialization as an optional later model
output only after an ablation shows measurable benefit. Apply tap limits and
quantization when those are part of the modeled receiver.

Do not initially ask the model to emit arbitrary CTLE parameters, unconstrained
thresholds, or an unrestricted full-rate adaptation policy. The outputs must
be auditable against the versioned simulation catalog.

### Closed-loop refinement in simulation

After the simulated warm start is applied:

1. Run bounded simulated FFE training and calculate the declared quality
   metrics.
2. Pass context, candidate descriptor, quality, constraints, and measurement
   cost to the deterministic finite-candidate selector. Use the same
   validation-based confidence criterion and fallback policy as in the
   offline evaluation.
3. Evaluate only a small shortlist of simulated CTLE candidates. Keep FFE taps
   under conventional LMS/NLMS adaptation in the first experiment; later, if
   justified, let the optimizer adjust a low-dimensional tap basis or
   initialization.
4. Reject candidates that violate declared simulation constraints or quality
   requirements.
5. Stop when the target is met, the fixed candidate-evaluation budget expires,
   or the validation-defined fallback condition is reached. More advanced
   uncertainty-based stopping is deferred.
6. Verify the selected configuration independently in the simulator. On any
   failure, restore the last-known-good simulated setting or use conventional
   search and LMS/NLMS. This fallback is an algorithmic safeguard, not a
   hardware safety guarantee.

The optimizer's context is the reference-state observation and fixed
simulation mode. Its first action space is the finite simulated CTLE catalog;
each candidate is scored after the same LMS/NLMS FFE adaptation budget. Its
observation is calculated receiver quality and simulated cost. Keep LMS/NLMS
as the established inner adaptation loop; expand the outer action space to
FFE controls only if measurements show that CTLE selection plus LMS leaves
useful, repeatable improvement on the table.

Full reinforcement learning is not the first choice: this initial tuning
problem has expensive, mostly immediate measurements and no need to learn a
long sequence of actions. Reconsider RL only if later experiments establish a
genuinely sequential, time-varying adaptation problem.

### Firmware fit: small Xtensa or Arm CPU cores

**Recommendation:** do not assume an MLP is automatically the best model, but
keep a small MLP as the primary neural candidate. Compare it with linear and
small-tree rankers, and select the simplest model that meets the link-quality
and evaluation-cost target. Train offline; deploy frozen inference weights.
Do not train or explore an RL policy online in the receiver firmware.

A compact MLP can be a reasonable fit for firmware because this task needs
inference over a finite candidate catalog, not backpropagation. Its dense
inference cost is approximately
`d*H1 + H1*H2 + H2*O` multiply-accumulates for input width `d`, hidden widths
`H1` and `H2`, and output width `O`. A candidate-conditioned scorer repeats
that work for candidates scored, so its total cost scales with the number of
three-stage tuples `N_H*N_M*N_L`; a direct all-candidates output instead
increases the final layer and model storage with catalog size. Keep the
catalog bounded and measure both designs rather than assuming inference is
free.

For an eventual embedded implementation, evaluate post-training int8 or
fixed-point quantization, saturating arithmetic, normalization cost, model
storage, stack/RAM, worst-case inference latency, and interference with
real-time PHY/firmware tasks. Check that quantization preserves candidate
ranking and the fallback decisions. Inference will likely need only one core
for a small model; multi-core execution is optional and should be justified
by target measurements, since scheduling and data-transfer overhead can
outweigh parallelism. These are sizing considerations, not a claim that the
model fits every Xtensa or Arm core.

RL policy inference itself can also be small; the concern is the learning
problem, not simply network size. The proposed finite-candidate CTLE choice
has mostly immediate, measurable outcomes, so a supervised candidate ranker
plus a bounded deterministic feedback rule is easier to train, test, and
constrain. If repeated feedback is useful, first evaluate a contextual
bandit or bounded Bayesian/finite-set optimizer. Consider RL only if later
work demonstrates meaningful delayed effects or a genuinely sequential,
time-varying control problem, and then train offline and deploy a bounded,
validated policy with conventional fallback.

## Training data and fair baselines

For each simulated channel and impairment scenario:

1. Generate the reference-state observation used by the simulation model.
2. Evaluate each simulated CTLE candidate using the same FFE adaptation method,
   tap-count limits, and training budget under a predeclared quality and
   constraint policy.
3. Record the full per-candidate outcome vector: each eye's and minimum SNR,
   LTP, known-training or PRBS error evidence, adaptation
   work, and measurement cost. Preserve all candidate scores; do not force a
   unique “winner” when alternatives are within measurement uncertainty.
4. Store scenario-family ID, seeds, candidate-catalog and tap constraints,
   feature and metric versions, objective policy, simulator version, and
   train/validation/test assignment.

Generate sequences on demand or store compact scenario descriptions; do not
treat adjacent symbols from one link realization as independent CSV
examples. Split by whole channel families and operating conditions—not by
random rows or adjacent windows. Keep held-out channels, symbol sequences,
and noise realizations out of training and model selection. Use training
observations and training-sequence errors to select candidates; reserve
held-out BER and final channel families for evaluation only. Never feed final
test metrics back into model or optimizer selection.

Report offline and per-simulation costs separately. Offline cost includes
scenario generation, evaluating the full simulated catalog, model fitting,
and calibration; it can be amortized over many simulated links but still
affects the project's total cost. Per-simulation acquisition cost includes
feature extraction, inference, FFE adaptation, candidate evaluations, any
explicitly modeled CTLE settling penalty, and independent verification. Host
runtime is not hardware link-training latency; report those quantities
separately.

Use one shared candidate evaluator for conventional search, training-label
generation, and model-guided selection. It should record tuning-observable
results separately from held-out benchmark results, preventing test data from
becoming a selection signal.

Compare:

1. the conventional validated fixed receiver;
2. conventional coarse-to-fine CTLE search followed by LMS/NLMS;
3. the current deterministic CTLE MMSE tuner followed by FFE training, as an
   idealized simulation reference;
4. a non-ML metric-driven optimizer with the same observations and budget;
5. simple linear/tree candidate-conditioned scorers and the MLP scorer;
6. the top-K ML-ranked shortlist followed by the same LMS/NLMS adaptation;
7. constrained contextual Bayesian refinement as a future experiment, not
   part of Version 1;
8. predicted FFE initialization, as an ablation against identical LMS
   adaptation without predicted taps.

Give each method the same channel scenarios, quality requirements, receiver
constraints, test data, and comparable candidate-evaluation budget. Report
total candidate measurements and end-to-end tuning cost—not just neural
inference time. Include wins, ties, losses, failure cases, and fallback
frequency.

## Implementation roadmap

### Code-generation and PR discipline

- Prefer the simplest readable implementation that satisfies the frozen
  benchmark and interface contracts. Avoid redundant logic, bulky scaffolding,
  and speculative abstractions.
- Keep each pull request small and focused, ideally covering one module or
  behavior at a time. Review generated code for correctness, clarity, scope,
  and consistency with the benchmark before merging.
- Add concise inline comments only where they clarify non-obvious DSP
  assumptions, calculations, or control flow; do not comment obvious actions
  or restate the code.
- Write focused unit tests for each module before integration and run the
  relevant regression tests after every change.

### Phase 0 — Define the three-stage simulator-only baseline

The Phase 0 receiver is a cascade of **three tunable CTLE stages: high,
mid, and low frequency**, followed by a separately modeled, initially fixed
buffer/gain block. It is a behavioral simulator profile, not a particular
chip, hardware codebook, or claim about a universal SerDes topology. No ML is
used to establish this baseline.

Phase 0 must define and version:

- the transfer function and finite setting/codebook for each CTLE stage, the
  allowed joint `(high, mid, low)` tuples, and any whole-chain constraints;
- the fixed buffer/gain, channel scenarios, reference observation,
  adaptation and measurement sequences, and common FFE/DFE budgets;
- a source-informed impairment matrix that separates high-loss/high-ISI
  cases from lower-loss/high-crosstalk cases, varies channel response shape
  and noise, and labels any combined-stress cases separately; specify which
  distortions are in the initial profile and which require later model
  extensions [6, §§4.5.1–4.5.2, 6.3–6.4];
- the primary and guardrail metrics, including per-eye and minimum-eye
  electrical SNR, LTP, training errors, and held-out BER procedure;
- a **legacy-style joint coarse-to-fine sweep** over full three-stage tuples,
  plus an exhaustive full-catalog run on training/validation scenarios to
  establish the best metric attainable within the declared simulator
  catalog; and
- leakage-safe train/validation/test splits and candidate-evaluation cost.

Define “catalog optimum” narrowly: it is the best complete tuple in this
finite simulated catalog under the predeclared metric and constraints.
Exhaustive search establishes that reference on training/validation data;
coarse-to-fine is the lower-cost conventional method to compare against ML.
Neither establishes a physical or globally optimal hardware setting. Freeze
the cost-reduction target and quality-noninferiority margins before opening
held-out test families.

The existing [ML_EQUALIZER_BENCHMARK_V1.md](ML_EQUALIZER_BENCHMARK_V1.md)
specifies an earlier single-stage pilot and is retained only as a legacy
control. It does **not** define this three-stage Phase 0 benchmark. Give the
new profile a distinct benchmark ID, such as
`ml-equalizer-3stage-sim-v1`, and define it in
[`ML_EQUALIZER_BENCHMARK_3STAGE_V1.md`](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md)
before implementation begins. That specification must freeze stage transfer
functions, catalog/codebook sizes and valid tuples, noise propagation, fixed
buffer behavior, conventional coarse-to-fine search, leakage-safe
partitions, and candidate-measurement budgets.

**Deliverable:** the versioned
[`ML_EQUALIZER_BENCHMARK_3STAGE_V1.md`](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md)
specification and a reproducible conventional baseline plan. Phase 0 makes
no hardware claim. Phase 0 is specification work: Phase 1A implements the
profile and minimal evaluator, Phase 1B adds secondary measurements and
stress cases, and Phase 2 produces the numeric coarse-to-fine and
catalog-optimum metrics before any ML model is trained.

### Phase 1A — Build the minimal three-stage evaluator

Implement the Phase 0 high/mid/low CTLE cascade and fixed buffer profile,
known PAM4 training sequence, normalized feature extraction, minimum-eye SNR
measurement, and shared candidate evaluator. Run the conventional joint
coarse-to-fine baseline and a bounded exhaustive reference using identical
FFE adaptation budgets. Keep the first vertical slice on controlled,
frequency-shaped LTI channels and ideal unquantized samples; do not add LTP,
PRBS checking, new reflection/crosstalk models, ADC behavior, or timing
recovery to this milestone. Test feature alignment, estimator bias and noise
sensitivity, normalization, catalog validation, and feature availability
before candidate selection.

**Deliverable:** a working three-stage candidate evaluator and conventional
baseline with reproducible minimum-eye SNR results.

### Phase 1B — Add secondary metrics and impairment coverage

Add the fixed-procedure simulator-specific histogram LTP, known-aligned PRBS
source/checker for independent pre-FEC BER, and separate controlled echo and
symbol-rate aggressor profiles. Fix each procedure and its measurement budget
before generating data, and keep LTP out of the selection score until a
guardrail threshold has been validated. The exact Phase 1B profiles are
specified in
[`ML_EQUALIZER_BENCHMARK_3STAGE_V1.md`](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md).
Keep full multiport S-parameter crosstalk, fractional-UI timing, RLM/driver
nonlinearity, RJ/SJ, CDR, ADC behavior, and CMIS FERC/SEWmax telemetry as
separately validated future extensions; do not represent them as ordinary
AWGN or hardware characterization.

**Deliverable:** an expanded, still simulator-only evaluator with secondary
metrics and controlled impairment families.

### Phase 2 — Measure baselines and create leakage-safe labels

Run the Phase 1A conventional search and exhaustive catalog reference over
the frozen training/validation families. Record the simulator-catalog
optimum and the coarse-to-fine optimality gap. Generate reference-state
features and per-candidate CTLE-plus-FFE outcomes using identical adaptation
budgets. Train the initial ranker on these candidate outcomes rather than a
single arbitrary tap-vector label. Keep latent simulator parameters out of
inference features. Split by channel/impairment family and operating
condition, and save reproducibility metadata. Create FFE-initialization
targets only for the later ablation.

**Deliverable:** versioned training/validation/test scenarios, catalog-optimum
metrics, and fair conventional-search measurements. The Phase 2 generator
writes candidate labels, scenario baselines, and a reproducibility manifest;
the exact command, feature whitelist, and output schema are specified in
[`ML_EQUALIZER_BENCHMARK_3STAGE_V1.md`](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md).

### Phase 3 — Train and evaluate the closed-loop policy

Train candidate-conditioned linear, tree-based, and small MLP scorers to
predict minimum-eye SNR after the common CTLE-plus-FFE procedure, using
identical LMS/NLMS adaptation budgets for all candidate labels. Use LTP as a
guardrail and held-out BER for independent validation. Start with a
deterministic top-K recommendation and conventional fallback; defer Bayesian
refinement and predicted FFE initialization. Evaluate held-out channel
families and repeated measurement noise. Separately report ranking quality
and acquisition performance:

- Top-K success rate: across feasible held-out test scenarios, the
  percentage where at least one acceptable candidate appears in the model's
  top-K list. Define feasibility from the predeclared SNR target and LTP
  guardrail; report scenarios with no acceptable catalog candidate
  separately as infeasible;
- candidate-set recall as an optional diagnostic: for each feasible
  scenario, the fraction of all acceptable catalog candidates present in
  the model's top-K list;
- top-1 ranking regret in dB, defined as exhaustive-catalog optimum
  minimum-eye SNR minus the minimum-eye SNR of the model's top-ranked
  candidate, and MAE/RMSE of predicted minimum-eye SNR on held-out channel
  families;
- candidate evaluations, training symbols, and simulated acquisition cost
  for the complete selection procedure;
- per-eye/minimum electrical SNR and LTP, with measurement procedure;
- held-out PRBS BERT BER, checked-bit and error counts, uncertainty across
  independent runs, and relevant error bursts;
- invalid-measurement handling, out-of-distribution behavior, and fallback
  rate;
- inference latency, model size, and training-data requirements; for a
  selected embedded target, also record quantized model size, MAC count,
  worst-case latency, RAM/stack, and CPU scheduling impact.

**Deliverable:** an experimental result that distinguishes ranking accuracy
from end-to-end acquisition benefit and reports wins, ties, losses, and
fallbacks. The Phase 3 trainer compares Ridge, Extra Trees, and a small MLP
using the Phase 2 feature whitelist, freezes a deterministic top-five policy
and training-support fallback from train/validation results, and writes a
reproducible model-selection report. Test-family outcomes remain unopened at
this stage; the separate held-out evaluation is run only after that policy is
frozen.

For final offline scoring only, exhaustive catalog outcomes may be
calculated on held-out test scenarios after the model and selection policy
are frozen. Use those outcomes to calculate ranking regret, prediction error,
and Top-K metrics; never feed them into training, model selection, confidence
or acceptance criteria, stopping rules, or recommendations. Report these
oracle measurements separately from acquisition cost.

### Future work — Platform-specific validation (not Version 1)

Only if a target transceiver or evaluation platform becomes available should
the project map simulated candidates and features to real CTLE controls,
firmware telemetry, ADC behavior, and measured link procedures. Validate on
that named platform and declared operating envelope before making any
hardware-performance claim. CMIS compliance would require matching the
specified measurement point, definitions, and interval behavior; simulator
metrics alone cannot establish it. A firmware-fit claim additionally needs a
named Xtensa/Arm core, compiler and inference runtime, quantization
validation, and measurements under representative concurrent firmware load.

## Verification gates

An ML result is compelling only if it demonstrates:

1. **Valid simulated actions:** selection is restricted to the versioned
   simulation candidate catalog; simulated FFE tap and runtime limits are
   enforced outside the model. These checks do not imply device
   legality or hardware safety.
2. **Observable inputs:** each feature exists before recommendation;
   simulator truth and held-out test data are not leaked. Final test metrics
   are used only for evaluation, never as candidate-selection feedback.
3. **Defined quality:** per-eye/minimum SNR and LTP follow a reproducible
   procedure; BER has counts and uncertainty.
4. **Fair comparison:** same scenarios, data, constraints, quality targets,
   and stated candidate/compute budgets across methods.
5. **Practical benefit:** fewer total candidate measurements or lower
   end-to-end acquisition cost at acceptable quality—not just faster model
   inference.
6. **Closed-loop integrity:** feedback is calculated after each candidate;
   measurement variability, validation-based confidence/fallback, stopping,
   and trial limits are included. Report per-simulation evaluation cost
   separately from offline data-generation and training cost.
7. **Independent verification:** accepted settings pass on held-out symbols,
   seeds, or captures; inference is not verification.
8. **Algorithmic fallback:** invalid or uncertain results, simulated
   constraint violations, or exhausted budgets restore the last-known-good
   simulated configuration or use conventional training. This is not a
   hardware safety mechanism.
9. **Honest scope:** all Version 1 results are identified as simulator-only.
   No hardware, production, field, or CMIS-compliance claim is made.

After the Phase 2 pilot, predeclare a practical candidate-evaluation/cost
reduction target and a minimum-eye-SNR noninferiority margin based on
measurement variability; do not assume a fixed percentage such as 30% before
measuring the baseline. Require independent held-out BER not to degrade
beyond its predeclared uncertainty margin, zero invalid catalog actions, and
reported out-of-distribution/fallback rates. A learned model is worth
adopting only if paired held-out results show a statistically and practically
meaningful efficiency gain without unacceptable quality loss. Otherwise,
retain it as an educational comparison and keep the conventional receiver as
the preferred method.

## Recommended public framing

Before evaluation:

> An experimental ML-assisted SerDes equalization trainer is being evaluated.
> In a documented simulator, a candidate-conditioned model ranks simulated
> CTLE settings by the resulting CTLE-to-FFE quality; conventional FFE
> adaptation and bounded metric feedback are retained. Results do not
> establish hardware performance, production readiness, or CMIS compliance.

Any future hardware statement requires a named platform and independent
measurements on that platform. Do not promise higher SNR, lower BER, or fewer
training trials in advance.

## Appendix A — SerDes architecture grounding

This appendix records how the supplied architecture references inform the
three-stage Phase 0 simulator profile. The single-stage
`ml-equalizer-sim-v1` definition in
[ML_EQUALIZER_BENCHMARK_V1.md](ML_EQUALIZER_BENCHMARK_V1.md) remains a legacy
control; it is not the Phase 0 target. The high/mid/low cascade requires its
own versioned receiver profile and candidate catalog.

### A.1 What the references establish

| Reference | Relevant evidence | Scope and limitation |
|---|---|---|
| [1] Aggarwal thesis, chapters 1–4 and appendix | A typical TX/channel/RX/CDR chain; an HF-CTLE, an MF-CTLE and a buffer; coupled tunability controls; noise, pulse-response, eye and PVT trade-offs | A 16 nm FinFET analog front-end design with extracted-layout circuit simulations. The thesis says integration with ADC/DSP and fabrication measurements remain future work; it is not an end-to-end validated transceiver model. |
| [2] Liu et al., pp. 2, 6–7, 13–14 | One 112 Gb/s proposal with TX FFE/VGA, three frequency-role CTLEs, VGA/SatAmp, samplers, threshold and DFE adaptation, and CDR | A particular MATLAB/Simulink architecture, not a universal CTLE topology or hardware validation. |
| [3] Zhou, slides 2–20 | CTLE pole/zero shaping, TX/RX FFE, DFE, and the analog-versus-digital receiver trade-off | A 2017 tutorial presentation; useful for concepts, not a normative architecture. |
| [4] Zhang et al., slides 12–19, 23–28, 33–43, 53–63, 68, 74–81 | PAM4/NRZ trade-offs, signal impairments, equalization and adaptation, receiver architecture, BER and test-pattern concepts | A tutorial and example set. Its numerical examples should not be treated as universal design limits. |
| [5] OIF-CMIS-05.3, §§7.1.4–7.1.5 | Histogram-based electrical PAM4 SNR/LTP observables and distinct FEC interval statistics | Defines management observables; it does not prescribe this simulator's internal analog architecture. |
| [6] Tektronix PAM4 application note, §§4.5, 6.1, 6.3–6.4 | Prescribed channel ISI, aggressor crosstalk, complementary test-pattern lengths, jitter/noise stress, and separate high-loss/low-crosstalk versus lower-loss/high-crosstalk cases | Historical application guidance, not a current compliance standard; the note marks some baud-rate criteria as unofficial estimates. |

### A.2 A receiver is a chain, not a CTLE plus an FFE

The useful common model is an end-to-end signal path with observable
intermediate stages [1, ch. 1; 2, pp. 6–7; 3, slides 3–4]:

| Order | Receiver-chain block |
|---:|---|
| 1 | PRBS/PRQS bits and PAM mapping |
| 2 | TX FFE and TX driver/gain |
| 3 | Channel |
| 4 | RX termination |
| 5 | CTLE profile |
| 6 | RX gain/buffer |
| 7 | Sampler and timing |
| 8 | RX FFE |
| 9 | DFE |
| 10 | Thresholds and decisions |
| 11 | BER, SNR, LTP, and convergence metrics |

The CDR observes timing information from decisions and adjusts the sampler
phase; the simulator adds this feedback only as a separately validated
extension.

The block order and implementation vary by receiver. Analog receivers may
perform filtering, gain, sampling and feedback before a digital signal is
available; ADC-based receivers expose sampled data to DSP but add
quantization, full-scale and clock/power considerations. The simulator should
name its receiver profile and measurement point instead of presenting one
chain as universal.

For PAM4, two bits share one symbol, so at the same bit rate the symbol rate
and Nyquist frequency are half those of NRZ. The lower Nyquist frequency can
ease channel bandwidth demands, but PAM4 has three vertical eyes and smaller
adjacent-level spacing; the weakest eye and nonlinear level distortion can
limit the link. Reflections, crosstalk, jitter/skew and transition patterns
also affect the eyes [1, ch. 2; 2, pp. 2–3; 4, slides 12–19]. Therefore,
optimize the complete chain and report each eye as well as the minimum; do not
infer BER from CTLE peaking or a single eye-height number.

The references also motivate retaining conventional adaptation. TX/RX FFE
and DFE coefficients, PAM4 thresholds, gain and sampling phase may all adapt.
An ML outer loop can recommend a bounded starting configuration; established
LMS/NLMS, DFE and timing loops should remain the inner adaptation and fallback
until simulation demonstrates a better alternative [2, pp. 6–7; 3, slides
9–18; 4, slides 53–63].

### A.3 Do not conflate the two multi-stage CTLE examples

The thesis's three functional AFE sections are [1, ch. 3]:

1. **HF-CTLE:** the main high-frequency boost near Nyquist.
2. **MF-CTLE:** low-to-mid-frequency compensation that reduces long-tail
   post-cursor ISI and can reduce the burden on later FFE/DFE taps.
3. **Buffer:** drives the following sampler/load; it is not a third
   independently peaking CTLE band.

The thesis's reduced MATLAB model cascades an HF section, an MF section and
parasitic/buffer poles. It describes an HF zero/pole around 3/28 GHz and an
MF zero/pole around 150/200 MHz in that particular 56-GBd design. Those
absolute values and its 100 fF load are examples for that circuit and rate,
not simulator defaults. The thesis reports a trade-off: sharper high-frequency
boost can improve attenuation compensation but can produce pulse-response
undershoot/ringing and reduce horizontal eye margin; the MF stage reduces
long-tail post-cursors. It also reports material thermal-noise contributions
from the AFE [1, chs. 3–4].

The 112 Gb/s paper instead describes three frequency-role CTLE sections
(high, middle and low), in addition to gain/saturation blocks and a 4-tap
DFE. Its cited high/mid/low gain values and 10 GHz peak belong to that
specific proposed receiver [2, pp. 2, 6–7]. This is a separate profile, not
evidence that the thesis buffer is a low-frequency CTLE.

The thesis also does **not** expose only three independent scalar knobs. Its
appendix lists multiple controls for transconductance, active resistance and
inductance, HF zero placement, MF zero placement, bias and buffer gain.
`trim_hf_filter` controls the HF-CTLE zero; `trim_bias_mf` and `trim_mf_cap`
primarily affect the MF-CTLE zero; other trims change gain, loading or
bandwidth and can interact with those responses. For the simulator, use
high-level HF/MF/buffer controls as interpretable abstractions, but do not
assume that physical controls are independent or map one-to-one to frequency
bands [1, appendix, Table 5.1]. Characterize each knob's response and
cross-coupling.

### A.4 Behavioral model required for a useful CTLE chain

Represent each CTLE section as a named, parameterized transfer function
`H_i(f; theta_i)` and form the profile response by cascading its sections.
Use frequencies normalized to symbol rate (cycles/UI); convert to absolute
frequency only when a profile declares its symbol rate. A single section
remains available as the existing baseline.

Do not model only the signal transfer. Each stage can add noise, and the
downstream stages filter noise generated upstream. A behavioral model should
track at least input noise and per-stage noise contributions, for example:

```text
S_out(f) = S_in(f) * |H_HF H_MF H_BUF|^2
         + S_HF(f) * |H_MF H_BUF|^2
         + S_MF(f) * |H_BUF|^2
         + S_BUF(f)
```

This is a modeling structure, not a claim that the references provide these
spectra for arbitrary receivers. Start with declared synthetic noise
assumptions and test them; preserve the current idealized noise model as a
separate baseline. If adding gain compression, saturation, quantization or
ADC headroom, make each a separately named simulator assumption, not a
hardware characterization.

The CTLE search target should include pulse response and downstream receiver
outcomes: per-eye SNR/LTP [5, §7.1.4], BER on independent test patterns, residual
pre/post-cursor ISI, noise gain and any modeled saturation. A flat frequency
response alone is not sufficient; the references show that phase, group
delay, pulse undershoot, long tails and noise can change the eye and BER.

### A.5 Current simulator capabilities and gaps

| Area | Present building block | Gap for the architecture profiles |
|---|---|---|
| PAM4 and patterns | Gray-coded PAM4 mapping; PRBS source/checker integrated with `simulate_link` for known-alignment BERT | PRQS and hardware-style checker resynchronization are absent |
| TX FFE | `three_tap_tx` helper exists | TX FFE and driver/gain are not explicit tunable stages in the end-to-end link config |
| Channel | Synthetic minimum-phase `sqrt(f) + f` loss; controlled delayed echo and reduced symbol-rate aggressor profile; optional local single-channel S-parameter response | No full multiport S-parameter crosstalk or hardware-calibrated coupling model |
| CTLE | Ideal one-zero/two-pole analog response and single-stage grid tuner | No HF/MF chain, stage-specific knobs, buffer/load response, internal stage noise or nonlinear AFE |
| RX DSP | NLMS/least-squares FFE, optional DFE and MLSE | DFE training uses known symbols; it does not model all decision-directed hardware convergence effects |
| PAM4 thresholds | Adaptive slicer and batch level estimators exist | No auxiliary/edge sampler bank or CDR timing loop |
| Noise/timing/metrics | White AWGN, optional CTLE-shaped noise, symbol-spaced link, eye/SNR/LTP, BER counts/intervals, and PRBS BERT-style validation | No RJ/SJ/DCD or CDR; no ADC model or exact end-to-end CMIS FEC interval telemetry |

These are simulator capabilities, not claims about a commercial receiver.
The thesis is particularly useful as an AFE reference, but it explicitly
leaves the ADC/DSP system integration and fabrication validation to future
work.

### A.6 Recommended architecture and ML sequence

1. **Retain the current single-stage benchmark** as a small, reproducible
   algorithm comparison. Do not describe it as a complete practical SerDes.
2. **Make the three-stage high/mid/low CTLE profile the first architecture
   comparison** for coarse-to-fine versus ML. Model the buffer separately.
   The thesis-like `HF-CTLE + MF-CTLE + buffer` remains a distinct profile
   that can be studied later; it is not the three-CTLE catalog.
3. **Expose stage controls and intermediate waveforms** in simulator results.
   Define finite, versioned parameter ranges for each profile; validate
   stability, gain, noise and pulse response. Do not copy transistor trim
   values into a purported device codebook.
4. **Integrate TX FFE and receiver gain blocks as separate stages**, initially
   fixed during CTLE experiments. Add behavioral driver nonlinearity,
   saturation and loading only as explicit follow-on assumptions.
5. **Add sampler and adaptation realism in steps:** independent PAM4
   thresholds, existing decision-directed slicer behavior, DFE adaptation,
   then sampling phase/jitter and a simple CDR loop. Validate each block
   against controlled cases before enabling it in ML data generation.
6. **Train ML on normalized per-stage configuration descriptors**, not
   arbitrary poles, ordinal configuration IDs, or unconstrained tap vectors.
   Keep IDs only as catalog keys. Use measured reference-observation features
   and candidate-conditioned predictions; let conventional FFE/DFE and
   threshold adaptation run after each recommendation. Feed back minimum-eye
   SNR, LTP, BER/error counts, convergence and candidate cost; retain
   coarse-to-fine search as the fallback.
7. **Version benchmarks by receiver profile.** The legacy single-stage
   V1 catalog and the new three-stage catalog must have separate
   scenario/result IDs and be compared against their own conventional
   baselines. Keep all conclusions simulator-only.

The immediate design recommendation is therefore a general CTLE-chain
abstraction whose first multi-stage catalog contains complete high/mid/low
three-CTLE tuples, with a separate fixed buffer. Use the thesis's HF/MF plus
buffer topology as a distinct follow-on profile. These are source-grounded
simulator profiles, not a claim that every SerDes uses three equal CTLE
stages or has exactly three independent physical knobs.

### A.7 Impairment scenarios for severe-channel evaluation

The Tektronix note recommends evaluating the complete receiver under
channel-induced ISI, then adding independent interference/crosstalk, jitter,
noise and reduced signal swing. It calls for distinct aggressor patterns or
delays to avoid artificially synchronized interference, and it separates
high-loss/low-crosstalk from lower-loss/high-crosstalk tests rather than
combining both maxima as the only stress case [6, §§4.5.1–4.5.3, 6.1,
6.3–6.4]. Its EH6/EW6 values are BER-contour measurements; they are not
equivalent to this simulator's eye-height or SNR estimates.

Use the following staged behavioral models:

| Impairment | Initial simulation model | Follow-on fidelity |
|---|---|---|
| Loss and ISI | Sweep declared insertion-loss shapes and use long symbol sequences. Extend the existing `sqrt(f) + f` loss model with separately named higher-order profiles if needed. | Measured complex S-parameters and standards-specific channels, when supplied. |
| Reflections | Add a controlled delayed echo to the channel response, e.g. `H_total(f) = H_loss(f) * (1 + rho * exp(-j*2*pi*f_ui*tau_ui))`; sweep echo amplitude and delay within a declared range. | Reflection/transmission-line model or measured S-parameters; avoid deep nulls that no candidate can recover unless explicitly testing failure. |
| Crosstalk | Generate independent or integer-UI-delayed PAM4 aggressor streams, filter each through a declared symbol-rate coupling FIR, and add them to the victim before equalization. Keep aggressor patterns/noise identical across candidate CTLE evaluations. This is a reduced model. | Use multiport S-parameters to derive NEXT/FEXT coupling and calculate a defined integrated crosstalk measure; the current link does not yet implement lane mixing. |
| Additive noise | Vary the existing Gaussian noise level independently of channel loss; optionally retain CTLE-shaped noise. | Separate noise sources by injection point and propagate them through later analog stages. |
| Level nonlinearity | In a later version, use a four-level transmitter lookup table or controlled compression and record the resulting RLM/eye asymmetry. | Calibrated transmitter/receiver nonlinear models, if data becomes available. |
| Timing | Defer RJ, sinusoidal jitter, duty-cycle distortion and CDR until the link processes oversampled waveforms and samples at a variable phase. | Model jitter spectra and the CDR transfer/tolerance loop; do not substitute amplitude noise for timing error. |

For the first stress matrix, include at least (1) high-loss/high-ISI with
lower crosstalk, (2) lower-loss with elevated crosstalk, and (3) a separately
identified combined-stress or held-out family. Vary noise in a controlled,
paired way across those cases. The source's example numerical limits are
historical and partly identified as estimates; do not copy them as this
simulator's targets. Define synthetic levels from the declared baud rate and
channel model, and verify that the finite CTLE catalog contains both
recoverable cases and cases with meaningfully different best tuples. If all
settings fail or all settings score nearly the same, the scenario cannot
demonstrate a useful CTLE-ranking advantage.

Keep the first ML-versus-coarse-to-fine comparison fair: hold the TX
configuration, buffer, metric procedure, and adaptation budget constant;
search complete high/mid/low CTLE tuples in both methods; pair victim,
aggressor and noise realizations across candidates; and split test data by
channel/impairment family. Use exhaustive evaluation on training/validation
families as the catalog-optimum reference, not as test feedback. Report
minimum-eye SNR/LTP and held-out BER with counts. Add EH6/EW6 only if the
simulator implements their BER-contour measurement; the existing three-sigma
eye-height estimate is not the same metric.

### A.8 References

[1] M. Aggarwal, *Low power analog front end design for 112 Gbps PAM-4 SERDES
receiver*, M.A.Sc. thesis, Graduate Department of Electrical and Computer
Engineering, University of Toronto, 2020.
[Source PDF](Aggarwal_Mayank_202011_MAS_thesis.pdf).

[2] X. Liu, Z. Li, H. Wen, M. Miao, Y. Wang, and Z. Wang, “A PAM4 transceiver
design scheme with threshold adaptive and tap adaptive,” *EURASIP Journal on
Advances in Signal Processing*, vol. 2023, article 70, 2023.
doi: [10.1186/s13634-023-01033-y](https://doi.org/10.1186/s13634-023-01033-y).
[Source PDF](s13634-023-01033-y.pdf).

[3] X. Zhou, *Think PAM4 Serdes*, presentation at the Asian IBIS Summit,
Shanghai, China, November 13, 2017. [Source PDF](zhou.pdf).

[4] H. Zhang, B. Jiao, Y. Liao, and G. Zhang, *PAM4 Signaling for 56G Serial
Link Applications — A Tutorial*, tutorial slide deck.
[Source PDF](slides-pam4signalingfor56gserial-zhang-designcon.pdf).

[5] Optical Internetworking Forum, *Common Management Interface
Specification (CMIS)*, OIF-CMIS-05.3, revision 5.3, September 4, 2024,
§§7.1.4–7.1.5. [Source PDF](OIF-CMIS-05.3.pdf).

[6] Tektronix, *PAM4 Signaling in High Speed Serial Technology: Test,
Analysis, and Debug*, application note, §§4.5, 6.1, 6.3–6.4.
[Source PDF](55W_60273_1_HR_Letter.pdf).
