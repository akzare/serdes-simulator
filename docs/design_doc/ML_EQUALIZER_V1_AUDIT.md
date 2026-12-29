# ML equalizer v1: implementation audit

Dec 29, 2026 · simulator-only.

**Scope:** the three-stage CTLE benchmark code (`ctle_cascade`,
`ctle_benchmark`, `ctle_dataset`, `ctle_ranker`, `ctle_test_eval`) and the
shared modules it uses (`ctle`, `channel`, `eye`, `adapt`, `equalizers`,
`link`).

**Method:** I read every path from scenario to label to policy, checked the
metrics against OIF-CMIS-05.3 §7.1.4, and ran numeric probes with the
repository's own functions. The probes are scratch scripts and are not
committed.

## Verdict

The implementation computes what the design documents say, and the v1 numbers
are internally consistent. No defect explains the negligible ML gain; that
comes from the receiver profile and the fallback rule. Two modeling choices,
A1 and A2, would bias any v2 CTLE study and must change first.

## Verified correct

| Area | Location | Result |
|---|---|---|
| Eye SNR | [eye.py:52-70](../../src/serdes_sim/eye.py#L52-L70) | Matches the CMIS 5.3 electrical-lane definition: SNRᵢ = ½(μᵢ₊₁−μᵢ)²/(σᵢ₊₁²+σᵢ²), 10·log10 of the minimum eye. It uses known-symbol level statistics, which is right for a simulator label but is not the histogram procedure |
| Alignment | [ctle_benchmark.py:350-371](../../src/serdes_sim/ctle_benchmark.py#L350-L371) | Decision delay, settle window and symbol alignment are correct |
| Noise folding | [ctle_cascade.py:83-122](../../src/serdes_sim/ctle_cascade.py#L83-L122) | Image folding is correct and converged: the same PSD gives identical variance at 16, 32 and 64 samples/UI. The 96-tap FIR reproduces the variance exactly |
| NLMS | [adapt.py](../../src/serdes_sim/adapt.py) | 50k symbols at μ = 0.01 come within about 0.02 dB of the Wiener solution |
| Coarse-to-fine | [ctle_benchmark.py:492-555](../../src/serdes_sim/ctle_benchmark.py#L492-L555) | 27-point grid plus one ±1 refinement, as documented; evaluation counts are correct |
| Leakage controls | dataset, ranker, test evaluator | Splits are by family, test labels are created only after the policy is frozen, and the model hash is checked |
| Test policy | [ctle_test_eval.py:230-310](../../src/serdes_sim/ctle_test_eval.py#L230-L310) | Top-K, fallback and regret accounting are correct |
| Label precision | Phase 5 development labels | Paired candidate differences repeat within 0.003 dB across seeds; absolute values within 0.034 dB |

## Findings

**A1 — Crosstalk is identical for every candidate.** Severity: high for v2.
- Location: [ctle_benchmark.py:206-230](../../src/serdes_sim/ctle_benchmark.py#L206-L230).
- Finding: the aggressor is a symbol-rate coupling FIR added to the sampled
  signal *after* the CTLE. Real crosstalk passes through the victim's CTLE,
  and peaking amplifies it.
- Effect on v1: aggressor families cannot reward or penalize peaking; they
  only lower every candidate by the same amount.
- Fix: inject the aggressor through an oversampled coupling path before the
  CTLE.

**A2 — The sampling phase is a peak heuristic, not a timing model.**
Severity: high for v2.
- Location: [ctle_benchmark.py:467-481](../../src/serdes_sim/ctle_benchmark.py#L467-L481),
  [channel.py:114-137](../../src/serdes_sim/channel.py#L114-L137).
- Finding: each candidate is sampled at the peak of its own oversampled pulse,
  on a 1/16-UI grid. The phase jumps in 1/16-UI steps as the controls change.
- Effect on v1: negligible with the 3+1+12 FFE (at most 0.06 dB winner
  regret). With a 1+1+4 FFE at 24–32 dB it reorders the candidates
  (ρ down to −0.67).
- Fix: a declared timing rule at ≤ 1/64 UI, which the physics model
  reproduces.

**A3 — The noise model makes peaking a pure penalty.** Severity: medium.
- Location: [ctle_benchmark.py:206-220](../../src/serdes_sim/ctle_benchmark.py#L206-L220),
  [ctle_cascade.py:83-109](../../src/serdes_sim/ctle_cascade.py#L83-L109).
- Finding: noise enters only at the receiver input. It is white up to
  8 cycles/UI and band-limited only by the CTLE poles, so 55–69% of the
  post-CTLE noise variance aliases in from above Nyquist. There is no
  post-CTLE (buffer, sampler or ADC) noise.
- Effect on v1: this is the main cause of the degeneracy. Extra peaking only
  adds noise, so the weakest-peaking corner wins.
- Fix: add an AFE/sampler bandwidth on both signal and noise, and add the
  S_BUF noise term from proposal A.4.

**A4 — The "noise" feature is partly truncated ISI.** Severity: medium.
- Location: [ctle_benchmark.py:172-203](../../src/serdes_sim/ctle_benchmark.py#L172-L203)
  and line 319.
- Finding: the reference features use a 3+1+12-tap window, but the pulse
  extends to +40 UI. Truncated ISI is up to 56% of the fit-residual power
  (24 dB, skin 0.65, σ = 0.05).
- Effect on v1: `fit_residual_rms` is not a clean noise feature.
- Fix: use an LS window of −4..+40 UI for features.

**A5 — The fallback box rejects even interpolation families.**
Severity: medium (design).
- Location: [ctle_ranker.py:123-128](../../src/serdes_sim/ctle_ranker.py#L123-L128),
  [ctle_ranker.py:167-173](../../src/serdes_sim/ctle_ranker.py#L167-L173),
  [ctle_test_eval.py:230-233](../../src/serdes_sim/ctle_test_eval.py#L230-L233).
- Finding: the fallback is a per-feature min/max box on raw pulse taps. It is
  computed on train rows only, while the deployed model is refit on train plus
  validation.
- Effect on v1: 67 of 72 Phase 5 test scenarios fall back, including the 11
  and 21 dB interpolation families, because the cursor and early post-cursor
  taps leave the box. A train-plus-validation box also gives 67 of 72.
- Fix: replace it; v2 uses a measurement-consistency check.

**A6 — LTP uses the minimum peak instead of the CMIS average.**
Severity: low.
- Location: [eye.py:191](../../src/serdes_sim/eye.py#L191).
- Finding: the code divides the smaller of the two adjacent peaks by the
  valley. CMIS 5.3 §7.1.4 defines LTPᵢ = (Pᵢ₊₁+Pᵢ)/(2Vᵢ).
- Effect on v1: LTP is diagnostic only; its values are slightly low.
- Fix: use the average and version the metric.

**A7 — Signal and noise see slightly different CTLE responses.**
Severity: low.
- Location: [ctle.py:38-41](../../src/serdes_sim/ctle.py#L38-L41) versus
  [ctle_cascade.py:83-109](../../src/serdes_sim/ctle_cascade.py#L83-L109).
- Finding: the signal path uses the bilinear digital CTLE without prewarping;
  the noise path uses the analog response.
- Effect on v1: noise variance is offset by −0.10 to −0.13 dB, almost equally
  for every candidate, so the ranking is unaffected.
- Fix: use one response in both paths, or document the offset.

**A8 — PRBS runs reuse noise across families.** Severity: low.
- Location: [ctle_benchmark.py:435-440](../../src/serdes_sim/ctle_benchmark.py#L435-L440),
  [link.py:85-87](../../src/serdes_sim/link.py#L85-L87).
- Finding: the PRBS check seeds its noise from `scenario.seed` only, so every
  family with the same seed reuses one noise realization. Separately, the
  95-sample start-up transient of the coloured noise partly overlaps the
  checked span.
- Effect on v1: BER rows across families are correlated. The transient is
  negligible.
- Fix: include the scenario parameters in the seed, and drop the first
  `noise_taps − 1` samples.

**A9 — Shared random streams flatter short measurements.** Informational.
- Location: [ctle_benchmark.py:239-332](../../src/serdes_sim/ctle_benchmark.py#L239-L332).
- Finding: all candidates share the same symbol and noise streams (common
  random numbers).
- Effect on v1: correct for labels (paired noise is 0.003 dB). Hardware
  measures candidates one after another with independent noise, so search
  comparisons under shared streams are optimistic once measurements get short.
- Fix: the fast evaluator must use independent streams.

**A10 — PRBS runs are mostly error-free.** Informational.
- Location: test evaluator, PRBS rows.
- Finding: PRBS31 runs of 1,048,576 bits give zero errors in 102 of 144 rows.
- Effect on v1: BER verification says little in most scenarios.
- Fix: use an SNR-based BER estimate, or longer runs where they are needed.
