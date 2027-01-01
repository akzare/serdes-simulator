# ML CTLE selection v2: revised plan

Dec 29, 2026 · revision 3 (after review and reference study) · simulator-only;
no hardware claim. Dec 31, 2026: Stage 3 pre-registration and roadmap change
added (§9, §9.1). Jan 1, 2027: Stage 3 result recorded (§9.1); Stage 5 ML gate
pre-registered (§9.2). Jan 1, 2027: Stage 5 result recorded (§9.2): ML is
closed for every profile, and the aliasing claim of §1, §5.2 and §5.5 is
corrected.

Revision 3 keeps the review response of revision 2 and adds what the reference
documents in this folder change (§3.6–3.7, §5, §7). The code audit is in
[ML_EQUALIZER_V1_AUDIT.md](ML_EQUALIZER_V1_AUDIT.md); the references are listed
in §11.

## 1. Verdict

1. Proceed in the review's order: benchmark, physics-only selector, fast
   evaluator, then ML.
2. **Physics is near-oracle when it sees a phase-diverse reference.** In a
   linear receiver with Gaussian noise, a physics selector that receives a
   half-UI-offset reference observation predicts the candidate ranking almost
   exactly, even with the CTLE ±12% off nominal. A residual MLP on top of it
   would have almost nothing to learn.
3. **ML is re-scoped** to what physics cannot compute from **baud-rate-only**
   observations: aliasing above Nyquist and each candidate's sampling phase.
   That gap is measured (top-1 regret up to 1.3 dB). It matters most for
   ADC-based receivers with a baud-rate CDR, which is the architecture this
   repository simulates. The claim becomes: *a learned correction lets a
   baud-rate receiver match a receiver that takes an extra fractional-phase
   measurement.*

   **Corrected by the Stage 5 gate (Jan 1, 2027; §9.2).** Physics without the half-UI observation can see
   both. B and C, whose responses relative to A are known, carry A's
   half-UI samples, and a joint fit recovers them and the lock offsets.
   On the 80 validation scenarios it chose with a mean regret of
   0.028–0.083 dB (limit 0.1 dB), so ML is closed for every profile. The
   1.3 dB gap above was that of one baud-rate observation (A alone).
4. **The v1 degeneracy is partly a catalog artifact.** The repository's three
   CTLE stages all sit between 0.07 and 0.42 cycles/UI, so they overlap, and
   one corner wins 54 of 72 test scenarios. In the published designs the three
   stages split the band, and one stage removes the low-frequency ISI tail
   (Liu et al.; Aggarwal). Receivers also pair the CTLE with a DFE. A probe
   (§3.7) shows that a true long-tail stage adds 0.3–4.8 dB, and its best
   setting moves with the channel. v2 adds that stage (its code 0 reproduces
   v1) and a DFE profile.
5. Most of the acquisition-time gain will probably come from DSP (fast
   evaluation) and physics, not from ML. Report it that way. The physics
   selector has industrial precedent: COM selects CTLE and TX FFE settings by
   an analytic search on the pulse response. The new part is estimating that
   pulse online within a small symbol budget.

## 2. Response to the review

| # | Review item | Position | Change |
|---|---|---|---|
| 2 | Justify the profile physically; the gate must not select ML-friendly cases | Agree | Profile fixed by physical arguments and the reference designs (§3.6, §5.1) before any ML. The gate becomes a problem-relevance diagnostic computed from conventional search only, reported for every profile, never used to drop scenarios |
| 3 | Physics-only predictor as the primary baseline | Agree | It is V2.0; every ML result is compared with it per scenario |
| 4 | Noise-split identifiability; NNLS; total-noise fallback | Agree on the risk; disagree on the fallback | Measured (§3.4): one reference is ill-conditioned, a second reference CTLE fixes it, and the total-noise fallback costs up to 0.45 dB, more than the noisy split |
| 5 | Stopping rule lacks simultaneous coverage | Agree | Fixed budget K chosen on validation, quality target, measurement-consistency check (§5.6); calibrated racing deferred |
| 6 | Separate DSP and ML contributions | Agree | 2 × 3 attribution grid (§6) |
| 7 | Fast evaluation may change rankings | Agree, and it is worse than stated | The simulator's shared random streams make paired comparisons unrealistically precise; the fast evaluator must draw independent streams (§3.5) |
| 8 | Simplify the ML; staged versions | Agree | V2.0–V2.4 adopted; ensembles and conformal intervals deferred |
| 9 | Factorial coverage; avoid correlated factors | Agree, with two nuances | FFE length is a pre-registered receiver profile, not a factor inside one dataset. Conditions where physics is weak come from physical factors (timing, aliasing, later nonlinearity), never from picking scenarios by observed error |
| 10 | Total acquisition symbols as the primary efficiency metric | Agree | §5.7; candidate count is secondary |
| 11 | PR3 before ML; explain the warm-start failure | Agree; explained | Cause is baud-rate aliasing, not the method; a phase-diverse reference removes it (§3.1) |
| 12 | Staged roadmap | Agree | §9, with one added gate (ML headroom) |

## 3. New evidence

§3.1–3.5 and §3.7 are scratch prototypes built on the repository's channel,
CTLE-cascade, noise-shaping and pulse functions. "Truth" is the analytic
Wiener-MMSE SNR of the true pulse, not the NLMS eye-SNR label. Unless stated
otherwise the receiver is FFE 1+1+4 with σ_in = σ_post = 0.03, loss 8–32 dB,
skin fraction 0.35 or 0.65. Stage 2 repeats these checks against real labels.
§3.6 summarizes the reference documents.

### 3.1 Candidate-pulse reconstruction

| Reference observation | Spearman ρ vs truth | Warm-start loss (median) |
|---|---|---|
| One baud-rate burst, CTLE-ratio transfer (rev 1) | 0.37–0.63 at 8–16 dB; −0.22 to 0.36 at 24 dB | 0.7–4.8 dB |
| Two bursts half a UI apart (T/2), at the reference phase | 0.999–1.000 at 8–32 dB | ≤ 0.17 dB at 8–16 dB |

The transfer code is exact: the identity case reproduces the reference. The
error is aliasing. One baud-rate observation cannot separate the spectral
components that fold onto each frequency, and each candidate CTLE weights
them differently. A second burst at a half-UI sampling offset supplies the
missing information. Whether a receiver can take that burst depends on its
architecture (§5.2). The probes used a noise-free reference pulse; the
estimation noise of 4k-symbol bursts is computed to be 37–47 dB below the pulse
energy.

### 3.2 Timing rule

The evaluator samples every candidate at the peak of its own oversampled
pulse, on a 1/16-UI grid.

- **v1 receiver (FFE 3+1+12):** the rule costs at most 0.06 dB of winner
  regret, so it is negligible.
- **Short FFE (1+1+4) at 24–32 dB:** the rule dominates. The rankings at the
  fixed phase and at each candidate's own phase correlate as low as −0.67, and
  ignoring the phase change costs up to 4.9 dB.
- **Fix:** interpolating the T/2 transfer and applying the same peak rule
  restores ρ = 0.96–1.00 (top-1 regret ≤ 0.22 dB).

Two consequences. The v2 evaluator needs a declared timing model (§5.1), and
predicting each candidate's phase is part of the physics (and ML) problem. The
Zhang tutorial makes the same point for hardware: a baud-rate CDR does not
guarantee sampling near the symbol center.

### 3.3 CTLE process corners

The physics model uses nominal CTLE values. The "silicon" scales zeros and
poles by up to ±12% (five corners). With a T/2 reference and a fixed phase:
ρ ≥ 0.97, mean top-1 regret ≤ 0.023 dB, maximum 0.22 dB. Process variation
of this kind alone does not create headroom for ML. The thesis shows corners
that are not pure scaling (bandwidth loss, extra ringing); v2 models those
too (§7.1).

### 3.4 Noise-split identifiability

- CTLE-shaped input noise differs from white noise mainly by a lag-1
  correlation of −0.15 to −0.18. With one reference, the NNLS problem has
  condition number 11.5 and the σ_in² error is 3–77% (worst when post-CTLE
  noise dominates).
- A second reference at a very different CTLE (`L0-M0-H0` with `L4-M4-H4`)
  gives condition number 3.5 and σ_in² error of 1–9%. The predicted noise at
  the extreme candidates is then within 0.22 dB (p90), against 0.81 dB with
  one reference.
- Ranking impact (20 dB loss, FFE 1+1+4): at most 0.008 dB for any NNLS
  estimate. Assuming all noise is input-referred, or all post-CTLE, costs up
  to 0.45 dB.

So estimate the split with the well-conditioned dual reference and report the
conditioning. Do not fall back to a total-noise assumption.

### 3.5 Label noise and evaluator noise (correction to revision 1)

Revision 1 said label repeatability of ±0.05 dB put a 0.05 dB bar at the noise
floor. That is wrong for regret. Candidates in one scenario share symbol and
noise streams, so a candidate-minus-reference difference varies by only
**0.003 dB** across seeds (the absolute value varies by 0.034 dB). The 0.05 dB
bar is meaningful.

The flip side matters for item 7. Hardware measures candidates one after
another, with independent noise. At 8k measurement symbols the expected noise
per evaluation is about 0.085 dB (scaled from 0.034 dB at 50k), the same size
as the gaps between near-tied candidates. A fast evaluator that keeps shared
streams would look unrealistically consistent.

### 3.6 What the reference documents show

| Finding | Source | Consequence for v2 |
|---|---|---|
| The three CTLE stages split the band. Stage 1 boosts near Nyquist (DC gain −20 dB, peak gain up to 17 dB). Stage 2 removes the long ISI tail (DC −6 dB, peak 0 dB at a constant 10 GHz on 56 GBd). Stage 3 has 0 dB DC gain | Liu et al. §2.3 | The repository's stages overlap (0.07–0.42 cycles/UI). Add a true low-frequency stage (§3.7, §5.1) |
| The mid-band stage is the "long-tail ISI equalizer": zero 150 MHz, pole 200 MHz at 56 GBd (about 0.003 cycles/UI, a time constant near 60 UI). Replacing it would need a DFE or FFE with dozens of taps | Aggarwal §3.3.3.1, Table 3.1 | A short FFE or DFE cannot reach that tail, so the CTLE choice matters physically, not by profile tuning |
| The CTLE is paired with a DFE: a half-rate 4-tap DFE with SS-LMS tap and threshold adaptation. A DFE removes post-cursor ISI without amplifying noise or crosstalk. An FFE cannot recover a resonant channel ("dead zone"); one DFE tap raises the equalized main cursor by about 50% | Liu §2.2–2.3; Zhou pp. 16–18; Zhang | Add DFE profile P4. The repository already has `lms_ffe_dfe` with feedback taps |
| FFE length must match the ISI span: on a 26 dB channel with ISI beyond 20 UI, 1/1, 5/3 and 10/10 pre/post taps give bad, better and best eyes | Zhou p. 15 | Supports pre-registered FFE profiles P1–P3 |
| Equalizer roles: "(FFE XOR CTLE) OR DFE"; little benefit from more than 3 TX FFE taps; CTLE peaking aggravates crosstalk | Tektronix §3 | TX 3-tap presets become a dataset factor; crosstalk must pass through the CTLE (audit A1) |
| Timing: bang-bang CDR with edge samplers at T/2 (2× oversampled), or baud-rate Mueller–Müller (h₋₁ = h₊₁) and sign-sign MMSE. ADC receivers have one sample per symbol ("sampled eye only") | Liu; Zhang | Declared CDR proxies (§5.1). Defines where T/2 information exists (§5.2) |
| COM: an analytic figure of merit for a passive channel, maximized over TX FFE and RX CTLE settings, with a DFE. Its parameters include RLM 0.92, TX SNR 31 dB and a DFE span of 16 or 5 UI | Zhang; Tektronix Table 6 | V2.0 is COM computed online from an estimated pulse. Adopt COM's noise terms (TX SNR, RLM) |
| Stress recipes: IL(f) = a0 + a1√f + a2·f + a3·f² + a4·f³ with coefficient ranges; two calibrated tests, low loss with high crosstalk (10–14.4 dB) and high loss with low crosstalk (20–33 dB); unsynchronized NEXT and FEXT aggressors, FEXT about 3× NEXT (1.3 and 3.5 mV rms, ICN about 3 mV); RJ, SJ, swing reduction until the eye targets are just met; RLM 0.92; calibrate with QPRBS13, test with QPRBS31 | Tektronix §3, §6, Tables 5–6 | Dataset stress matrix (§7) |
| PAM4 sensitivity: eye height is one third of NRZ (9.5 dB, more than 11 dB with nonlinearity); reflections and crosstalk hurt about 3× more than in NRZ; crosstalk peak-to-peak matters (up to 11× rms with more than 3 aggressors) | Zhang | Reflections and crosstalk get wide ranges; report SER at the stress families, not only eye SNR |
| Noise is generated inside the CTLE: integrated input-referred noise 1.4 mV rms (2 mV rms at the output), mostly from the HF-stage transistors and mostly at high frequency | Aggarwal §4.3 | Anchors the noise ranges; adds a stage-internal noise term (§5.1) |
| PVT: default trims are not optimal across corners (TT 0.8 V / 80 °C, FF 0.84 V / 0 °C, SS 0.76 V / 125 °C, SF, FS). The weak corner has more long-tail ISI, the strong corner more ringing, and above 10–15 GHz the process limits bandwidth | Aggarwal §4.6, Table 4.1 | Corner model with bandwidth and ringing changes, not only scaling (§7.1) |
| Trims have 3–5 bits per knob | Aggarwal Table 5.1 | A 5 × 5 × 5 catalog understates the search. Report a larger-catalog sensitivity (§5.7) |
| The AFE includes a VGA and a saturating amplifier; DFE and MMSE assume linearity | Liu; Zhang | Physical source of nonlinear headroom for the optional nonlinear stage (§5.5) |

### 3.7 Probe: a true long-tail CTLE stage

A low-frequency shelf was added in front of every repository candidate: 0 dB
at high frequency, −g dB at DC, zero at f_z = 0.002–0.016 cycles/UI (0.1–0.9
GHz at 56 GBd), g = 1–6 dB, applied to the signal and the input noise. It
gives no free gain against post-CTLE noise. Analytic Wiener SNR, true pulses
over 700 UI, peak-phase timing, ideal-decision DFE, σ_in = σ_post = 0.03,
skin fraction 0.3, 0.65 and 0.9. Best SNR with the shelf minus best SNR over
the 125 repository candidates:

| Loss at Nyquist | P1 FFE 1+1+4 | P3 FFE 3+1+12 | P4 FFE 1+1+2 + DFE 4 | Best shelf depth |
|---|---|---|---|---|
| 16 dB | +1.3 to +4.8 dB | +0.8 to +2.1 dB | +1.4 to +2.0 dB | 1–3 dB |
| 24 dB | +1.4 to +4.0 dB | +0.4 to +1.0 dB | +1.2 to +1.7 dB | 2–4.5 dB |
| 32 dB | +1.6 to +1.8 dB | +0.3 to +0.4 dB | +1.0 to +2.0 dB | 3–6 dB |

- The gain is largest where the equalizer span is short (P1) and the channel
  is skin-dominated. That matches the thesis: the long FFE (P3) gains least.
- The best shelf depth grows with loss, and the best zero moves between 0.004
  and 0.016 cycles/UI. The stage is therefore not degenerate.
- Adding the shelf also changes the best setting of the other stages (for
  example `L0-M0-H2` becomes `L0-M1-H4`), so the controls interact.
- The shelf acts far below Nyquist, so its transfer has no aliasing problem.
  It needs a pulse estimate that covers the tail (§5.3), not ML.

The v2 evaluator must confirm these numbers in Stage 1a, with a converged
(least-squares) equalizer; NLMS is a check for P1–P3 (see
[ML_EQUALIZER_BENCHMARK_3STAGE_V2.md](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md)).

## 4. Implementation audit (summary)

The v1 code computes what its documents say, and no defect changes the v1
conclusion. Two modeling choices must change before v2:

- crosstalk is added after the CTLE, so it is identical for every candidate;
- the per-candidate peak-phase rule (§3.2).

Smaller items: the LTP formula deviates from CMIS; up to 56% of the
reference-residual feature is truncated ISI; and 55–69% of post-CTLE noise
aliases from above Nyquist because the input noise has no front-end bandwidth
limit. Details and line references are in the audit. A modeling gap, not a
defect: the catalog has no long-tail stage (§3.6–3.7).

## 5. Revised design

### 5.1 Benchmark profile `ml-equalizer-3stage-sim-v2`

Fixed by physical arguments before any ML result; every profile is reported.
Numeric ranges marked "planning" are set in Stage 1 and then frozen.

| Element | v1 | v2 | Reason |
|---|---|---|---|
| CTLE catalog | Three overlapping stages at 0.07–0.42 cycles/UI, 125 tuples | The v1 stages plus a low-frequency shelf stage: 5 codes, 0–6 dB, zero near 0.004–0.016 cycles/UI (planning). 625 tuples; shelf code 0 reproduces v1 | Published 3-stage designs dedicate a stage to the long tail (§3.6); +0.3 to +4.8 dB at stake (§3.7) |
| Front-end bandwidth | None; noise white to 8 cycles/UI | Fourth-order Bessel–Thomson low-pass at 0.75 cycles/UI on signal, input noise and crosstalk (the reference-receiver filter of the Tektronix tests; COM uses a fourth-order Butterworth at the same 0.75 f_b) | Removes artificial noise aliasing |
| Noise | Input-referred white noise only | σ_in (input-referred), σ_HF (injected at the HF-stage output, shaped by the later stages), σ_post (buffer, sampler and ADC, white, range includes ≈ 0), TX noise at SNR_TX. Levels anchored to 1.4–5 mV rms input-referred | The S_BUF term of the proposal's noise equation (A.4) was never implemented; the thesis locates most noise in the HF stage; COM uses TX SNR |
| Crosstalk | Added after the CTLE | NEXT and FEXT aggressors with their own patterns and fractional phases, through coupling paths and the victim's CTLE. FEXT/NEXT ≈ 3; total anchored to ICN | Lets peaking trade against crosstalk (Tektronix: peaking aggravates crosstalk) |
| Reflections | One echo at an integer-UI delay | 1–2 echoes at fractional delays, including resonant (notch) channels | Fractional delays create the notches an FFE cannot fix (Zhou) |
| TX | Ideal levels, no TX FFE | 3-tap FFE presets; level mismatch RLM 0.92–1.0 | Liu, Tektronix; the RLM term is also in COM |
| Timing | Own oversampled peak, 1/16 UI | P1–P3: Mueller–Müller proxy (h₋₁ = h₊₁) at ≤ 1/64 UI. P4: bang-bang edge proxy (mean crossing + T/2). Frozen-phase variant as a sensitivity check | The CDR types of baud-rate and 2× receivers (§3.6) |
| Receiver profiles | FFE 3+1+12 | P1 FFE 1+1+4 (primary), P2 2+1+8, P3 3+1+12 (control), P4 FFE 1+1+2 + 4-tap DFE | Each profile has its own dataset and results |
| LTP | Minimum of adjacent peaks | CMIS average | Matches the spec |

**Problem-relevance diagnostic**, per profile and from conventional search
only: oracle headroom over the reference CTLE, best-constant-candidate regret,
and near-tie counts. It is reported, never used to filter scenarios.

### 5.2 Reference observation

Three short known-pattern bursts (about 4k symbols each, taken from a QPRBS13
segment; tune the lengths in Stage 2):

1. Reference CTLE A at phase 0.
2. Reference CTLE A at phase + T/2. Together with burst 1 this gives a
   T/2-spaced pulse for alias-free transfer and the timing model.
3. Reference CTLE B, far from A in noise gain, at phase 0. This gives the
   noise split.

**Where burst 2 is available.** Receivers with a 2× oversampled bang-bang CDR
already sample at T/2, but their edge samplers are 1-bit comparators. A T/2
pulse from them needs threshold sweeps, which cost extra symbols. An ADC
receiver with a baud-rate CDR sees one sample per symbol. It can take burst 2
only if its phase interpolator can be offset by half a UI during acquisition.
Without burst 2, the receiver is in Track B (§5.5). Burst 2 is charged in the
acquisition cost either way.

**Corrected by the Stage 5 gate (Jan 1, 2027; §9.2).** A receiver without burst 2 needs no learned correction:
baud-rate physics (A, B and C, with a joint fit of A's half-UI samples)
chose with a mean regret of 0.028–0.083 dB, against 0.024–0.060 dB with
burst 2.

### 5.3 Physics selector (V2.0)

- LS pulse estimate over −4..+40 UI, plus the tail: either a longer window
  (to about 200 UI) or a one- or two-exponential tail fit. The shelf stage
  acts on ISI tens of UI away.
- Residual autocorrelation lags 0..3 from bursts 1 and 3; NNLS noise split,
  with its condition number reported. Stage 2 tests whether the σ_HF term is
  identifiable as a third shape. If it is not, it stays a documented model
  mismatch.
- T/2 transfer to every candidate, plus the timing model.
- Figure of merit per candidate, as in COM: Wiener SNR and taps for the FFE
  profiles; ideal-feedback MMSE-DFE SNR for P4. Include TX SNR and the RLM
  estimated from the burst's level means. One small solve per candidate, under
  5M MACs for 625 candidates.

### 5.4 Fast evaluator (DSP, not ML)

For each candidate:

1. Wait for the CTLE to settle. The shelf stage settles slowly (time constant
   tens of UI), so the settle time is modeled, not assumed.
2. Train on about 2k symbols: either an LS pulse/FFE fit, or a Wiener warm
   start with a short NLMS polish (for P4, LMS on FFE and DFE taps).
3. Measure on about 8k symbols.
4. Use **independent symbol and noise streams for every evaluation.**

Coarse-to-fine and the model-guided search use the same evaluator. The final
setting is re-measured with the full evaluator; that measurement is reported
and never used for selection.

Stage 3 chose LS on 2,000 symbols; its frozen settings are in §9.1.

### 5.5 ML (V2.1 and later): a residual on baud-rate physics

**Corrected by the Stage 5 gate (Jan 1, 2027; §9.2).** Baud-rate physics has a mean regret below 0.1 dB for
every profile, so Track B is not built, and baud-rate aliasing (item 1 of
the list below) is not a physical weakness of the selector. The text below
is the plan as written before the gate.

- **Track B (baud-rate-only receiver).** SNR̂(c) = SNR_phys,baud(c) + f_θ(x, c).
  - Model: one small MLP (2 × 32).
  - Target: label minus the baud-rate physics prediction.
  - Inputs: baud-rate physics SNR, its gap to the best candidate, predicted
    noise gain, the stage controls, and compact context (cursor-to-ISI ratio,
    tail estimate, residual lags, noise-split estimates).
  - Competitors: baud-rate physics (lower bound) and T/2 physics (needs
    burst 2).
- **H_ML (pre-registered):** on held-out channel families, including unseen
  channel shapes, Track B closes at least 80% of the regret gap between
  baud-rate physics and T/2 physics, at the same evaluation budget.
- **Track A (phase-diverse receiver).** A residual on T/2 physics. Headroom
  is expected to be about zero in linear profiles; run it once as a check and
  stop if the residual RMSE is below label noise.
- **Where physics is weak, for physical reasons only** (from §3.6, none chosen
  by observed error):
  1. baud-rate aliasing and the timing rule (Track B);
  2. noise generated inside the CTLE, if the split cannot identify it;
  3. DFE error propagation, because ideal-feedback MMSE-DFE is optimistic at
     high SER (P4 only);
  4. nonlinearity: VGA and saturating-amplifier compression, ADC full scale.
     This is the optional later stage. Its strong analytic competitor is
     physics plus a Bussgang linearization.

### 5.6 Selection and stopping

1. Rank all candidates by predicted SNR.
2. Fast-evaluate them in that order, within a budget K (1–3) chosen on
   validation.
3. After the first measurement, apply a consistency check: if the measured
   SNR differs from the prediction by more than τ (validation p99), escalate
   to fast coarse-to-fine.
4. Optional absolute target T_link: stop early when it is met. Report
   time-to-target separately from regret.
5. Verify the final choice with the full evaluator; never feed that result
   back.

Calibrated sequential stopping is deferred to V2.4.

### 5.7 Acquisition cost

Cost = N_reference + Σᵢ (N_settle + N_train,i + N_measure,i) + N_fallback + N_verify

All methods are charged the same way; candidate count is secondary. Planning
estimates, to be measured:

| Method | 125 candidates | 625 candidates (with shelf) |
|---|---|---|
| Coarse-to-fine, full evaluator | 34–53 × 100k ≈ 3.4–5.3M | 96–161 × 100k ≈ 9.6–16.1M |
| Coarse-to-fine, fast evaluator | 34–53 × 10k ≈ 340–530k | 96–161 × 10k ≈ 1.0–1.6M |
| Physics with 1–2 fast evaluations | 12k + 10–20k ≈ 22–32k | the same, or about 24k + 10–20k if the tail needs 8k-symbol bursts |

Every method also pays the same 50k-symbol verification. Searching grows with
the catalog, physics hardly does, and real trims are larger still (3–5 bits
per knob). The larger catalog is reported as a sensitivity, next to the
125-candidate result.

## 6. Attribution grid

| | Coarse-to-fine | Physics-guided | Physics + ML |
|---|---|---|---|
| Full evaluator | v1 baseline | B-full | C-full |
| Fast evaluator | A | B | C |

A minus the v1 baseline is the DSP effect, B − A the physics effect, and
C − B the ML effect. Also report the reference CTLE, the best constant
candidate and the exhaustive oracle.

## 7. Dataset design: stress matrix

Adapted from the receiver stress tests in the Tektronix note: channel shapes
from a coefficient family, crosstalk from unsynchronized aggressors, and
calibrated stress. Ranges are planning values, frozen in Stage 1.

### 7.1 Training factors (independent, Sobol or Latin hypercube, per profile)

| Factor | Range | Source |
|---|---|---|
| Insertion loss IL(f) = a0 + a1√f + a2·f + a4·f³ (dB) | Loss at Nyquist 8–33 dB; independent √f, f and f³ shares | Tektronix stress channels |
| Reflections | 1–2 echoes, fractional delay 2–30 UI, \|ρ\| up to 0.15, including resonant notches | Zhang, Zhou |
| Crosstalk | NEXT and FEXT, own patterns and fractional phases, FEXT/NEXT ≈ 3, total ICN 0–4 mV at an 800 mV launch | Tektronix |
| TX | 3-tap FFE preset; RLM 0.92–1.0; SNR_TX 29–33 dB | Liu, Tektronix, COM |
| Noise | σ_in, σ_HF and σ_post drawn independently of loss, anchored to 1.4–5 mV rms input-referred | Aggarwal §4.3, Liu |
| Jitter | RJ 0–0.02 UI rms, as random sampling-time offsets on the oversampled waveform | Tektronix |
| PVT | Zero and pole scaling ±12%, parasitic-pole bandwidth −20% to +10%, peaking-Q change | Aggarwal Table 4.1, Figs. 4.14–4.15 |
| AFE bandwidth | ±10% | — |

TX swing reduction is not a separate factor in the linear stages. With linear
blocks it only rescales the fixed-voltage noise terms. It becomes a factor in
the nonlinear stage, where compression and ADC full scale are fixed in volts.

### 7.2 Test-only stress families (never in training)

- **T1, low loss with high crosstalk:** loss at Nyquist 10–14.4 dB, ICN at the
  top of its range.
- **T2, high loss with low crosstalk:** loss at Nyquist 20–33 dB, low ICN.
- **Calibrated stress:** in both families, RLM is 0.92, and RJ plus noise are
  raised until the reference CTLE just meets a target eye SNR (planning
  target: the SNR for SER 1e-4). This is how the Tektronix tests calibrate a
  stressed receiver. It puts every test scenario at the margin, where the CTLE
  choice decides pass or fail. Report SER there as well as regret.

T1 and T2 couple loss and crosstalk on purpose. That is why they are test
families, kept out of the independent training factors.

### 7.3 Held-out axes

Unseen channel shapes (a3 ≠ 0, or a large f³ share), resonance notches at
unseen frequencies, unseen echo delays, the slow PVT corner, an extrapolated
loss band and an unseen TX preset. Each is reported separately (interpolation
versus extrapolation).

### 7.4 Patterns and size

Reference bursts use a known QPRBS13 segment. Labels and the final
verification use long random data or QPRBS31, which covers longer ISI
combinations (Tektronix: calibrate with QPRBS13, test with QPRBS31). At least
400 train and 150 validation scenarios per profile. Labels come from the full
evaluator, where shared streams are fine. The fresh holdout is never inspected
before the policy is frozen.

## 8. Pass bar (pre-registered, fresh holdout, in priority order)

1. **Quality:** mean regret ≤ 0.05 dB and p95 ≤ 0.2 dB under the full
   evaluator.
2. **Cost:** total acquisition symbols at least 5× below fast coarse-to-fine.
3. **Failures:** at most 2% of scenarios with regret > 0.5 dB or below
   T_link; fallback rate reported.
4. **ML:** Track B beats baud-rate physics and meets H_ML (paired per
   scenario, p < 0.05).
5. **Evaluation count:** secondary.

Every item is reported for the interpolation set, each held-out axis, and the
T1 and T2 stress families, with SER at the calibrated-stress scenarios. If
item 4 fails, the result is "physics with a phase-diverse reference is
sufficient", and it is published as such.

## 9. Roadmap and gates (one small PR per stage)

| Stage | Content | Exit gate |
|---|---|---|
| 0 | Baseline ladder on the saved v1 data; v1 negative-result note | Reproduces revision-1 numbers |
| 1a | v2 evaluator profile (§5.1), first part: shelf stage, AFE, P1–P4 profiles with the P4 DFE, NEXT/FEXT through the CTLE, σ_post, MM and BB clock proxies, CMIS LTP, audit fixes. Diagnostic for P1–P4 with 125 and 625 candidates ([benchmark V2](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md)) | At least one profile shows CTLE choice matters (oracle headroom over the reference ≥ 0.5 dB mean, 625 candidates); §3.7 predicts P1 and P4 pass. Otherwise stop |
| 1b | Rest of §5.1: fractional reflections and notches, TX presets and RLM, σ_HF, TX noise, aggressor frequency offset, jitter, PVT | Stage 1a diagnostic rerun on the extended profile; the gate still holds |
| 2 | Physics selector V2.0 (§5.2–5.3), including the tail model, against real labels | Mean top-1 regret ≤ 0.1 dB on validation families; split conditioning reported |
| 3 | Fast evaluator with independent streams; fast-versus-full consistency: rank ρ, top-K overlap, full-evaluator regret of the fast choice, flip rate, all compared with full-versus-full repeats. Pre-registration: §9.1 | Fast evaluation adds ≤ 0.05 dB mean regret, for both tasks of §9.1. **Failed (2027-01-01):** top 5 passed, the fast search did not |
| 5 (gate only) | **ML headroom gate, run right after Stage 3** (§9.1, item 6): baud-rate physics (A, B, C, no A/2) on the existing labels. Pre-registration: §9.2 | Baud-rate physics mean regret ≥ 0.1 dB on validation for a profile, otherwise stop ML for it |
| 4 | Dataset v2: stress matrix (§7). Only for the profiles the gate left open | Manifest, leakage checks, factor-correlation report |
| 5 | V2.1: one residual MLP, for those profiles | Exit: H_ML met on validation |
| 6 | V2.2 consistency fallback; V2.3 ensemble only if needed | Fallback and failure rates on validation |
| 7 | Freeze; holdout evaluation including T1, T2 and calibrated stress; optional nonlinear extension | Pass bar §8 |

### 9.1 Stage 3 pre-registration (frozen 2026-12-31, before any Stage 3 run)

Fixed in the first commit of the Stage 3 branch. No Stage 3 data existed then.

**Words used below**

| Word | Meaning |
|---|---|
| Label | The full evaluator's score of a candidate on the label streams (LS trainer, 50,000 training and 50,000 measured symbols): the stored Stage 1b and Stage 2 labels |
| Regret | The scenario's best label minus the label of the chosen candidate, in dB |
| Full repeat | The full evaluator with a new seed: its own independent streams, shared by every candidate it measures (as the labels are) |
| Draw | One independent set of random streams for every measurement of a scenario: new fast streams and one new full repeat |

**1. Gate.**

- **Added regret** = the regret of the fast choice minus the regret of the
  full-repeat choice, on the same task and in the same draw.
- Two tasks, both gated:
  - **(a) top 5:** choose among the physics selector's top 5;
  - **(b) coarse-to-fine:** the complete search, run live with fast
    measurements. It is never replayed on stored labels, because noise changes
    its path. The full-repeat search runs live too.
- **Pass:** for every profile and both tasks, the mean added regret over the
  80 validation scenarios (extended, continuous, stress-drift) is at most
  0.05 dB, and no choice has an invalid label.
- **Draws:** 4 per scenario. Each scenario's added regret is its mean over the
  draws. 95% intervals are over the 80 scenarios (a t-interval of the
  per-scenario means), not over draws.

**2. Does the fast check help?** Reported, not gated.

- For K = 1, 2, 3 and 5: physics top 1 against physics plus K fast checks.
  The checks measure the K best predictions, and the best measurement wins.
  Reported per profile: mean and p95 regret, and total symbols. The p95 is
  over all scenario-draw outcomes (physics top 1: over the 80 scenarios).
- K checks "help" only if the paired reduction in regret against physics top
  1 has a 95% interval above zero. Otherwise the report says that K = 1 (the
  top 1, verified once) is as good.
- **Combined choice**, also reported: among the K candidates, the best of
  w·prediction + (1 − w)·measurement, with w = σ_m² / (σ_p² + σ_m²). σ_p and
  σ_m are the within-scenario error spreads of the prediction and of one fast
  measurement, against the label. They are set per profile on a calibration
  family outside the 80 scenarios: 24 new continuous scenarios (seed 5000),
  labeled on their physics top 5 only.

**3. Trainer.**

- The labels stay as they are: full evaluator, LS.
- The fast evaluator uses LS on 2,000 training symbols for every profile. For
  P4 the FFE and the DFE are solved jointly (ideal feedback on the known
  training symbols).
- NLMS for P4 (μ = 0.01, from a pass-through start, on the same training
  stream) is a sensitivity result on task (a), not gated. This closes the
  open P4 trainer item.

**4. Nothing free.**

- **Charged per fast evaluation**, from the CTLE switch to the end of the
  measurement: a 256-symbol settle, the FFE's delay (5 to 7 symbols), 2,000
  training and 8,000 measured symbols: 10,261 to 10,263 symbols.
- **Settle = 256 symbols**, the evaluator's own warm-up (its 256-tap noise
  filter, longer than the 205-UI pulse window). The slowest CTLE pole, the
  shallowest shelf's (τ ≈ 17 UI), decays by about e⁻¹⁵ in that time.
- The simulation draws the measured symbols as a separate stream with its own
  warm-up. Hardware measures right after training, so that second warm-up is
  not charged.
- **Idealization:** every clock lock uses the candidate's true pulse (as in
  the labels and in the Stage 2 acquisition). There is no lock noise and no
  clock-recovery acquisition time.
- **Achieved SNR = label.** A winner's own fast score is never reported as
  its SNR: picking the maximum makes it too high. That upward bias is
  reported as a diagnostic.
- Other costs, as in Stage 2: physics 17,600 acquisition symbols (settles
  included); a full-evaluator try 100,000 symbols.

**5. README.** The "about 600 times fewer symbols" claim is against the long
search (100,000 symbols per try). After this stage it is replaced by the
comparison against the fast search measured here.

**6. Roadmap change.** Right after Stage 3, run the Stage 5 ML headroom gate,
before Stage 4:

- measure baud-rate physics (settings A, B and C, no A/2) on the existing
  labels;
- keep the limit: 0.1 dB mean regret;
- if it is below 0.1 dB for every profile: stop ML, skip Stage 4's training
  set, and go to the fallback (Stage 6) and the fresh holdout (Stage 7);
- if not: name the profiles with room before generating any data.

**Frozen settings**

| Setting | Value |
|---|---|
| Fast evaluator | `v2-fast-evaluator-v1`: the Stage 1b evaluator (`ml-equalizer-3stage-sim-v2b`) with a training stream of 256 + delay + 2,000 symbols and a measurement stream of 256 + delay + 8,000, LS |
| Independent streams | A new seed for every fast measurement, from the scenario's seed, the scenario ID, the profile, the draw, the task and the candidate |
| Drifting aggressors | A random start phase (one of 64 steps of one UI) for every fast measurement; the full repeat keeps the labels' start phase |
| Physics | The Stage 2 four-setting selector (`v2-physics-selector-v1`), the same acquisition per scenario as the Stage 2 run |
| Coarse-to-fine | The Stage 1b search: 81 coarse points, then every neighbor within one code of the best |
| Consistency (§9, Stage 3 row) | On the 81 coarse points of every search: rank ρ and top-5 overlap against the labels. Flip rate: how often a choice differs from the labels' choice for the same task. Each for fast and for the full repeat |
| Validation | The 80 scenarios of Stage 2 (24 extended, 32 continuous, 24 stress-drift), P1 to P4 |

**Result (2027-01-01), recorded as pre-registered.** The gate failed; the
evaluator is not changed.

| Task | Mean added regret, P1 to P4 (limit 0.05 dB) | Verdict |
|---|---|---|
| (a) top 5 | 0.025–0.029 dB | Pass for every profile |
| (b) coarse-to-fine | 0.059–0.081 dB | Fail for every profile |

- Top 5 passes its limit, but fast checks do not improve the choice. For P1
  to P3 they make it slightly worse. K = 1 is recommended: the physics pick,
  verified by one fast try.
- The fast search (about 1.15 million symbols) is the measured baseline of
  the cost bar (§8, item 2). Physics uses about 65 times fewer symbols before
  the choice, about 41 times fewer including one fast check.
- Details: [benchmark V2, Stage 3 result](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md#result-2027-01-01).

### 9.2 Stage 5 ML gate pre-registration (frozen 2027-01-01, before any Stage 5 run)

Fixed in the first commit of the Stage 5 branch. No Stage 5 data existed
then. A rough probe by the user, on 24 new continuous links outside the 80
validation scenarios, suggested the design.

**Words used below**

| Word | Meaning |
|---|---|
| Baud-rate physics | The physics selector without A/2: it records settings A, B and C only, one sample per UI each |
| T/2 pulse | A's pulse every half UI: its UI samples (the A fit) and the half-UI samples between them, which are unknown |
| Lock offset | The lock instant of B (or C) minus that of A, in half-UI samples |
| Prior links | 64 new continuous links that give every prior; none is one of the 80 |
| Regret | The best stored label minus the label of the chosen candidate, in dB (as in Stage 2) |

**1. Gate opponent: the joint baud-rate fit** (`v2-baud-rate-selector-v1`).

- It records A, B and C. The pulse fits, RLM, noise split, transfer, lock
  and figure of merit are the Stage 2 code. Only the T/2 pulse is new.
- B's and C's fitted pulses are modeled as A's T/2 pulse x, filtered by the
  nominal H_B/H_A (or H_C/H_A) and sampled once per UI at the lock offset
  t_B (or t_C). The half-UI samples o of x are solved by regularized least
  squares, jointly with the two offsets:

  ```
  cost(o, t_B, t_C) = Σ_r Σ_j (b_r[j] − (S_r(t_r) x)[j])² / v_r[j]      data: B and C
                    + λ · (x/s)ᵀ Q (x/s)                                  prior on the pulse
                    + Σ_r ((t_r − μ_r) / σ_r)²                            prior on the offsets
  ```

  - x: the even samples are A's fitted pulse, the odd ones are o; s is A's
    fitted cursor.
  - Data: B's and C's explicit taps only (cursor −4 to +40 UI; the tail is
    a smooth exponential fit that carries no aliasing information).
  - v_r[j], per tap: the fit noise of r, plus A's fit noise carried through
    the transfer, plus the model error of the transfer. The fit noise of a
    setting is its residual variance / (recorded samples × mean level
    power).
  - Q: the precision of a Gaussian with the prior spectrum, restricted to
    the pulse window (the pulse is zero outside it). λ is its scale.
  - μ_r, σ_r: the offset prior of the clock rule.
- For given offsets, o has a closed form. The offsets are searched on the
  1/64-UI grid of the lock: a coarse grid in 1/16-UI steps within 4σ of the
  prior mean, then every 1/64-UI point within 1/16 UI of the best coarse
  pair. The pair with the lowest cost wins.
- **A-only** (a weak baseline that does not decide): the same records, but o
  is the prior's conditional mean given A's fit. B and C then serve only
  the noise split.

**2. Priors come only from links outside the 80.**

- 64 new continuous links (seed 9100, IDs `prior-01` to `prior-64`,
  scenario seeds 9101–9164). The 80 use seeds 2028–2059 and the fixed
  Stage 1b lists; Stage 3's calibration used 5001–5024.
- Per clock rule, from the simulator's noise-free truth of each link:

  | Prior | From the prior links |
  |---|---|
  | Spectrum | Mean of \|FFT₁₀₂₄(x / cursor)\|² of A's true T/2 pulse, floored at 10⁻⁶ of its maximum |
  | Scale λ | Maximum likelihood: 205 / the mean of (o − ô)ᵀ Q_oo (o − ô), where ô is the conditional mean given the UI samples |
  | Offsets μ, σ | Mean and standard deviation of the true lock offsets of B and of C; σ at least one fine step (1/64 UI) |
  | Model error | Mean squared misfit per explicit tap of the true B (or C) pulse against the transferred true T/2 pulse, over A's cursor squared |

- The continuous family has no reflections, TX FFE or PVT corner; the
  stress-drift scenarios that have them see the prior out of family.
- Computed once per run and written to `prior.json`. The validation
  scenarios, their labels and the Stage 2 and 3 outputs are not used.

**3. Symbols.**

| Design | Records | Symbols | Role |
|---|---|---|---|
| `baud-rate` | A, B, C; 4 rounds × 3 × (100 settle + 1,366) | 17,592 | Decides the gate |
| `baud-rate-13200` | A, B, C; 4 × 3 × (100 + 1,000) | 13,200 | Reported |
| `a-only` | The `baud-rate` records | 17,592 | Weak baseline, reported |
| `four-setting` | Stage 2: A, A/2, B, C; 4 × 4 × (100 + 1,000) | 17,600 | Reference; must reproduce the Stage 2 run's choices |

17,600 symbols cannot be split equally over 12 visits. 17,592 is the
nearest equal split that does not exceed them.

**4. Gate.** Per profile, over the 80 validation scenarios (24 extended, 32
continuous, 24 stress-drift) and the stored labels:

- **ML stays open** for a profile if the `baud-rate` mean regret is at least
  0.1 dB, or if one of its choices has an invalid label.
- Otherwise ML is closed for that profile.
- Reported, not deciding: p95 and maximum, scenarios above 0.2 and 0.5 dB,
  each family, 95% t-intervals over scenarios, the paired gap to
  `four-setting` (what A/2 is worth), top-5 regret, and, from the truth, the
  errors of the fitted offsets and of the half-UI samples.

**5. Decision.**

- **Every profile closed:** stop ML, skip Stage 4's training set, go to the
  fallback (Stage 6) and the fresh holdout (Stage 7), and correct the claim
  that physics cannot see aliasing without A/2 (§1, §5.2, §5.5 and the
  documents that repeat it).
- **A profile open:** name it and the causes (families, offset and
  half-sample errors, the gap to `four-setting`), estimate the Stage 4 label
  time, and stop before generating any data.

**Not part of this gate.** With four settings, P4 misses the §8 quality bar
(mean 0.060 dB, p95 0.276 dB). A longer acquisition (2× and 4×; the cost bar
allows up to about 230,000 symbols) is a separate step. It will be
pre-registered after this gate and developed outside the 80.

**Development outside the 80.** `ctle_v2_baud_rate_probe` runs the same
designs on new continuous links (seed 7300) and scores them against the
oracle figure of merit. It may run before the gate. A change to the frozen
settings after it may use only those links, and is recorded here, dated,
before the gate run.

**Frozen settings**

| Setting | Value |
|---|---|
| Selector | `v2-baud-rate-selector-v1` (module `ctle_physics_baud_v2`); every Stage 2 step unchanged except the T/2 pulse |
| Prior | 64 continuous links, seed 9100; spectrum, λ, offsets and model error per clock rule, as in item 2 |
| Data taps | B and C, cursor −4 to +40 UI |
| Offset search | 1/16-UI steps within 4σ of μ, then 1/64-UI steps within 1/16 UI of the best pair |
| Designs | `baud-rate` (decides), `baud-rate-13200`, `a-only`, `four-setting` (item 3) |
| Gate | ML open for a profile if the `baud-rate` mean regret is ≥ 0.1 dB or a choice is invalid |
| Tool | `ctle_v2_ml_gate` (`v2-stage5-ml-gate-v1`), with checkpoints and `--resume`; `--check-selector` compares `four-setting` with the Stage 2 run |
| Validation | The 80 scenarios of Stages 2 and 3, P1 to P4, stored LS labels |

**Result (Jan 1, 2027): every profile closed; stop ML.**

- **Probe** (24 new continuous links, seed 7300, scored against the oracle,
  21 minutes): `baud-rate` mean regret 0.025 / 0.039 / 0.028 / 0.052 dB
  (P1–P4), 0.002–0.022 dB above `four-setting`, every interval including 0.
  The frozen settings were not changed.
- **Gate** (80 scenarios, 67 minutes with 6 workers):

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| `baud-rate` mean regret (95% interval) | 0.028 (0.018–0.038) | 0.047 (0.033–0.061) | 0.048 (0.033–0.062) | 0.083 (0.059–0.108) |
| p95 | 0.095 | 0.197 | 0.187 | 0.272 |
| Invalid choices | 0 | 0 | 0 | 0 |
| Paired gap to `four-setting` | 0.004 (−0.004–0.012) | 0.010 (−0.004–0.024) | 0.013 (0.000–0.026) | 0.023 (0.001–0.045) |
| `baud-rate-13200` | 0.031 | 0.031 | 0.032 | 0.081 |
| `a-only` | 0.269 | 0.292 | 0.381 | 0.106 |

- Half-UI error (median, over A's cursor squared): joint fit 1.0e-3 (MM)
  and 1.7e-3 (BB); `a-only` 1.7e-2 and 1.1e-2; A/2 fit 7.6e-5. Mean offset
  error, B / C: MM 0.011 / 0.015 UI, BB 0.005 / 0.007 UI.
- `four-setting` matched the Stage 2 run in 320 of 320 choices.
- **Decision (item 5):** stop ML; skip Stage 4's training set; go to the
  fallback (Stage 6) and the fresh holdout (Stage 7). The claim that
  physics cannot see aliasing without A/2 is corrected in §1, §5.2 and
  §5.5 and in the documents that repeat it.
- **Still open:** P4 misses the §8 quality bar with either design (mean
  0.060 and 0.083 dB, p95 0.276 and 0.272 dB). The longer-acquisition step
  named above is still to be pre-registered.

## 10. Deferred

CNNs, reinforcement learning, transformers, large ensembles, conformal
racing, int8/FPGA work, SJ tolerance and CDR loop dynamics, IIR-DFE and DFE
tap unrolling, 1/(1+D) precoding and burst-error statistics, MLSE, FEC-aware
metrics, intra-pair skew and mode conversion, MSB/LSB skew and even-odd
jitter.

## 11. Reference documents (this folder)

The PDFs are third-party documents kept only in local copies of this folder;
they are not committed. A plain-language summary is in
[PAM4_SERDES_REFERENCE_NOTES.md](PAM4_SERDES_REFERENCE_NOTES.md).

- X. Liu et al., "A PAM4 transceiver design scheme with threshold adaptive
  and tap adaptive", EURASIP J. Adv. Signal Process. 2023:70,
  https://doi.org/10.1186/s13634-023-01033-y (a 112 Gb/s receiver with a
  three-stage CTLE and a 4-tap DFE):
  [s13634-023-01033-y.pdf](s13634-023-01033-y.pdf)
- M. Aggarwal, MASc thesis, 2020, three-stage CTLE with a mid-band long-tail
  stage: [Aggarwal_Mayank_202011_MAS_thesis.pdf](Aggarwal_Mayank_202011_MAS_thesis.pdf)
- Tektronix application note 55W-60273-1, PAM4 transmitter and receiver
  stress testing: [55W_60273_1_HR_Letter.pdf](55W_60273_1_HR_Letter.pdf)
- H. Zhang, B. Jiao, Y. Liao, G. Zhang, "PAM4 Signaling for 56G Serial Link
  Applications: A Tutorial", DesignCon:
  [slides-pam4signalingfor56gserial-zhang-designcon.pdf](slides-pam4signalingfor56gserial-zhang-designcon.pdf)
- X. Zhou, "Think PAM4 SerDes", Asian IBIS Summit 2017: [zhou.pdf](zhou.pdf)
- OIF-CMIS 5.3 §7.1.4, SNR and LTP definitions: [OIF-CMIS-05.3.pdf](OIF-CMIS-05.3.pdf)
