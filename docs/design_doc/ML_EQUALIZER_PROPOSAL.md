# Proposal: ML-assisted CTLE selection for a PAM4 SerDes

**Revision 3, 2026-12-31; status 2027-01-01.** V1 is finished. In V2 the
benchmark and the physics selector (Stage 2) are done, and the Stage 2 gate
passed. The Stage 3 gate failed: a fast measurement checks the physics top 5
well enough, but a fast search does not match the long search. The ML gate
(Stage 5, on the existing labels) closed every profile: physics without the
half-UI reference (A/2) chose with a mean regret of 0.028–0.083 dB, so ML
stops. The next steps are the fallback rule and the fresh holdout.
This is a simulator study: no result here is a hardware claim.

| For | Read |
|---|---|
| The V2 plan, its gates and its pass bar | [ML_EQUALIZER_V2_PLAN.md](ML_EQUALIZER_V2_PLAN.md) |
| The exact benchmark models | [V1](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md), [V2](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md) |
| Every run command | [ML_EQUALIZER_COMMANDS.md](ML_EQUALIZER_COMMANDS.md) |
| The V1 code audit | [ML_EQUALIZER_V1_AUDIT.md](ML_EQUALIZER_V1_AUDIT.md) |
| The reference documents in short | [PAM4_SERDES_REFERENCE_NOTES.md](PAM4_SERDES_REFERENCE_NOTES.md) |

## 1. Summary

**Problem.** A PAM4 receiver must pick one CTLE setting from a finite
catalog. The best setting depends on the link. Measuring every candidate
takes too long, and even coarse-to-fine search measures about 34 candidates
(125-candidate catalog) to about 110 (1,715-candidate catalog).

**Idea.** Observe the link briefly, predict the score of every candidate, and
measure only the best few. Conventional FFE and DFE training stays, and
conventional search is the fallback.

```mermaid
flowchart LR
    O["Short reference<br/>observation"] --> P["Predict the score<br/>of every candidate"]
    P --> M["Measure the top few,<br/>with normal FFE/DFE training"]
    M --> C{"Measurement agrees<br/>with the prediction?"}
    C -- yes --> V["Verify on<br/>independent data"]
    C -- no --> F["Fallback:<br/>coarse-to-fine search"]
    F --> V
```

- **V1 result.** An MLP ranked the 125 candidates from one short observation.
  Its regret was tiny, but only because it fell back to coarse-to-fine in 93%
  of the test scenarios. It did not shorten the search.
- **V2 approach.** Physics first: an analytic score like COM (the IEEE 802.3
  Channel Operating Margin), computed from an estimated pulse response. ML is used only where physics is blind, as a small
  correction on top of it.
- **V2 Stage 2 result.** The physics selector picks the CTLE from 17,600
  known symbols. On 80 validation scenarios per profile its mean regret is
  0.024–0.060 dB (gate: 0.1 dB). Details:
  [algorithm note, section 8.4](ML_EQUALIZER_ALGORITHM_AND_MODEL.md#84-stage-2-physics-picks-the-ctle).
- **V2 Stage 3 result.** A fast search (about 114 tries of about 10,000
  symbols: about 1.15 million) failed its gate: it loses 0.06–0.08 dB more
  than the long search. Physics uses about 65× fewer symbols than that fast
  search before the choice (about 41× including one fast check) and loses
  less on every profile (0.024–0.060 against 0.084–0.189 dB). The 600× figure
  of Stage 2 is against the long search (100,000 symbols per try). Fast
  checks of the top 5 do not improve the physics pick; one verifying try
  (K = 1) is recommended. Details:
  [algorithm note, section 8.5](ML_EQUALIZER_ALGORITHM_AND_MODEL.md#85-stage-3-a-fast-search-is-not-a-long-search).
- **V2 Stage 5 result: no ML.** Baud-rate physics (settings A, B and C; no
  A/2) fits A's half-UI samples jointly from B's and C's pulses. Its mean
  regret is 0.028–0.083 dB (gate: ML only at 0.1 dB or more), against
  0.024–0.060 dB with A/2, so no profile has room for ML. Details:
  [algorithm note, section 8.6](ML_EQUALIZER_ALGORITHM_AND_MODEL.md#86-stage-5-no-room-for-ml).
- **Shared pattern.** The loop above is the control pattern of the
  [Radar project](https://github.com/akzare/radar-system-notebooks)
  (`docs/ML_RADAR_DETECTION_PROPOSAL.md`): warm start, metric feedback,
  bounded refinement, independent verification, conventional fallback. Only
  the pattern is shared; actions, objectives and validation stay separate.

## 2. Hypotheses

| | Hypothesis | Test |
|---|---|---|
| V1 (closed) | A model can rank CTLE candidates from a short observation and reach a target with fewer evaluations than conventional search | Not shown: 93% fallback; 32.3 against 34.3 evaluations |
| V2, main | A physics selector, given a short reference acquisition, picks a CTLE that meets the quality bar with at least 5× fewer symbols than fast coarse-to-fine | Pass bar items 1–3 (section 12), on a fresh holdout. On validation (Stages 2 and 3): 0.024–0.060 dB mean regret from 17,600 symbols, about 65× fewer than the measured fast search |
| V2, ML (H_ML) | For a receiver with one sample per symbol, a small learned correction closes at least 80% of the regret gap between baud-rate physics and half-UI physics, on held-out channel families, at the same budget | Pass bar item 4: paired per scenario, p < 0.05. Not tested: the Stage 5 gate found no room (baud-rate physics 0.028–0.083 dB mean regret, against 0.024–0.060 dB with A/2) |

If H_ML fails, the result is "physics with a phase-diverse reference is
enough", and it is published as such. The Stage 5 gate gave a stronger
result: physics is enough even without the phase-diverse reference, so no
correction is trained.

## 3. Scope and limits

- Everything is a declared simulation: the catalog, the noise, the crosstalk,
  the clock rules and the PVT corners. Candidate IDs are simulation labels,
  not register codes.
- No hardware, production, firmware or CMIS-compliance claim. Such a claim
  needs a named platform and measurements on it.
- Not modeled: ADC quantization and clipping, CDR loop dynamics, sinusoidal
  jitter, nonlinear blocks (VGA compression, saturation), multiport
  S-parameter crosstalk.

## 4. Rules for a fair study

| Rule | Why |
|---|---|
| One shared evaluator for labels, baselines and selectors | Methods differ only in which candidates they measure |
| Same scenarios, catalog, reference observation, training budget and verification for every method | A fair comparison |
| Inputs are only what the receiver has before it chooses | Channel truth, seeds and hidden noise values would leak the answer |
| Split by channel family, never by rows | All rows of one scenario share one link |
| Choose models and thresholds on validation; open the fresh holdout once, after freezing | An honest final number |
| Keep conventional FFE/DFE training after every recommendation | The selector is a warm start, not a replacement |
| Charge every symbol: reference, settling, training, measuring, fallback, verification | Acquisition time is the cost that matters |
| Verify the final choice on independent data; never feed it back | A prediction is not a verification |
| Report wins, ties, losses, failures and the fallback rate | No hidden failure cases |

## 5. Receiver model (V2)

```mermaid
flowchart LR
    TX["TX: PAM4,<br/>3-tap FFE, RLM, noise"] --> CH["Channel:<br/>loss, reflections"]
    CH --> X(("+"))
    XT["NEXT, FEXT,<br/>input noise"] --> X
    X --> CTLE["CTLE: high, mid and<br/>low stages, and a shelf"]
    CTLE --> AFE["AFE<br/>low-pass"]
    AFE --> SM["Sampler with<br/>clock recovery"]
    SM --> EQ["FFE,<br/>+ DFE in P4"]
    EQ --> SC["Score"]
```

- **Catalog:** a low-frequency shelf (5 codes) and three peaking stages
  (7 codes each), 1,715 candidates. It contains the 625-candidate Stage 1a
  catalog and the 125-candidate V1 catalog.
- **Profiles:** four receivers (table below); each gets its own results.
- **Why a shelf:** published three-stage CTLEs split the band, and one stage
  removes the long ISI tail (Liu et al.; Aggarwal). The V1 stages all sat
  between 0.07 and 0.42 cycles/UI, so they overlapped.
- **Why crosstalk passes through the CTLE:** more peaking passes more
  crosstalk (Tektronix). V1 added crosstalk after the CTLE, which hid this
  trade-off.

| Profile | FFE taps: pre + main + post | DFE taps | Clock recovery |
|---|---|---|---|
| P1 | 1 + 1 + 4 | 0 | Mueller–Müller |
| P2 | 2 + 1 + 8 | 0 | Mueller–Müller |
| P3 | 3 + 1 + 12 (the V1 equalizer) | 0 | Mueller–Müller |
| P4 | 1 + 1 + 2 | 4 | Bang-bang |

The exact model is in
[ML_EQUALIZER_BENCHMARK_3STAGE_V2.md](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md).

## 6. What is measured

| Metric | Role | Definition |
|---|---|---|
| Minimum eye SNR (dB) | The score; used to choose | Electrical SNR of each PAM4 eye from the level means and standard deviations (CMIS form), at the equalizer output. The smallest of the three |
| LTP | Guardrail only | Histogram rule (CMIS average of the two peaks). An empty valley is a censored value, not a large reward |
| Pre-FEC BER | Final check only; never used to choose | PRBS BERT-style: decided bits against the known PRBS, on independent data, with error counts and an interval |
| Headroom (dB) | How much the choice matters | Oracle score minus the reference CTLE's score |
| Regret (dB) | Quality of a method | Oracle score minus the chosen candidate's score |
| Acquisition cost (symbols) | Cost of a method | Reference acquisition + per measured candidate (settle + train + measure) + fallback + verification |
| Floor | Pass or fail of a link | 11 dB minimum eye SNR, about 1.5e-4 pre-FEC BER |

- **CMIS-style, not CMIS.** The SNR and LTP follow OIF-CMIS 5.3 §7.1.4 in
  form, but they are measured at a simulated equalizer output.
- **PRBS BER is not CMIS FEC BER.** CMIS §7.1.5 counts the bits that the FEC
  decoder corrects per interval, and adds FERC and SEWmax. The simulator has
  RS codec tools, but no interval counters.
- **Errors can come in bursts.** The BER interval assumes independent errors,
  so compare repeated independent runs, not single runs.

## 7. V1: what was built and what it showed

```mermaid
flowchart TD
    R["Reference observation:<br/>16 pulse taps + fit residual"] --> S{"Inside the<br/>training range?"}
    S -- no --> CF["Coarse-to-fine<br/>about 34 measurements"]
    S -- yes --> MLP["MLP 16 × 16 scores<br/>all 125 candidates"]
    MLP --> T5["Measure the top 5"]
    T5 --> OUT["Chosen CTLE"]
    CF --> OUT
```

| Phase | Content |
|---|---|
| 0 | The three-stage benchmark specification ([V1 benchmark](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md)) |
| 1A, 1B | The evaluator; then LTP, the PRBS checker, and echo and aggressor profiles |
| 2 | Labels: all 125 candidates in 45 training and 18 validation scenarios |
| 3 | Rankers (Ridge, Extra Trees, MLP), a top-5 policy with fallback, and a held-out test |
| 4 | Generalization test on 72 new scenarios |
| 5 | More training families (81 training, 54 validation scenarios) and a fresh 72-scenario holdout |

Phase 5 holdout result:

| Measure | Result |
|---|---|
| Mean policy regret | 0.000047 dB |
| Fallback to coarse-to-fine | 67 of 72 scenarios (93.1%) |
| Measurements: policy / coarse-to-fine | 32.32 / 34.33 |
| Same choice as coarse-to-fine | 72 of 72 |
| BER gain | None, because the choices were the same |

What V1 taught, and what V2 changes:

| V1 lesson | V2 change |
|---|---|
| The stages overlapped; one corner won 54 of 72 test scenarios | A shelf stage, and more codes per stage |
| Crosstalk was added after the CTLE, the same for every candidate | NEXT and FEXT pass through the victim's CTLE |
| Each candidate was sampled at its own peak | Mueller–Müller and bang-bang clock recovery |
| No front-end filter: 55–69% of the noise after the CTLE aliased from above Nyquist | An AFE low-pass filter |
| One observation at one sample per UI cannot predict other candidates (aliasing) | A reference setting sampled half a UI later (A/2), and physics. Stage 5: without A/2, settings B and C fitted jointly recover it too |
| The model's inputs were outside the training range most of the time | Physics first; ML only as a correction |

## 8. V2 approach

```mermaid
flowchart TD
    B["Reference acquisition, 17,600 known symbols:<br/>CTLE A, A half a UI later, B and C, interleaved"] --> PH["Physics selector:<br/>pulse, noise split, timing,<br/>Wiener or MMSE-DFE SNR per candidate"]
    PH --> ML["ML correction, optional<br/>(receivers without A/2)"]
    ML --> RK["Rank all candidates"]
    RK --> FE["Fast-measure the top K = 1–3<br/>about 10,000 symbols each"]
    FE --> CK{"Agrees with the<br/>prediction within τ?"}
    CK -- no --> CF["Fast coarse-to-fine"]
    CK -- yes --> CH["Chosen CTLE"]
    CF --> CH
    CH --> VR["Full-evaluator verification<br/>reported, never fed back"]
```

| Part | What it does | Stage |
|---|---|---|
| Reference acquisition | A and A/2 give a pulse sampled every half UI, which removes aliasing (Stage 5: without A/2, a joint fit of B and C recovers it). A, B and C split the noise into five sources (input, crosstalk, HF stage, post-CTLE, TX). The settings are interleaved, so drifting aggressors look the same to all four | 2 (done) |
| Physics selector | Estimates the pulse with its long tail and the level mismatch, moves the pulse to every candidate's CTLE, predicts where each candidate locks, and computes a COM-like SNR. About 540 million multiply-adds for 1,715 candidates | 2 (done) |
| Fast evaluator | About 2,000 training and 8,000 measurement symbols per candidate, with new random streams for every measurement, as in hardware | 3 |
| ML correction | A 2 × 32 MLP that learns the label minus the baud-rate physics score, for receivers without A/2 ("Track B") | 5: not built, the gate closed every profile |
| Fallback | Escalates to fast coarse-to-fine when a measurement and its prediction differ by more than τ (the validation 99th percentile) | 6 |

**Two physics selectors.** *Baud-rate physics* uses settings A, B and C only,
as a receiver with one sample per UI must. *Half-UI physics* also uses A/2;
it is the one built and tested in Stage 2.

**Why physics first.** In a plan prototype, two records half a UI apart gave a
predicted ranking that matched the true one almost exactly: rank correlation
0.999–1.000, and at least 0.97 with the CTLE ±12% off nominal. One record at
one sample per UI gave −0.22 to 0.63. Stage 2 confirmed it against real
labels: rank correlation 0.98–1.00 and mean regret 0.024–0.060 dB.

**Attribution:** which part gives the gain.

| Evaluator | Coarse-to-fine | Physics | Physics + ML |
|---|---|---|---|
| Full | V1 baseline | B-full | C-full |
| Fast | A | B | C |

A minus the V1 baseline is the DSP gain, B − A the physics gain, and C − B
the ML gain.

## 9. Baselines

| Baseline | Measurements | What it shows |
|---|---|---|
| Reference CTLE `ctle-S0-L2-M2-H2` | 1 | How much the choice matters (headroom) |
| One fixed CTLE, chosen on other scenarios | 1 | What one good default gives |
| One CTLE per loss level (the loss treated as known) | 1 | What a lookup table gives |
| Coarse-to-fine, full and fast evaluator | About 110 on 1,715 candidates | The conventional method |
| Baud-rate physics; half-UI physics | Reference acquisition + 1–3 | The physics selectors |
| Exhaustive oracle | All (offline only) | Defines regret |

Mean regret in the `extended` family (the baselines from Stage 1b, the
physics selector from Stage 2, the same 24 scenarios):

| Baseline | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| Reference CTLE | 2.74 | 1.41 | 0.94 | 1.93 |
| One fixed CTLE | 1.16 | 0.68 | 0.47 | 0.63 |
| One CTLE per loss level | 0.14 | 0.07 | 0.08 | 0.41 |
| Coarse-to-fine | 0.04 | 0.02 | 0.00 | 0.13 |
| Half-UI physics (Stage 2) | 0.03 | 0.04 | 0.04 | 0.06 |

## 10. Data

```mermaid
flowchart LR
    F["Training factors,<br/>drawn independently"] --> TR["Train and validation sets<br/>at least 400 + 150 scenarios per profile"]
    TR --> M["Fit and freeze"]
    M --> HO["Fresh holdout:<br/>interpolation, held-out axes,<br/>T1, T2, calibrated stress"]
```

- **Labels:** the full evaluator (50,000 training and 50,000 measurement
  symbols) on every candidate of every scenario, offline. Shared random
  streams are fine here.
- **Training factors** (plan §7.1), drawn by Sobol or Latin hypercube, per
  profile: loss shape, reflections and notches, NEXT and FEXT, TX preset, RLM
  and TX noise, the three receiver noise sources, jitter, PVT corner and AFE
  bandwidth.
- **Test-only families:** T1 (low loss, high crosstalk), T2 (high loss, low
  crosstalk), and calibrated stress, where the reference CTLE just meets a
  target SNR. Report SER there.
- **Held-out axes:** unseen channel shapes, notch frequencies and echo
  delays, the slow PVT corner, an extrapolated loss band and an unseen TX
  preset.
- **Patterns:** PRBS13 for the reference acquisition; long random data or QPRBS31 for
  labels and verification.
- **Lessons from Stage 1b:**
  - Use drifting aggressor clocks in the labels. With a fixed aggressor
    phase, P1–P3 win by locking where the aggressor is quiet, and that choice
    loses 2.4–2.7 dB once the aggressor clock drifts.
  - Validate on continuous channel values, not only on a three-level loss
    grid.
  - Report the loss lookup table as a baseline.

## 11. Roadmap and status

One small PR per stage; each stage has an exit gate.

```mermaid
flowchart LR
    V1["V1 Phases 0–5"] --> S1a["1a Benchmark"]
    S1a --> S1b["1b Benchmark"]
    S1b --> S2["2 Physics selector"]
    S2 --> S3["3 Fast evaluator"]
    S3 --> G5{"5 ML gate:<br/>baud-rate physics<br/>on existing labels"}
    G5 -- "profiles with room" --> S4["4 Dataset v2"]
    S4 --> S5["5 Correction MLP"]
    S5 --> S6["6 Fallback"]
    G5 -- "no room: no ML" --> S6
    S6 --> S7["7 Freeze and holdout"]
    classDef done fill:#d4edda,stroke:#2e7d32
    classDef next fill:#fff3cd,stroke:#b7950b
    classDef skipped fill:#eeeeee,stroke:#9e9e9e,color:#666666
    class V1,S1a,S1b,S2,S3,G5 done
    class S4,S5 skipped
    class S6 next
```

The ML gate runs right after Stage 3, on the labels that already exist, and
before any new dataset is made (plan §9.1, item 6).

| Stage | Content | Exit gate | Status |
|---|---|---|---|
| 0 | Baselines on the saved V1 data | Reproduces the plan's V1 numbers | Not built |
| 1a | Shelf, AFE, P1–P4, crosstalk through the CTLE, clock recovery | Mean headroom ≥ 0.5 dB for one profile, 625 candidates | Passed: 1.08–2.98 dB |
| 1b | Reflections, TX terms, σ_HF, jitter, aggressor clock drift, PVT; 1,715 candidates | The same gate on the `extended` family, 1,715 candidates | Passed: 0.94–2.74 dB |
| 2 | Physics selector | Mean top-1 regret ≤ 0.1 dB on validation | Passed: 0.024–0.060 dB |
| 3 | Fast evaluator (settings fixed in plan §9.1 before any run) | At most 0.05 dB added mean regret, for two tasks: choosing among the physics top 5, and the full coarse-to-fine search | Failed: top 5 passed (0.025–0.029 dB), the fast search did not (0.059–0.081 dB) |
| 5 (gate) | ML headroom gate: baud-rate physics (A, B, C; no A/2) on the existing labels | Mean regret ≥ 0.1 dB for a profile, else no ML for it: go to the fallback and the fresh holdout | Closed for every profile: 0.028–0.083 dB, so no ML |
| 4 | Dataset v2 (section 10), only for the profiles the gate leaves open | Manifest, leakage and factor-correlation checks | Skipped: no profile open |
| 5 | The correction MLP, for those profiles | H_ML on validation | Skipped: no profile open |
| 6 | Fallback rule | Fallback and failure rates on validation | Next |
| 7 | Freeze; holdout and stress tests | The pass bar (section 12) | — |

**How the work is done:**

- Each stage starts on a new branch and ends in one PR.
- Every output records its benchmark ID and versions. A new model term has a
  default that reproduces the old results bit for bit.
- Code is readable line by line: docstrings, and a comment on nearly every
  step.
- Each module has focused unit tests; the full suite runs on Python 3.10 and
  3.12.

## 12. Pass bar

Pre-registered, on a fresh holdout, in priority order (plan §8):

| # | Item | Bar |
|---|---|---|
| 1 | Quality | Mean regret ≤ 0.05 dB and 95th percentile ≤ 0.2 dB, full evaluator |
| 2 | Cost | At least 5× fewer acquisition symbols than fast coarse-to-fine |
| 3 | Failures | At most 2% of scenarios with regret above 0.5 dB or below the target T_link; fallback rate reported |
| 4 | ML | Beats baud-rate physics and meets H_ML (paired, p < 0.05) |
| 5 | Measurement count | Reported, secondary |

- Every item is reported for the interpolation set, each held-out axis, and
  the T1 and T2 families, with SER at calibrated stress.
- Coarse-to-fine itself misses item 1 for P4 in Stage 1b: mean regret
  0.13–0.15 dB, with a third of the scenarios above 0.2 dB.
- Always checked: every action is a catalog candidate; tap and runtime limits
  are enforced outside the model; every input exists before the
  recommendation; every result is labeled simulator-only.

## 13. Firmware fit

- **Inference only.** Weights are trained offline and frozen; nothing trains
  online.
- **Size.** A dense MLP needs `d*H1 + H1*H2 + H2*O` multiply-adds per
  candidate (input width `d`, hidden widths `H1`, `H2`, output width `O`).
  The 2 × 32 correction with one output needs `32*d + 1,056`: with 16 inputs,
  about 1,600 per candidate and 2.7 million for 1,715 candidates. The physics
  selector needs under 5 million for 625 candidates.
- **Embedded checks.** Int8 or fixed-point weights must keep the ranking and
  the fallback decisions. Measure memory and worst-case latency on the named
  core.
- **Why not reinforcement learning.** Each choice has an immediate,
  measurable outcome; there is no long action sequence to learn. A supervised
  score with a bounded rule is easier to train, test and constrain. Reconsider
  only for a truly sequential, time-varying problem.

## 14. Public framing

> An experimental CTLE-selection method for PAM4 SerDes is being evaluated in
> a documented simulator. A physics model ranks simulated CTLE settings
> from a short observation (a learned correction was tested for and not
> needed);
> conventional FFE/DFE training and a conventional fallback are kept. Results
> do not establish hardware performance, production readiness or CMIS
> compliance.

Do not promise higher SNR, lower BER or fewer training symbols in advance.

## Appendix A. Architecture grounding

### A.1 What the references establish

| Reference | What it shows | Limits |
|---|---|---|
| [1] Aggarwal thesis, chapters 1–4 and appendix | A TX/channel/RX/CDR chain; an HF-CTLE, an MF-CTLE and a buffer; coupled trims; noise, pulse, eye and PVT trade-offs | A 16 nm FinFET front end in circuit simulation; ADC/DSP integration and silicon measurements are future work |
| [2] Liu et al., pp. 2, 6–7, 13–14 | A 112 Gb/s design: TX FFE and VGA, three frequency-role CTLEs, VGA and saturating amplifier, samplers, threshold and DFE adaptation, CDR | One MATLAB/Simulink design, not a universal topology |
| [3] Zhou, slides 2–20 | CTLE pole/zero shaping, TX/RX FFE, DFE, analog versus digital receivers | A 2017 tutorial: concepts, not a norm |
| [4] Zhang et al., slides 12–19, 23–28, 33–43, 53–63, 68, 74–81 | PAM4 versus NRZ, impairments, equalization and adaptation, receiver architecture, BER and test patterns | Tutorial examples, not design limits |
| [5] OIF-CMIS-05.3, §§7.1.4–7.1.5 | Histogram electrical PAM4 SNR and LTP; separate FEC interval statistics | Management observables; no receiver architecture |
| [6] Tektronix PAM4 note, §§4.5, 6.1, 6.3–6.4 | Channel ISI, aggressor crosstalk, test-pattern lengths, jitter and noise stress, separate high-loss and high-crosstalk cases | Historical guidance, not a current standard; some limits are marked as estimates |

### A.2 A receiver is a chain

```mermaid
flowchart LR
    B["Bits,<br/>PAM4 mapping"] --> T["TX FFE<br/>and driver"]
    T --> C["Channel"]
    C --> RT["RX<br/>termination"]
    RT --> CT["CTLE"]
    CT --> G["Gain,<br/>buffer"]
    G --> S["Sampler"]
    S --> F["FFE"]
    F --> D["DFE"]
    D --> SL["Thresholds,<br/>decisions"]
    SL -.->|timing information| CDR["CDR"]
    CDR -.->|sampling phase| S
```

- The order, and the split between analog and digital, vary by receiver. An
  ADC receiver gives DSP the sampled data, but adds quantization and
  full-scale limits.
- PAM4 has three eyes, each a third of the NRZ eye height, and the weakest eye
  limits the link. So optimize the whole chain and report every eye.
- FFE and DFE taps, thresholds, gain and sampling phase all adapt in a real
  receiver. These conventional loops stay the inner loop; a selector only
  chooses the starting CTLE.

### A.3 The two multi-stage CTLE examples differ

| | Aggarwal thesis [1] | Liu et al. [2] |
|---|---|---|
| Sections | HF-CTLE (boost near Nyquist), MF-CTLE (removes the long ISI tail), buffer (drives the load; no peaking band) | Three CTLEs (high, middle, low frequency), plus gain and saturation blocks and a 4-tap DFE |
| Example values | HF zero/pole about 3/28 GHz, MF zero/pole about 150/200 MHz, at 56 GBd | Its own gains and a 10 GHz peak |
| Controls | Many coupled trims (transconductance, zero placement, bias, buffer gain), 3–5 bits each | — |

- The values belong to those designs; they are not simulator defaults.
- In V2 the shelf plays the role of the long-tail (MF) section, and the three
  peaking stages follow the three-CTLE layout.
- The simulator's codes are independent abstractions. Real trims interact.

### A.4 Noise inside the chain

Each stage can add noise, and the later stages filter it:

```text
S_out(f) = S_in(f) * |H_HF H_MF H_BUF|^2
         + S_HF(f) * |H_MF H_BUF|^2
         + S_MF(f) * |H_BUF|^2
         + S_BUF(f)
```

| Term | In V2 | Shaped by |
|---|---|---|
| Input noise `S_in` | `sigma_in` (Stage 1a) | Every stage and the AFE |
| HF-stage noise `S_HF` | `sigma_hf` (Stage 1b) | The mid and low stages, the shelf and the AFE |
| MF-stage noise `S_MF` | Not modeled separately | — |
| Buffer, sampler and ADC noise `S_BUF` | `sigma_post` (Stage 1a) | Nothing: white at the sampler |

### A.5 Simulator capabilities and gaps (2026-12-30)

| Area | Present | Gap |
|---|---|---|
| Patterns | Gray-coded PAM4; PRBS source and checker in `simulate_link` | No PRQS or QPRBS; no hardware-style checker resynchronization |
| TX | `three_tap_tx`; V2 adds 3-tap presets, RLM and TX noise | No driver nonlinearity or bandwidth limit |
| Channel | Minimum-phase √f + f loss; integer and fractional echoes; an optional local S-parameter thru file | No multiport S-parameter crosstalk |
| Crosstalk | Link: one symbol-rate aggressor FIR. V2: NEXT and FEXT through the victim's CTLE, at a fixed or drifting phase | No coupling from measured data |
| CTLE | Single-stage grid tuner; V1 three-stage catalog; V2 shelf, three stages and AFE, with PVT corners | No nonlinear front end (VGA, saturation) |
| Timing | V2: Mueller–Müller and bang-bang lock proxies at 1/64 UI; first-order random jitter | No CDR loop dynamics, sinusoidal jitter or duty-cycle distortion |
| Receiver DSP | NLMS and least-squares FFE, DFE, MLSE; tap quantization | The DFE trains on known symbols |
| Metrics | Eye SNR (CMIS electrical form), histogram LTP (CMIS average rule in V2), BER with intervals, RS(544,514) tools | No CMIS FEC interval counters (FERC, SEWmax) |
| ADC | — | No ADC quantization or clipping |

### A.6 Impairments: model and status

| Impairment | V2 model | Status |
|---|---|---|
| Loss and ISI | √f + f loss, 12–28 dB at Nyquist; dataset v2 adds the plan's loss-coefficient family | Grid in Stages 1a and 1b; family in Stage 4 |
| Reflections | Fractional echoes and notches | Stage 1b |
| Crosstalk | NEXT and FEXT through the CTLE; FEXT = 3 × NEXT; aggressor clock drift | Stages 1a and 1b |
| Noise | `sigma_in`, `sigma_hf`, `sigma_post`, TX noise | Stages 1a and 1b |
| Level mismatch | RLM | Stage 1b |
| Timing | Clock-recovery proxies; random jitter | Stages 1a and 1b; SJ and CDR loops deferred |
| PVT | Zero, pole, parasitic-pole and AFE scaling | Stage 1b |
| Nonlinearity | VGA and saturation compression; ADC full scale | Optional, in Stage 7 |

The stress design follows the Tektronix note [6]: separate high-loss,
low-crosstalk and low-loss, high-crosstalk families; unsynchronized
aggressors; calibrate with QPRBS13, test with QPRBS31. Its EH6 and EW6 limits
are BER-contour measurements, not this simulator's eye SNR.

### A.7 References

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

The PDFs are local copies only; they are not committed.
