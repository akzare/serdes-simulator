# CTLE selection: algorithm and model

**Status, 2026-12-30.** V1 is finished and frozen. In V2, the benchmark
(Stages 1a and 1b) is done, and the physics selector (Stage 2) is next.
Everything here is a software simulation, not measured hardware.

## 1. The problem

A receiver must pick one CTLE setting from a fixed list, the catalog. The
best setting depends on the link. Measuring every setting takes too long, so
the goal is to pick a good one after only a few measurements.

```mermaid
flowchart LR
    TX["Transmitter<br/>PAM4 symbols"] --> CH["Channel<br/>loss, noise, crosstalk"]
    CH --> CTLE["CTLE<br/>one setting from the catalog"]
    CTLE --> EQ["FFE, and a DFE in one profile<br/>trained on known symbols"]
    EQ --> SC["Score<br/>minimum eye SNR in dB"]
    SC -.->|keep the setting with the best score| CTLE
```

There are three ways to pick:

| Method | What it measures | Role |
|---|---|---|
| Exhaustive search (the oracle) | Every candidate | Offline only: it defines "best" and grades the other methods |
| Coarse-to-fine search | A coarse grid, then the neighbors of its winner | The conventional method to beat |
| Predictor (V1: ML; V2: physics, then maybe ML) | A short observation, then a few candidates | What this project builds |

## 2. Words used here

| Word | Meaning |
|---|---|
| Candidate | One complete CTLE setting, for example `ctle-S2-L1-M1-H1` |
| Catalog | All candidates: 125 in V1; 625, then 1,715 in V2 |
| Code | The setting number of one control. A lower peaking-stage code means a lower zero, so more peaking. A higher shelf code means a deeper low-frequency cut |
| Score | The smallest of the three PAM4 eye SNRs (dB), after the equalizer is trained |
| Oracle | The best-scoring candidate in the catalog |
| Reference CTLE | A fixed setting used for comparison: `ctle-L2-M2-H2` in V1, `ctle-S0-L2-M2-H2` in V2 (the same setting, shelf off) |
| Headroom | Oracle score minus reference score: how much the choice matters |
| Regret | Oracle score minus the chosen candidate's score: how much a method loses. 0 is perfect |
| Near tie | A candidate within 0.05 dB of the oracle |
| Scenario | One simulated link: loss, skin-effect share, noise, crosstalk, random seed and impairments |
| Profile | A receiver type in V2: its equalizer and its clock recovery (P1–P4) |
| Floor | 11 dB. Below it a link counts as failing (pre-FEC BER about 1.5e-4) |

Units: frequency in cycles per UI (Nyquist is 0.5), time in UI.

## 3. V1 (finished and frozen)

### 3.1 Receiver and catalog

```mermaid
flowchart LR
    CH["Channel<br/>+ input noise"] --> L["Low stage<br/>5 codes"]
    L --> M["Mid stage<br/>5 codes"]
    M --> H["High stage<br/>5 codes"]
    H --> S["Sampler at each<br/>candidate's own peak"]
    S --> F["FFE 3+1+12<br/>trained by NLMS"]
    F --> SC["Score"]
```

Each stage has one zero and two fixed poles. Only the zero moves with the
code (cycles/UI):

| Stage | Zero, code 0 → code 4 | Poles |
|---|---|---|
| Low | 0.070 → 0.100 | 0.15 and 0.60 |
| Mid | 0.140 → 0.210 | 0.35 and 1.00 |
| High | 0.280 → 0.420 | 0.70 and 1.50 |

That gives 5 × 5 × 5 = 125 candidates. The reference is the middle code of
each stage, `ctle-L2-M2-H2`.

### 3.2 Score of one candidate

1. Pass the channel output through the candidate's three stages.
2. Train an FFE (3 pre-cursor taps, the main tap, 12 post-cursor taps) by
   NLMS (step size 0.01) on 50,000 known symbols.
3. Equalize a separate stream of 50,000 symbols.
4. Compute the SNR of each of the three eyes. The score is the smallest.

All candidates of one scenario use the same random symbols and noise, so
their scores compare fairly. BER is checked only after a choice is made; it
never trains the model or picks the candidate.

### 3.3 Coarse-to-fine search

```mermaid
flowchart TD
    A["Coarse grid: codes 0, 2, 4 in every stage<br/>27 candidates"] --> B["Best coarse candidate"]
    B --> C["Neighbors: every candidate whose codes<br/>are all within 1 of the best"]
    C --> D["Best measured candidate<br/>about 34 measurements in all"]
```

It is a local search: a better candidate far from the coarse winner can be
missed.

### 3.4 The ML model

**Inputs: 20 numbers.** 17 describe the link and are measured once. 3
describe the candidate being scored.

| Inputs | Count | Source |
|---|---|---|
| Pulse taps: 3 pre-cursors, the cursor, 12 post-cursors | 16 | A least-squares fit on 4,096 known symbols sent through the reference CTLE |
| Fit residual (rms) | 1 | The same fit: what the pulse does not explain. Up to 56% of it is ISI outside the 16 fitted taps, not noise (audit) |
| Candidate controls: low, mid, high | 3 | Each stage's zero scaled to 0..1 (0 is code 0, the most peaking) |

Loss, skin share, noise level, seed and candidate ID are **not** inputs.

**Output: one number,** the predicted score (dB) of that candidate. This is
regression, not classification: the model scores a candidate; it does not
name the best one.

```mermaid
flowchart LR
    R["Link: 17 numbers<br/>measured once"] --> IN["20 inputs"]
    C["Candidate: 3 controls"] --> IN
    IN --> SS["Standard scaler"]
    SS --> D1["Dense 16, ReLU"]
    D1 --> D2["Dense 16, ReLU"]
    D2 --> O["Dense 1<br/>predicted score, dB"]
```

- **Type:** a small fully connected network (scikit-learn `MLPRegressor`),
  not a CNN. Adam, L2 weight 0.001, learning rate 0.001, at most 1,500
  iterations, seed 20261221.
- **Model choice:** Ridge regression, Extra Trees and this MLP were trained.
  The one with the lowest validation regret (top-five policy) was kept, then
  refit on training plus validation data.

**Data split.** A family is one loss and skin share; its 3 noise levels and 3
seeds (9 scenarios) always stay in the same set.

| Set | Scenarios | Rows (scenario × candidate) | Use |
|---|---|---|---|
| Train | 81 | 10,125 | Fit the models |
| Validation | 54 | 6,750 | Pick the model, freeze the policy |
| Test | 72 | 9,000 | Final result only |

- Train: the Phase 2 training scenarios plus 10, 14, 18 and 22 dB at skin
  share 0.50.
- Validation: the Phase 2 validation scenarios plus 11, 15, 19 and 21 dB at
  skin share 0.50.
- Test: 8, 11, 21 and 24 dB at skin shares 0.35 and 0.65.

### 3.5 How V1 picks a CTLE

```mermaid
flowchart TD
    A["Reference observation<br/>gives 17 numbers"] --> B{"All 17 inside the<br/>range seen in training?"}
    B -- no --> F["Coarse-to-fine fallback"]
    B -- yes --> C["MLP scores all 125 candidates"]
    C --> D["Measure the top 5"]
    D --> E{"Any valid<br/>measurement?"}
    E -- no --> F
    E -- yes --> G["Best measured of the 5"]
    F --> OUT["Chosen CTLE"]
    G --> OUT
```

### 3.6 V1 result (Phase 5 test set, 72 scenarios)

| Measure | Value |
|---|---|
| Prediction error, MAE / RMSE | 0.709 / 1.078 dB |
| Regret of the model's top 1 / of the best in its top 5 / of the final policy | 0.0222 / 0.0133 / 0.000047 dB |
| Fallback to coarse-to-fine | 67 of 72 scenarios (93.1%) |
| Measurements: policy / coarse-to-fine | 32.32 / 34.33 |
| Same choice as coarse-to-fine / as the oracle | 72 of 72 / 69 of 72 |
| BER check: PRBS31, 1,048,576 bits per run, 144 rows | 102 rows error-free; worst BER 0.00664 |

On validation (54 scenarios): MAE 0.557 dB, RMSE 0.712 dB, policy regret
0.000918 dB, fallback in 2 of 54.

**Meaning.** The low regret came from the fallback, not from the model.
V1 did not shorten the search and gave no BER gain.

### 3.7 Why V1 fell short, and the V2 fix

| V1 problem | Effect | V2 fix |
|---|---|---|
| The three stages overlap (0.07–0.42 cycles/UI); no stage acts on the long ISI tail | One corner wins 54 of 72 test scenarios, so there is little to learn | A low-frequency shelf stage |
| Crosstalk is added after the CTLE | Crosstalk is the same for every candidate, so peaking has no crosstalk cost | Crosstalk passes through the victim's CTLE |
| Each candidate is sampled at its own peak | Timing that no real receiver has | Mueller–Müller or bang-bang clock recovery |
| No front-end filter | 55–69% of the noise after the CTLE aliases from above Nyquist | A front-end low-pass filter (AFE) |
| One reference observation at one sample per UI | It cannot tell apart signal parts that fold onto the same frequency, so it predicts other candidates poorly | A second burst half a UI later (section 6.1) |
| Reference features outside the training range | 93% fallback | Physics first; ML only as a correction |

Two design questions from V1:

- **Ranker or direct predictor?** V1 scores every candidate (a ranker), then
  measures the best few. A direct predictor would output the codes at once,
  but it has only one label per scenario and fails badly when one stage is
  wrong. V2 keeps scoring every candidate, but physics computes the score and
  ML only corrects it.
- **MLP or CNN?** The input is a short table of numbers, so a small dense
  network fits. Nothing suggests a CNN would do better; the V2 plan defers
  CNNs.

## 4. V2: the plan

V2 follows [ML_EQUALIZER_V2_PLAN.md](ML_EQUALIZER_V2_PLAN.md). First make
the benchmark realistic, then build a physics selector and a fast evaluator.
ML comes last, and only if physics leaves something to learn.

The two pipelines side by side:

```mermaid
flowchart LR
    subgraph V1G ["V1, frozen"]
        a1["1 burst through the<br/>reference CTLE"] --> a2["MLP scores<br/>125 candidates"]
        a2 --> a3["Measure<br/>the top 5"]
        a3 --> a4["Fallback when inputs leave<br/>the training range: 93%"]
    end
    subgraph V2G ["V2, planned"]
        b1["3 bursts: CTLE A, A half<br/>a UI later, CTLE B"] --> b2["Physics scores<br/>1,715 candidates"]
        b2 --> b3["ML correction,<br/>only if needed"]
        b3 --> b4["Measure<br/>the top 1–3"]
        b4 --> b5["Fallback when a measurement<br/>disagrees with its prediction"]
    end
```

```mermaid
flowchart LR
    B["Realistic benchmark<br/>Stages 1a, 1b"] --> P["Physics selector<br/>Stage 2"]
    P --> F["Fast evaluator<br/>Stage 3"]
    F --> D["Dataset v2<br/>Stage 4"]
    D --> G{"ML gate, Stage 5:<br/>physics regret at least 0.1 dB?"}
    G -- yes --> ML["Small MLP that<br/>corrects physics"]
    G -- no --> NO["No ML:<br/>physics is the result"]
    ML --> FB["Fallback rule<br/>Stage 6"]
    FB --> FR["Freeze and test<br/>on a fresh holdout, Stage 7"]
```

| Item | V1 | V2 |
|---|---|---|
| Catalog | 3 stages × 5 codes = 125 | A shelf (5 codes) plus 3 stages: 625 (codes 0–4), then 1,715 (codes −2..4) |
| Front end | None | AFE low-pass at 0.75 cycles/UI |
| Noise | Input noise | Input noise and noise after the CTLE; Stage 1b adds HF-stage noise and TX noise |
| Crosstalk | Added after the CTLE | NEXT and FEXT through the victim's CTLE |
| Clock | Each candidate's own peak | Mueller–Müller (P1–P3) or bang-bang (P4) |
| Equalizer | FFE 3+1+12 | Four profiles; P4 has a DFE |
| Trainer in the diagnostics | NLMS | Least squares (the converged result); NLMS stays the label definition |
| Pulse window | 4 + 40 UI | 4 + 200 UI, because the shelf acts on a long tail |
| Selector | MLP ranker | Physics first; ML only as a correction |

## 5. V2 benchmark: how a candidate is scored

### 5.1 Signal chain

```mermaid
flowchart LR
    S["PAM4 symbols"] --> TX["TX<br/>levels, RLM, TX noise,<br/>3-tap FFE"]
    TX --> CH["Channel<br/>loss + reflections"]
    CH --> A1(("+"))
    N1["Input noise σ_in<br/>NEXT and FEXT"] --> A1
    A1 --> HS["High stage"]
    HS --> A2(("+"))
    N2["HF-stage noise σ_HF"] --> A2
    A2 --> MS["Mid stage"]
    MS --> LS["Low stage"]
    LS --> SH["Shelf"]
    SH --> AFE["AFE"]
    AFE --> A3(("+"))
    N3["Noise after the CTLE<br/>σ_post"] --> A3
    A3 --> SM["Sampler<br/>locked clock + jitter"]
    SM --> EQ["FFE, + DFE in P4"]
    EQ --> SL["Slicer"]
```

- Stage 1a has the channel, σ_in, crosstalk, σ_post and clock recovery.
  Stage 1b adds the rest (TX terms, reflections, σ_HF, jitter, aggressor
  clock drift, PVT corners), each off by default.
- The stages are linear, so their order changes only the noise made inside
  the chain. The high stage comes first, as in published designs, so it does
  not boost σ_HF.

### 5.2 Catalog: 1,715 candidates

```mermaid
flowchart TB
    subgraph C1715 ["1,715: shelf 0–4, stages −2..4"]
        subgraph C625 ["625: shelf 0–4, stages 0–4"]
            C125["125: shelf 0, stages 0–4<br/>the V1 catalog"]
        end
    end
```

| Control | Codes | Setting |
|---|---|---|
| Shelf | 0–4 | Low-frequency cut of 0, 1.5, 3, 4.5 or 6 dB (zero at 0.008 cycles/UI); code 0 is off |
| Low stage | −2..4 | Zero 0.055 → 0.100 cycles/UI; poles 0.15 and 0.60 |
| Mid stage | −2..4 | Zero 0.105 → 0.210; poles 0.35 and 1.00 |
| High stage | −2..4 | Zero 0.210 → 0.420; poles 0.70 and 1.50 |

- **Shelf:** 0 dB at high frequency and a cut at low frequency. It acts on
  the long ISI tail of skin-effect channels, which a short equalizer cannot
  reach.
- **Stage codes 0–4** are exactly V1. Codes −1 and −2 continue each zero
  ladder downward, with more peaking.
- **Reference:** `ctle-S0-L2-M2-H2` (the V1 reference, shelf off). **Center**
  of the 1,715 catalog: `ctle-S2-L1-M1-H1`.

### 5.3 Receiver profiles and clock recovery

| Profile | FFE taps: pre + main + post | DFE taps | Clock recovery | Models |
|---|---|---|---|---|
| P1 | 1 + 1 + 4 | 0 | Mueller–Müller | Short-FFE ADC receiver (the main case) |
| P2 | 2 + 1 + 8 | 0 | Mueller–Müller | Medium FFE |
| P3 | 3 + 1 + 12 | 0 | Mueller–Müller | The V1 equalizer (control) |
| P4 | 1 + 1 + 2 | 4 | Bang-bang | Mixed-signal receiver with a DFE |

Clock recovery searches 1/64-UI steps within ±0.5 UI of the pulse peak:

- **Mueller–Müller:** lock where the first pre-cursor equals the first
  post-cursor, p(t − 1) = p(t + 1).
- **Bang-bang:** lock where the pulse is equal half a UI before and after,
  p(t − 0.5) = p(t + 0.5).

The CTLE changes the pulse, so it also moves the lock point. **Picking a CTLE
also picks a sampling phase.**

### 5.4 Score of one candidate

```mermaid
flowchart TD
    A["Receiver response:<br/>shelf × low × mid × high × AFE"] --> B["Symbol response<br/>at 64 samples per UI"]
    B --> C["Lock the clock<br/>with the profile's rule"]
    C --> D["Sample once per UI:<br/>4 pre-cursors, main, 200 post-cursors"]
    D --> E["Training and measurement streams:<br/>signal, ISI, noise, crosstalk"]
    E --> F["Train FFE and DFE on 50,000 symbols<br/>least squares or NLMS"]
    F --> G["Equalize 50,000 other symbols<br/>the DFE uses its own decisions"]
    G --> H["Score: smallest of the<br/>3 eye SNRs (CMIS)"]
```

- The diagnostics train by least squares: the question is how much the CTLE
  choice matters with a well-trained equalizer. NLMS was within 0.03 dB for
  P1 and P3, but 0.9 dB lower for P4 (an open Stage 3 item).
- One evaluation takes 25–90 ms.
- The evaluator draws no random numbers. All candidates of a scenario share
  its random streams, so differences between candidates are exact, and
  coarse-to-fine can be replayed on stored scores.

### 5.5 Coarse-to-fine in V2

The same search, on four controls:

| Catalog | Coarse codes per control | Coarse points | Measurements in all |
|---|---|---|---|
| 125 | 0, 2, 4 | 27 | 34–53 |
| 625 | 0, 2, 4 | 81 | 96–161 |
| 1,715 | Shelf 0, 2, 4; stages −2, 1, 4 | 81 | 104–116 (Stage 1b means) |

### 5.6 Stage 1b scenarios

| Family | Scenarios | Content |
|---|---|---|
| `base` | 24 | The Stage 1a grid: loss 12, 20, 28 dB × skin share 0.35, 0.65 × low or high noise × no crosstalk or 3 mV crosstalk |
| `extended` | 24 | The same 24 with the terms every real link has (planning values below) |
| `stress` | 24 | 12 one-term variants on 2 centers (12 and 28 dB loss, with crosstalk) |

| Term | `extended` value | `stress` value |
|---|---|---|
| TX noise | SNR_TX 31 dB | 29 dB |
| Level mismatch (RLM) | 0.96 | 0.92 |
| HF-stage noise σ_HF | 1.4 mV rms | 3 mV |
| Random jitter | 0.01 UI rms | 0.02 UI |
| Aggressor clock offset | 100 ppm (crosstalk scenarios only) | 100 ppm |
| Reflections | Off | One echo (rho 0.05 at 7.4 UI); a notch (two echoes) |
| TX FFE (pre, post taps) | Off | Mild (−0.05, −0.10) and strong (−0.10, −0.20) |
| PVT corner | Off | Slow, fast, and more peaking |

With every term off, Stage 1b reproduces Stage 1a bit for bit.

## 6. The planned selector (Stages 2–7)

### 6.1 Reference observation: three short bursts

```mermaid
flowchart LR
    B1["Burst 1<br/>reference CTLE A, phase 0"] --> P["Pulse every half UI:<br/>alias-free transfer and timing"]
    B2["Burst 2<br/>CTLE A, phase + 0.5 UI"] --> P
    B1 --> N["Noise split:<br/>input noise vs noise after the CTLE"]
    B3["Burst 3<br/>CTLE B, far from A in noise gain"] --> N
```

- Each burst is about 4,000 known symbols (QPRBS13).
- Burst 2 needs a receiver that can shift its sampling phase by half a UI.
  A receiver that cannot is "baud-rate only" (Track B, section 6.4).

Why burst 2 matters (plan prototype, analytic truth, FFE 1+1+4):

| Reference observation | Rank correlation of predicted and true scores |
|---|---|
| One burst, one sample per UI | −0.22 to 0.63 |
| Two bursts half a UI apart | 0.999 to 1.000 |
| Two bursts, CTLE ±12% off nominal (PVT) | At least 0.97 |

### 6.2 Physics selector (Stage 2)

```mermaid
flowchart TD
    R["Bursts 1–3"] --> PE["Pulse by least squares:<br/>−4..+40 UI, plus a tail model"]
    R --> NS["Noise split by NNLS<br/>from residual lags 0..3"]
    R --> TE["TX SNR and RLM<br/>from the level means"]
    PE --> TR["Move the pulse to every candidate:<br/>multiply by candidate response ÷ response of A"]
    TR --> TM["Timing model:<br/>where each candidate locks"]
    TM --> FOM["Score per candidate:<br/>Wiener SNR for an FFE,<br/>MMSE-DFE SNR for P4"]
    NS --> FOM
    TE --> FOM
    FOM --> RK["Rank all candidates"]
```

- It works like COM (the IEEE 802.3 Channel Operating Margin): an analytic
  score from a pulse response. The new part is a pulse estimated online from
  a few thousand symbols.
- Cost: one small solve per candidate, under 5 million multiply-adds for 625
  candidates.
- **Exit gate:** mean top-1 regret ≤ 0.1 dB on validation families.

### 6.3 Fast evaluator (Stage 3)

| Step | Full evaluator (labels) | Fast evaluator (online) |
|---|---|---|
| Settle | Fixed skip | Modeled: the shelf settles slowly |
| Train | 50,000 symbols | About 2,000 |
| Measure | 50,000 symbols | About 8,000 |
| Random streams | Shared by all candidates | New for every measurement, as in hardware |

- At 8,000 symbols, one measurement has about 0.085 dB of noise, the same size
  as the gaps between near ties. Shared streams would hide that.
- **Exit gate:** at most 0.05 dB added mean regret.

### 6.4 ML: a small correction on top of physics (Stage 5)

*Baud-rate physics* uses bursts 1 and 3 only; *half-UI physics* also uses
burst 2. Without burst 2, physics cannot see aliasing or each candidate's
sampling phase. ML learns that missing part:

```text
predicted SNR(c) = baud-rate physics SNR(c) + f(x, c)
```

```mermaid
flowchart LR
    PB["Baud-rate physics SNR<br/>of candidate c"] --> SUM(("+"))
    X["Inputs: physics SNR, its gap to the best,<br/>noise gain, stage controls, link context"] --> MLP["MLP, 2 layers × 32"]
    MLP --> SUM
    SUM --> OUT["Predicted SNR of c"]
```

- **Target:** the label minus the baud-rate physics prediction.
- **Link context:** cursor-to-ISI ratio, tail estimate, residual lags and
  the noise-split estimates.
- **Gate first:** if baud-rate physics already has mean regret below 0.1 dB
  on validation, stop: no ML.
- **Success test (H_ML):** on held-out channel families, ML closes at least
  80% of the regret gap between baud-rate physics and half-UI physics, with
  the same number of measurements.
- **Track A** (a receiver that has burst 2): a correction on half-UI physics.
  The expected gain is about 0; it is run once as a check.

### 6.5 Selection and stopping

```mermaid
flowchart TD
    A["Rank all candidates<br/>by predicted SNR"] --> B["Fast-measure the top candidate"]
    B --> C{"Measured and predicted<br/>differ by more than τ?"}
    C -- yes --> CF["Escalate to fast<br/>coarse-to-fine"]
    C -- no --> D["Fast-measure the next ones,<br/>up to K = 1–3 in all"]
    D --> E["Best measured"]
    CF --> E
    E --> V["Verify with the full evaluator:<br/>reported, never used to choose"]
```

- K is chosen on validation. τ is the 99th percentile of the prediction error
  on validation.
- Optional: stop early once a target SNR, T_link, is met.

### 6.6 Cost, pass bar and attribution

**Cost** counts symbols, not candidates:

```text
cost = reference bursts + sum over measured candidates (settle + train + measure)
       + fallback + verification
```

Planning estimates for 625 candidates:

| Method | Symbols |
|---|---|
| Coarse-to-fine, full evaluator | 9.6–16.1 million |
| Coarse-to-fine, fast evaluator | 1.0–1.6 million |
| Physics plus 1–2 fast measurements | About 22,000–44,000 |

**Pass bar** (fresh holdout, in priority order):

| # | Item | Bar |
|---|---|---|
| 1 | Quality | Mean regret ≤ 0.05 dB and 95th percentile ≤ 0.2 dB (full evaluator) |
| 2 | Cost | At least 5× fewer symbols than fast coarse-to-fine |
| 3 | Failures | At most 2% of scenarios with regret above 0.5 dB, or below T_link |
| 4 | ML | Beats baud-rate physics and meets H_ML (paired per scenario, p < 0.05) |
| 5 | Measurements | Reported, secondary |

**Attribution:** which part gives the gain.

| Evaluator | Coarse-to-fine | Physics | Physics + ML |
|---|---|---|---|
| Full | V1 baseline | B-full | C-full |
| Fast | A | B | C |

A minus the V1 baseline is the DSP gain, B − A the physics gain, and C − B
the ML gain.

## 7. Roadmap and status

```mermaid
flowchart LR
    S0["0 Baseline ladder"] --> S1a["1a Benchmark, part 1"]
    S1a --> S1b["1b Benchmark, part 2"]
    S1b --> S2["2 Physics selector"]
    S2 --> S3["3 Fast evaluator"]
    S3 --> S4["4 Dataset v2"]
    S4 --> S5["5 ML gate and MLP"]
    S5 --> S6["6 Fallback"]
    S6 --> S7["7 Freeze and holdout"]
    classDef done fill:#d4edda,stroke:#2e7d32
    classDef next fill:#fff3cd,stroke:#b7950b
    class S1a,S1b done
    class S2 next
```

| Stage | Content | Exit gate | Status |
|---|---|---|---|
| 0 | Baselines on the saved V1 data | Reproduces the plan's V1 numbers | Not built |
| 1a | Shelf, AFE, profiles P1–P4, crosstalk through the CTLE, clock recovery | Mean headroom ≥ 0.5 dB for one profile, 625 candidates | Passed (PR #6) |
| — | Catalog-range probe | — | "Widen" (PR #7) |
| 1b | Reflections, TX terms, σ_HF, jitter, clock drift, PVT; 1,715 candidates | The same gate on the `extended` family, 1,715 candidates | Passed (2026-12-30) |
| 2 | Physics selector | Mean top-1 regret ≤ 0.1 dB on validation | Next |
| 3 | Fast evaluator | ≤ 0.05 dB added regret | — |
| 4 | Dataset v2 (stress matrix) | Manifest, leakage and factor-correlation checks | — |
| 5 | ML gate, then the correction MLP | Gate: baud-rate physics regret ≥ 0.1 dB. Exit: H_ML met | — |
| 6 | Fallback rule | Fallback and failure rates | — |
| 7 | Freeze; fresh holdout and stress tests | The pass bar | — |

**History of the algorithm:**

| Date | Step | What changed |
|---|---|---|
| 2026-12-20 | V1 Phases 1A, 1B and 2 (PRs #1–#3) | Three-stage catalog (125), evaluator, LTP, PRBS checker, labels |
| 2026-12-21 | V1 Phase 3 (PR #4) | Rankers (Ridge, Extra Trees, MLP) and the top-5 policy with fallback |
| 2026-12-22 | V1 Phases 4 and 5 (PR #5) | Generalization test, more training families, a fresh holdout. V1 frozen |
| 2026-12-29 | V2 Stage 1a (PR #6) | Shelf stage (625), AFE, P1–P4, crosstalk through the CTLE, clock recovery, σ_post |
| 2026-12-29 | Analysis tool and range probe (PR #7) | The probe says: widen every stage to codes −2..4 |
| 2026-12-29 | V2 Stage 1b (commit ebd9352) | 1,715 candidates; reflections, TX terms, σ_HF, jitter, aggressor drift, PVT |
| 2026-12-30 | Stage 1b run analyzed | Gate passed; fixed-phase crosstalk artifact found; Stage 2 is next |

This note is updated after each stage.

## 8. Results so far

### 8.1 Stage 1a: the CTLE choice matters

Mean headroom over `ctle-S0-L2-M2-H2`, 625 candidates, 24 scenarios:

| Profile | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| Headroom (dB) | 2.98 | 1.67 | 1.08 | 2.41 |

- The gate passed for all four profiles.
- The best shelf depth depended only on the channel.
- The best candidate often sat at the strongest-peaking edge of a stage,
  which led to the range probe.

### 8.2 Range probe: widen the stages

Codes −1 and −2 below every stage (1,715 candidates), run on P1 and P4. Mean
gain: P1 0.35 dB, P4 0.10 dB, mostly at 28 dB loss. Decision: all three stages
use codes −2..4; the shelf stays unchanged.

### 8.3 Stage 1b: the choice still matters on realistic links

Mean headroom over the reference, `extended` family:

| Profile | 125 candidates | 625 | 1,715 | Gate |
|---|---|---|---|---|
| P1 | 1.73 | 2.47 | 2.74 | Pass |
| P2 | 0.85 | 1.30 | 1.41 | Pass |
| P3 | 0.63 | 0.85 | 0.94 | Pass |
| P4 | 0.67 | 1.83 | 1.93 | Pass |

The `base` family reproduced Stage 1a exactly (625 candidates × 24 scenarios
× 4 profiles). No measurement was invalid, and every clock locked.

**The bar for a selector.** Mean regret in the `extended` family (dB):

| Method | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| Reference CTLE | 2.74 | 1.41 | 0.94 | 1.93 |
| One fixed CTLE, chosen without the scored scenario | 1.16 | 0.68 | 0.47 | 0.63 |
| One CTLE per loss level, chosen the same way | 0.14 | 0.07 | 0.08 | 0.41 |
| Coarse-to-fine, about 110 measurements | 0.04 | 0.02 | 0.00 | 0.13 |

**Findings** (`extended` family unless a row says otherwise):

| Finding | Numbers | What it means for Stage 2 |
|---|---|---|
| Realistic terms cost SNR and a little headroom | Best SNR at 12 dB: 22 → 19 dB; headroom −0.3 to −0.6 dB | The choice still matters |
| The shelf gives the most; the extra codes a little | Shelf: +0.22 to +1.16 dB; codes −2 and −1: +0.09 to +0.27 dB | Keep both |
| The catalog edges do not limit the choice | An edge code adds 0.00–0.22 dB on average, 0.35 dB at most (all families); shelf code 0 is never best | 1,715 candidates are enough |
| The top is flat | Median 16–41 candidates within 0.1 dB of the best | Grade selectors by regret, not by exact match |
| Fixed-phase crosstalk artifact, P1–P3 only (`base` and `stress`) | At 12 dB with a fixed-phase aggressor, the best candidate locks 0.16–0.27 UI early, where the aggressor is quiet. That choice loses 2.4–2.7 dB when the aggressor clock drifts, and 1.9–2.3 dB with 0.02 UI jitter. P4 (bang-bang) is immune | Labels need drifting aggressors |
| A loss lookup table is a strong baseline | 0.07–0.41 dB regret | Report it next to physics |
| Coarse-to-fine misses the quality bar for P4 | Mean regret 0.13–0.15 dB; 33% of scenarios above 0.2 dB | P4 is where a selector can beat search on quality |
| The choice rarely decides pass or fail at 11 dB | In 0–5 of 24 scenarios per profile and family; at 28 dB the best mean SNR is 8.6–9.4 dB for P1–P3 | Report SER at calibrated stress (plan §7.2) |

## 9. Files

| Part | V1 | V2 |
|---|---|---|
| Catalog and filtering | [`ctle_cascade.py`](../../src/serdes_sim/ctle_cascade.py) | [`ctle_cascade_v2.py`](../../src/serdes_sim/ctle_cascade_v2.py) |
| Evaluator and coarse-to-fine | [`ctle_benchmark.py`](../../src/serdes_sim/ctle_benchmark.py) | [`ctle_benchmark_v2.py`](../../src/serdes_sim/ctle_benchmark_v2.py) |
| Scenarios and runs | [`ctle_dataset.py`](../../src/serdes_sim/ctle_dataset.py) | [`ctle_v2_diagnostic.py`](../../src/serdes_sim/ctle_v2_diagnostic.py), [`ctle_v2b_diagnostic.py`](../../src/serdes_sim/ctle_v2b_diagnostic.py) |
| Analysis | — | [`ctle_v2_analysis.py`](../../src/serdes_sim/ctle_v2_analysis.py), [`ctle_v2_range_probe.py`](../../src/serdes_sim/ctle_v2_range_probe.py), [`ctle_v2b_analysis.py`](../../src/serdes_sim/ctle_v2b_analysis.py) |
| Model training | [`ctle_ranker.py`](../../src/serdes_sim/ctle_ranker.py) | Stage 5 |
| Policy and test | [`ctle_test_eval.py`](../../src/serdes_sim/ctle_test_eval.py) | Stages 2, 6 and 7 |

Documents, all in this folder:

- [ML_EQUALIZER_V2_PLAN.md](ML_EQUALIZER_V2_PLAN.md): the plan, gates and pass bar.
- [ML_EQUALIZER_BENCHMARK_3STAGE_V2.md](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md): the exact V2 model.
- [ML_EQUALIZER_COMMANDS.md](ML_EQUALIZER_COMMANDS.md): every run command.
- [ML_EQUALIZER_V1_AUDIT.md](ML_EQUALIZER_V1_AUDIT.md): what V1 got right and wrong.
- [PAM4_SERDES_REFERENCE_NOTES.md](PAM4_SERDES_REFERENCE_NOTES.md): the reference PDFs in short.

Saved results, under `data/ml_equalizer/`:

| Run | Folder |
|---|---|
| V1 Phase 5 model choice and validation | [`phase5-v1`](../../data/ml_equalizer/phase5-v1/model_selection.json) |
| V1 Phase 5 test | [`phase5-test-v1`](../../data/ml_equalizer/phase5-test-v1/test_report.json) |
| V2 Stage 1a | `v2-stage1a-diagnostic` |
| V2 range probe | `v2-catalog-range-probe` |
| V2 Stage 1b | `v2-stage1b-diagnostic` |
