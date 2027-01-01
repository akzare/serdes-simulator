# CTLE selection: algorithm and model

**Status, 2027-01-01.** V1 is finished and frozen. In V2, the benchmark
(Stages 1a and 1b) and the physics selector (Stage 2) are done: the Stage 2
gate passed for all four receiver profiles. The Stage 3 gate failed: a fast
measurement checks the physics top 5 well enough, but a fast search does not
match the long search (section 8.5). The ML gate (Stage 5) closed every
profile: baud-rate physics, without A/2, chose with a mean regret of
0.028–0.083 dB, so ML stops (section 8.6). Everything here is a software
simulation, not measured hardware.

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
| Acquisition | The known symbols the receiver records at a few reference settings before it chooses (Stage 2: 17,600) |
| Figure of merit | A formula that gives a candidate's eye SNR from its pulse response and noise, without training an equalizer (as in COM) |
| True-input check | The same figure of merit fed with the scenario's true pulses and noise. Its regret is the formula's own error; the selector adds the estimation error |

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
| One reference observation at one sample per UI | It cannot tell apart signal parts that fold onto the same frequency, so it predicts other candidates poorly | A reference setting sampled half a UI later, A/2 (section 6.1) |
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
    subgraph V2G ["V2: physics built (Stage 2), the rest planned"]
        b1["4 reference settings: A, A half<br/>a UI later, B, C; 17,600 symbols"] --> b2["Physics scores<br/>1,715 candidates"]
        b2 --> b3["ML correction,<br/>only if needed"]
        b3 --> b4["Measure<br/>the top 1–3"]
        b4 --> b5["Fallback when a measurement<br/>disagrees with its prediction"]
    end
```

```mermaid
flowchart LR
    B["Realistic benchmark<br/>Stages 1a, 1b"] --> P["Physics selector<br/>Stage 2"]
    P --> F["Fast evaluator<br/>Stage 3"]
    F --> G{"ML gate, Stage 5:<br/>baud-rate physics regret<br/>at least 0.1 dB?"}
    G -- yes --> D["Dataset v2, Stage 4,<br/>for those profiles"]
    D --> ML["Small MLP that<br/>corrects physics"]
    G -- no --> NO["No ML:<br/>physics is the result"]
    ML --> FB["Fallback rule<br/>Stage 6"]
    NO --> FB
    FB --> FR["Freeze and test<br/>on a fresh holdout, Stage 7"]
```

The ML gate runs right after Stage 3, on the labels that already exist, and
before any new dataset is made (plan §9.1, item 6).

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
  P1 and P3, but 0.9 dB lower for P4. Stage 3 settled this: the labels stay
  LS, the fast evaluator uses LS for every profile, and NLMS for P4 is a
  sensitivity result only (plan §9.1, item 3). On 2,000 training symbols
  NLMS read 1.7 dB low and chose worse than LS (0.093 against 0.060 dB).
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

## 6. The V2 selector (Stage 2 built, Stages 3–7 planned)

### 6.1 Reference acquisition: four settings, interleaved

The transmitter sends a known PRBS13 pattern (PAM4, Gray-coded). The receiver
records it at four reference settings:

| Setting | CTLE | Sampling | What it is for |
|---|---|---|---|
| A | `ctle-S0-L2-M2-H2` (the reference CTLE) | At its clock-recovery lock | The pulse |
| A/2 | The same | Half a UI later | With A: the pulse every half UI, free of aliasing |
| B | `ctle-S0-L2-M2-H-2` (high stage at its strongest code) | At its lock | Tells input noise from HF-stage noise |
| C | `ctle-S0-L-2-M-2-H2` (low and mid stages at their strongest codes) | At its lock | A third noise shaping, so the noise split is well posed |

```mermaid
flowchart LR
    subgraph R1["Round 1 of 4"]
        direction LR
        a["A<br/>100 + 1,000"] --> ah["A/2<br/>100 + 1,000"] --> b["B<br/>100 + 1,000"] --> c["C<br/>100 + 1,000"]
    end
    R1 --> R2["Rounds 2, 3, 4:<br/>the same"]
```

- **Length.** Each visit drops 100 symbols (settling and relock) and records
  1,000. Four rounds of four visits: 4 × 4 × 1,100 = **17,600 symbols**.
- **Why interleave.** Aggressor clocks drift (100 ppm in the labels). Separate
  long bursts would each see a different crosstalk phase, so their noise could
  not be compared. Short interleaved visits let all four settings see the same
  phases.
- **Why setting C.** Without it (A, A/2, B: 13,200 symbols), the noise split
  is poorly conditioned: condition number about 81 instead of 37, and twice
  the regret (section 8.4).
- **Why A/2.** One sample per UI cannot tell apart signal parts that fold onto
  the same frequency. A plan prototype gave a rank correlation of −0.22 to
  0.63 with one sample per UI, and 0.999 to 1.000 with the half-UI pair.

### 6.2 Physics selector (Stage 2, `v2-physics-selector-v1`)

```mermaid
flowchart TD
    R["Acquisition:<br/>A, A/2, B, C"] --> PE["1. Pulse fit per setting:<br/>taps −4..+40 UI, exponential tail to +200 UI"]
    PE --> RL["2. Level mismatch (RLM):<br/>one extra regressor"]
    PE --> TR["3. Transfer: the half-UI pulse of A<br/>× H_candidate / H_A (nominal design)"]
    TR --> TM["4. Timing: each candidate's lock,<br/>with the receiver's own rule"]
    PE --> NS["5. Noise split: NNLS on residual lags 0–3<br/>of A, B, C; 5 sources"]
    TM --> FOM["6. Figure of merit per candidate:<br/>Wiener FFE, ideal-feedback DFE for P4"]
    NS --> FOM
    RL --> FOM
    FOM --> PICK["7. Pick the best prediction"]
```

| Step | What it does |
|---|---|
| 1. Pulse fit | Least squares on the known pattern: free taps from −4 to +40 UI around the cursor, then a sum of exponentials (time constants 5, 20 and 80 UI) out to +200 UI, because the shelf acts on a long tail |
| 2. RLM | The inner PAM4 levels are fitted as one extra regressor at A, B and C. Mean error below 0.001 |
| 3. Transfer | A's pulse every half UI, times the ratio of the nominal CTLE responses. The AFE cancels in the ratio. Only the nominal design is used, not the chip's PVT corner |
| 4. Timing | The Mueller–Müller (P1–P3) or bang-bang (P4) rule on each rebuilt pulse, at 1/64 UI. Mean lock error 0.006–0.007 UI |
| 5. Noise split | The autocorrelation of the fit residual (lags 0–3) at A, B and C gives 12 equations for 5 non-negative variances: input noise, crosstalk (flat coupling, averaged over the aggressor phase), HF-stage noise, post-CTLE noise and TX noise. Each source has a known shape through each setting |
| 6. Figure of merit | For each candidate: its pulse, its noise (each source through that candidate), its sampling phase and the jitter term go into the profile's Wiener FFE (plus an ideal-feedback DFE for P4). The SNR of the three eyes follows from the RLM levels; the score is the smallest |
| 7. Pick | The candidate with the highest predicted score |

The selector knows only what a receiver could know: the pattern, its own
samples, the nominal catalog and its own profile. It does not know the
channel, the noise levels, the crosstalk, the jitter or the PVT corner.

**Cost.** About 540 million multiply-adds for the 1,715 candidates (P1 538
million, P3 546 million). Per candidate, 317 thousand, of which 266 thousand
are the lock search. A table of the nominal catalog (transfer ratios and noise
shapes) is built once per CTLE design and is not part of this cost.

**Exit gate:** mean top-1 regret ≤ 0.1 dB on the validation families, with no
invalid choice. **Passed** for all four profiles (section 8.4).

### 6.3 Fast evaluator (Stage 3)

Settings frozen in plan §9.1 before any Stage 3 run (module `ctle_fast_v2`):

| Step | Full evaluator (labels) | Fast evaluator (online) |
|---|---|---|
| Settle | 256-symbol warm-up | 256 symbols, charged (the slowest pole, about 17 UI, decays by about e⁻¹⁵) |
| Train | 50,000 symbols, LS | 2,000 symbols, LS; FFE and DFE solved jointly for P4 |
| Measure | 50,000 symbols | 8,000 symbols |
| Random streams | Shared by all candidates | New for every measurement, as in hardware |
| Symbols per try | 100,000 | 10,261–10,263 (settle, FFE delay, training, measurement) |

- At 8,000 symbols, one measurement was expected to have about 0.085 dB of
  noise, the same size as the gaps between near ties. Shared streams would
  hide that. Measured: 0.12–0.14 dB near the best candidates, and 0.20–0.28 dB
  with the drifting aggressors of `stress-drift`.
- The clock lock still uses the candidate's true pulse: an idealization (no
  lock noise, no clock-recovery time).
- **Exit gate:** the fast choice adds at most 0.05 dB mean regret over a
  full-evaluator choice with its own independent streams, per profile, for
  two tasks: choosing among the physics top 5, and the complete
  coarse-to-fine search run live with fast measurements.
- **Also measured:** whether 1, 2, 3 or 5 fast checks beat physics top 1,
  and the symbols each method needs. A winner's own fast score is never
  reported as its SNR: picking the maximum biases it upward.
- **Result:** the gate failed. The top-5 task passed; the fast search did not
  (section 8.5).

### 6.4 ML: a small correction on top of physics (Stage 5)

> **Result (2027-01-01): not needed.** The gate closed every profile:
> baud-rate physics chose with a mean regret of 0.028–0.083 dB (limit
> 0.1 dB; section 8.6). The plan's claim, that physics without A/2 cannot
> see aliasing or each candidate's sampling phase, is corrected: B and C
> carry A's half-UI samples through their known responses, and the joint
> fit recovers them and the lock offsets. The design below is kept as
> planned; it is not built.

*Baud-rate physics* uses settings A, B and C only; *half-UI physics* also
uses A/2. The plan expected physics without A/2 to miss aliasing and each
candidate's sampling phase, and ML to learn that missing part:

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
  on validation, stop: no ML. Stage 2 measured half-UI physics (with A/2) at
  0.024–0.060 dB; baud-rate physics is measured in Stage 5.
- **The gate's opponent** (plan §9.2; run on 2027-01-01, section 8.6) is the strongest
  baud-rate physics, not A alone. B and C see the band near Nyquist through
  their known responses relative to A (H_B/H_A and H_C/H_A), so A's half-UI
  samples are solved jointly from B's and C's pulses, with a prior from 64
  links outside the validation set. It closed every profile, so the claim
  above (no aliasing without A/2) is corrected.
- **Success test (H_ML):** on held-out channel families, ML closes at least
  80% of the regret gap between baud-rate physics and half-UI physics, with
  the same number of measurements.
- **Track B** (a "baud-rate only" receiver, which cannot sample at A/2):
  the correction above. This is where ML can help.
- **Track A** (a receiver that can sample at A/2): a correction on half-UI physics.
  The expected gain is about 0; it is run once as a check.

### 6.5 Selection and stopping

```mermaid
flowchart TD
    A["Rank all candidates<br/>by predicted SNR"] --> B["Fast-measure the top candidate"]
    B --> C{"Measured and predicted<br/>differ by more than τ?"}
    C -- yes --> CF["Escalate to fast<br/>coarse-to-fine"]
    C -- no --> E["Keep the top candidate"]
    CF --> E
    E --> V["Verify with the full evaluator:<br/>reported, never used to choose"]
```

- K = 1. Stage 3 measured K = 1, 2, 3 and 5: more fast checks do not improve
  the choice, and for P1 to P3 they make it slightly worse (section 8.5). The
  one fast try verifies the link and feeds the consistency check. τ is the
  99th percentile of the prediction error on validation.
- Optional: stop early once a target SNR, T_link, is met.

### 6.6 Cost, pass bar and attribution

**Cost** counts symbols, not candidates:

```text
cost = reference acquisition + sum over measured candidates (settle + train + measure)
       + fallback + verification
```

Planning estimates for 625 candidates:

| Method | Symbols |
|---|---|
| Coarse-to-fine, full evaluator | 9.6–16.1 million |
| Coarse-to-fine, fast evaluator | 1.0–1.6 million |
| Physics plus 1–2 fast measurements | About 22,000–44,000 |

Measured in Stage 2 (1,715 candidates): the acquisition is 17,600 symbols;
coarse-to-fine with the full evaluator measured 106–114 candidates of 100,000
symbols each, about 11 million symbols. Measured in Stage 3: the fast search
spends 1.14–1.18 million symbols (about 114 tries of 10,261–10,263), so
physics is about 65× below it, or about 41× with one fast check. That meets
the cost bar (item 2 below) on validation.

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
    S3 --> G5{"5 ML gate"}
    G5 -- "profiles with room" --> S4["4 Dataset v2"]
    S4 --> S5["5 Correction MLP"]
    S5 --> S6["6 Fallback"]
    G5 -- "no room: no ML" --> S6
    S6 --> S7["7 Freeze and holdout"]
    classDef done fill:#d4edda,stroke:#2e7d32
    classDef next fill:#fff3cd,stroke:#b7950b
    class S1a,S1b,S2,S3 done
    class G5 next
```

| Stage | Content | Exit gate | Status |
|---|---|---|---|
| 0 | Baselines on the saved V1 data | Reproduces the plan's V1 numbers | Not built |
| 1a | Shelf, AFE, profiles P1–P4, crosstalk through the CTLE, clock recovery | Mean headroom ≥ 0.5 dB for one profile, 625 candidates | Passed (PR #6) |
| — | Catalog-range probe | — | "Widen" (PR #7) |
| 1b | Reflections, TX terms, σ_HF, jitter, clock drift, PVT; 1,715 candidates | The same gate on the `extended` family, 1,715 candidates | Passed (PR #8) |
| 2 | Physics selector | Mean top-1 regret ≤ 0.1 dB on validation | Passed (2026-12-31): 0.024–0.060 dB |
| 3 | Fast evaluator | ≤ 0.05 dB added regret, for the top-5 check and the fast search | Failed (2027-01-01): top 5 passed (0.025–0.029 dB), the fast search did not (0.059–0.081 dB) |
| 5 (gate) | ML gate on the existing labels | Baud-rate physics regret ≥ 0.1 dB for a profile | Next |
| 4 | Dataset v2 (stress matrix), only for the profiles the gate leaves open | Manifest, leakage and factor-correlation checks | — |
| 5 | The correction MLP | H_ML met | — |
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
| 2026-12-29 | V2 Stage 1b (PR #8) | 1,715 candidates; reflections, TX terms, σ_HF, jitter, aggressor drift, PVT |
| 2026-12-30 | Stage 1b run analyzed | Gate passed; fixed-phase crosstalk artifact found; Stage 2 is next |
| 2026-12-30 | V2 Stage 2 code | Physics selector (four interleaved settings), 56 more labeled scenarios with drifting aggressors, the selector diagnostic |
| 2026-12-31 | Stage 2 runs | Gate passed for P1–P4. Checkpoints and `--resume` added after two lost label runs |
| 2026-12-31 | V2 Stage 3 code | Pre-registration (plan §9.1), the fast evaluator and its diagnostic |
| 2027-01-01 | Stage 3 run | Gate failed: top 5 passed, the fast search did not. K = 1 recommended; LS stays the fast trainer |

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

### 8.4 Stage 2: physics picks the CTLE

The selector was scored against the full evaluator's labels on 80 validation
scenarios per profile: the Stage 1b `extended` family (24) and two new
families with drifting aggressors, `continuous` (32, Latin hypercube over
all factors) and `stress-drift` (24, one strong impairment each).

Mean regret (dB) on the 80 validation scenarios:

| Method | P1 | P2 | P3 | P4 | Symbols before the choice |
|---|---|---|---|---|---|
| Physics, four settings (the gate) | **0.024** | **0.037** | **0.035** | **0.060** | 17,600 |
| Physics, best of its top 5 (measured) | 0.009 | 0.019 | 0.020 | 0.030 | 17,600 + 5 measurements |
| Physics, three settings (no C) | 0.047 | 0.070 | 0.072 | 0.084 | 13,200 |
| True-input check (same formula, true pulses and noise) | 0.002 | 0.002 | 0.000 | 0.002 | — |
| Coarse-to-fine (replayed on the labels) | 0.050 | 0.012 | 0.004 | 0.124 | About 11 million (106–114 measurements) |
| One CTLE per loss level, leave one out | 0.195 | 0.104 | 0.103 | 0.282 | Needs the loss |
| Reference CTLE | 2.80 | 1.42 | 0.97 | 1.99 | — |

More numbers (four settings, the 80 validation scenarios):

| Measure | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| 95th percentile of the regret (dB) | 0.094 | 0.151 | 0.125 | 0.276 |
| Scenarios above 0.2 dB (physics / coarse-to-fine) | 1 / 4 | 2 / 2 | 1 / 0 | 5 / 22 |
| Physics better / equal / worse than coarse-to-fine (±0.01 dB) | 30 / 28 / 22 | 8 / 36 / 36 | 3 / 38 / 39 | 40 / 16 / 24 |
| 95th percentile, best of the top 5 (dB) | 0.046 | 0.102 | 0.096 | 0.138 |
| Rank correlation of predictions and labels | 0.996 | 0.988 | 0.982 | 0.985 |

**Findings:**

| Finding | Numbers | What it means |
|---|---|---|
| The gate passed | 0.024–0.060 dB against 0.1 dB; no invalid choice | Physics alone picks the CTLE |
| About 600× fewer symbols than the long search (100,000 symbols per try) | 17,600 against about 11 million | Against the fast search measured in Stage 3: about 65× (section 8.5) |
| Better than the search for P4 | 0.060 against 0.124 dB; 5 against 22 scenarios above 0.2 dB | Where search is weakest (the DFE receiver), physics wins |
| Measuring the top 5 meets the quality bar on validation | Mean 0.009–0.030 dB, 95th percentile at most 0.14 dB (bar: 0.05 and 0.2 dB) | Measured here with the labels (long, exact tries). With fast tries it does not help (section 8.5) |
| The formula is nearly exact | True-input regret below 0.003 dB on average | Almost all of the loss is estimation error, not model error |
| Setting C matters | Three settings: about twice the regret, condition number 81 against 37, tails up to 0.88 dB | Keep four settings |
| The noise split is the weak point | Strong HF-stage noise (3 mV): 0.27–0.43 dB, the split calls it input noise. P4 at 28 dB with high noise and crosstalk: 0.29–0.30 dB, the split moves input noise into TX noise | The first thing to improve, with ML or a better split |
| The fixed-phase crosstalk artifact stays out of the gate | `stress` family, P1–P3: 0.30–0.41 dB; P4: 0.08 dB | Expected: the selector averages over the aggressor phase, and real aggressor clocks drift |
| Pass or fail at 11 dB | Changed once in 234 scenario–profile pairs that can pass (P4: 10.96 dB against 11.12 dB) | The choice rarely decides pass or fail |

### 8.5 Stage 3: a fast search is not a long search

The fast evaluator measures one candidate as a receiver could: 256 settle,
2,000 training and 8,000 measured symbols, with new noise each time. The
diagnostic compared its choices with those of the full evaluator on its own
new streams (the *full repeat*), 4 draws per scenario, on the same 80
validation scenarios. The gate (plan §9.1): the fast choice may add at most
0.05 dB mean regret, for both tasks.

| Task | Added regret, P1 / P2 / P3 / P4 (dB) | Gate |
|---|---|---|
| Choose among the physics top 5 | 0.029 / 0.025 / 0.026 / 0.029 | Passed |
| Coarse-to-fine search, run live | 0.069 / 0.071 / 0.081 / 0.059 | **Failed** |

Mean regret of each way of choosing (dB), and its cost:

| Method | P1 | P2 | P3 | P4 | Symbols before the choice |
|---|---|---|---|---|---|
| Physics top 1 | **0.024** | **0.037** | **0.035** | **0.060** | 17,600 |
| Physics top 5, fast tries | 0.038 | 0.044 | 0.047 | 0.060 | 17,600 + 5 fast tries |
| Fast search | 0.120 | 0.084 | 0.085 | 0.189 | 1.14–1.18 million |
| Long search (full repeat) | 0.050 | 0.014 | 0.005 | 0.130 | 10.7–11.4 million |

**Findings:**

| Finding | Numbers | What it means |
|---|---|---|
| A fast try is noisier than planned | Error spread near the best candidates 0.12–0.14 dB; 0.20–0.28 dB in `stress-drift` (plan: 0.085 dB) | Near ties cannot be told apart by one short try |
| The search's pick is decided by noise | The best of about 114 tries costs 0.06–0.07 dB (full repeat: at most 0.004 dB); the coarse step starts elsewhere in 56–72% of searches (full repeat: 4–13%) | Why the fast search fails its gate |
| The winner looks too good | Its own fast score is 0.19–0.28 dB above its label (top 5: 0.14–0.20 dB) | The achieved SNR is always the label |
| Fast checks do not improve the physics pick | Measured rule: slightly worse for P1–P3 (0.007–0.014 dB at K = 5), no change for P4. Combined rule: P4 gains 0.006–0.008 dB | K = 1 is recommended: the physics pick, verified by one fast try |
| The prediction beats one fast try | Within a scenario: 0.024–0.039 dB against 0.11–0.13 dB (calibration, 24 scenarios outside the 80) | The combined rule puts 0.89–0.97 of its weight on the prediction |
| Physics is far cheaper than the fast search | About 65× fewer symbols (about 41× with one fast check), and a lower regret on every profile | The cost bar (at least 5×) is met on validation |
| NLMS is not a fast trainer | P4: 1.7 dB below the labels; top-5 regret 0.093 against 0.060 dB with LS | LS stays; the open P4 trainer item is closed |

The gate failed as pre-registered, and the evaluator is not changed. A fast
measurement is good enough to check the physics top 5, but the fast search
is not a stand-in for the long search; it stays the measured, realistic
baseline. The run took 67 minutes on the 4-core laptop (6 workers).

### 8.6 Stage 5: no room for ML

The ML gate (plan §9.2) ran baud-rate physics, without A/2, on the same
80 validation scenarios and their stored labels. ML stays open for a
profile only if its mean regret is at least 0.1 dB or a choice is invalid.

| Design | Symbols | P1 | P2 | P3 | P4 |
|---|---|---|---|---|---|
| **Baud-rate (A, B, C; joint fit)** | 17,592 | **0.028** | **0.047** | **0.048** | **0.083** |
| Baud-rate, shorter records | 13,200 | 0.031 | 0.031 | 0.032 | 0.081 |
| A only (the prior's conditional mean) | 17,592 | 0.269 | 0.292 | 0.381 | 0.106 |
| Four-setting (Stage 2, with A/2) | 17,600 | 0.024 | 0.037 | 0.035 | 0.060 |

Mean regret in dB. **Findings:**

| Finding | Numbers | What it means |
|---|---|---|
| ML is closed for every profile | 95% intervals: P1 0.018–0.038, P2 0.033–0.061, P3 0.033–0.062, P4 0.059–0.108 dB; no invalid choice | Stop ML: no Stage 4 training set; go to the fallback (Stage 6) and the fresh holdout (Stage 7) |
| A/2 is worth little | Paired gap to four-setting 0.004 / 0.010 / 0.013 / 0.023 dB; the intervals of P3 (0.0004–0.026) and P4 (0.001–0.045) just exclude 0 | A receiver that cannot sample at A/2 loses at most a few hundredths of a dB |
| B and C carry the aliasing information | Half-UI error (median, over A's cursor squared): joint fit 1.0e-3 (MM) and 1.7e-3 (BB); A only 1.7e-2 and 1.1e-2; A/2 fit 7.6e-5 | The joint fit removes most of the error that A alone leaves |
| The lock offsets are found | Mean offset error, B / C: MM 0.011 / 0.015 UI, BB 0.005 / 0.007 UI (one lock step is 0.016 UI) | Within one lock step on average |
| Bad cases | p95 0.095 / 0.197 / 0.187 / 0.272 dB; above 0.2 dB: 1 / 3 / 4 / 9 of 80 (four-setting 1 / 2 / 1 / 5); one P4 scenario above 0.5 dB | Close to four-setting, a little worse for P4 |
| Pass or fail at 11 dB | 2 verdict changes in 234 cases that can pass, both P4 (four-setting: 1) | The choice rarely decides pass or fail |
| Shorter records do as well | 13,200 symbols: 0.031–0.081 dB | The record length is not the limit |
| The check passed | Four-setting repeated all 320 Stage 2 choices | The same code path as Stage 2 |

The probe before the gate (24 new continuous links, seed 7300, scored
against the oracle) gave 0.025 / 0.039 / 0.028 / 0.052 dB for baud-rate, so
the frozen settings were not changed. The gate ran 67 minutes on the
4-core laptop (6 workers). Still open: P4 misses the plan's quality bar
(§8) with either design, so a longer acquisition for P4 is the next step
to pre-register.

## 9. Files

| Part | V1 | V2 |
|---|---|---|
| Catalog and filtering | [`ctle_cascade.py`](../../src/serdes_sim/ctle_cascade.py) | [`ctle_cascade_v2.py`](../../src/serdes_sim/ctle_cascade_v2.py) |
| Evaluator and coarse-to-fine | [`ctle_benchmark.py`](../../src/serdes_sim/ctle_benchmark.py) | [`ctle_benchmark_v2.py`](../../src/serdes_sim/ctle_benchmark_v2.py) |
| Scenarios and runs | [`ctle_dataset.py`](../../src/serdes_sim/ctle_dataset.py) | [`ctle_v2_diagnostic.py`](../../src/serdes_sim/ctle_v2_diagnostic.py), [`ctle_v2b_diagnostic.py`](../../src/serdes_sim/ctle_v2b_diagnostic.py) |
| Analysis | — | [`ctle_v2_analysis.py`](../../src/serdes_sim/ctle_v2_analysis.py), [`ctle_v2_range_probe.py`](../../src/serdes_sim/ctle_v2_range_probe.py), [`ctle_v2b_analysis.py`](../../src/serdes_sim/ctle_v2b_analysis.py) |
| Physics selector | — | [`ctle_physics_v2.py`](../../src/serdes_sim/ctle_physics_v2.py) |
| Stage 2 labels and test | — | [`ctle_v2_validation_labels.py`](../../src/serdes_sim/ctle_v2_validation_labels.py), [`ctle_v2_selector.py`](../../src/serdes_sim/ctle_v2_selector.py), with [`ctle_v2_checkpoint.py`](../../src/serdes_sim/ctle_v2_checkpoint.py) for long runs |
| Stage 3 fast evaluator and test | — | [`ctle_fast_v2.py`](../../src/serdes_sim/ctle_fast_v2.py), [`ctle_v2_fast_diagnostic.py`](../../src/serdes_sim/ctle_v2_fast_diagnostic.py) |
| Model training | [`ctle_ranker.py`](../../src/serdes_sim/ctle_ranker.py) | Stage 5 |
| Policy and test | [`ctle_test_eval.py`](../../src/serdes_sim/ctle_test_eval.py) | Stages 6 and 7 |

Documents, all in this folder:

- [ML_EQUALIZER_V2_PLAN.md](ML_EQUALIZER_V2_PLAN.md): the plan, gates and pass bar.
- [ML_EQUALIZER_BENCHMARK_3STAGE_V2.md](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md): the exact V2 model.
- [ML_EQUALIZER_COMMANDS.md](ML_EQUALIZER_COMMANDS.md): every run command.
- [ML_EQUALIZER_V1_AUDIT.md](ML_EQUALIZER_V1_AUDIT.md): what V1 got right and wrong.
- [PAM4_SERDES_REFERENCE_NOTES.md](PAM4_SERDES_REFERENCE_NOTES.md): the reference PDFs in short.

Saved results, under `data/ml_equalizer/` on the machine that ran them (the
`data/` folder is not in the repository):

| Run | Folder |
|---|---|
| V1 Phase 5 model choice and validation | `phase5-v1` (`model_selection.json`) |
| V1 Phase 5 test | `phase5-test-v1` (`test_report.json`) |
| V2 Stage 1a | `v2-stage1a-diagnostic` |
| V2 range probe | `v2-catalog-range-probe` |
| V2 Stage 1b | `v2-stage1b-diagnostic` |
| V2 Stage 2 labels | `v2-stage2-labels` |
| V2 Stage 2 selector | `v2-stage2-selector` |
