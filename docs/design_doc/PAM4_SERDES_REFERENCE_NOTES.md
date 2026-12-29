# PAM4 SerDes reference notes

A plain-language summary of the reference documents in `docs/design_doc/`,
kept as background for the serdes-simulator and its ML-equalizer work.

- Every number below comes from one of the six documents, and its source is
  named. Where a statement is general practice rather than from a document,
  it says so.
- The diagrams are Mermaid. They render on GitHub, and in VS Code with a
  Mermaid preview extension.
- How these references change the ML plan is in
  [ML_EQUALIZER_V2_PLAN.md](ML_EQUALIZER_V2_PLAN.md) (§3.6–3.7, §5, §7).
- The PDFs are third-party documents kept only in local copies of
  `docs/design_doc/`; they are not committed, so the PDF links below work
  only there. The Liu paper is open access at
  https://doi.org/10.1186/s13634-023-01033-y.

## 1. The documents at a glance

| Short name | Document | Type | Read it for |
|---|---|---|---|
| **Liu** | X. Liu et al., "A PAM4 transceiver design scheme with threshold adaptive and tap adaptive", EURASIP J. Adv. Signal Process. 2023:70 ([pdf](s13634-023-01033-y.pdf)) | Research paper, 112 Gb/s, MATLAB/Simulink model | The roles of the three CTLE stages; a half-rate 4-tap DFE; sign-sign LMS adaptation of DFE taps and slicer thresholds; bang-bang CDR |
| **Aggarwal** | M. Aggarwal, "Low power analog front end design for 112 Gbps PAM-4 SERDES receiver", MASc thesis, University of Toronto, 2020 ([pdf](Aggarwal_Mayank_202011_MAS_thesis.pdf)) | Circuit thesis, 16 nm FinFET, inverter-based CTLE | Why a mid-band "long-tail" CTLE stage is needed; a CTLE model with real pole and zero values; noise, PVT corners, trim knobs |
| **Tektronix** | Tektronix application note 55W-60273-1, "PAM4 Signaling in High Speed Serial Technology: Test, Analysis, and Debug" ([pdf](55W_60273_1_HR_Letter.pdf)) | Test and measurement guide | PAM4 measurements (RLM, EH6, EW6, VEC); how to stress a receiver; the IL(f) channel formula; COM |
| **Zhang** | H. Zhang, B. Jiao, Y. Liao, G. Zhang (Xilinx), "PAM4 Signaling for 56G Serial Link Applications: A Tutorial", DesignCon ([pdf](slides-pam4signalingfor56gserial-zhang-designcon.pdf)) | Tutorial slides | The whole picture: standards, impairments, CDR types, analog versus ADC receivers, adaptation, precoding, FEC, COM, test patterns |
| **Zhou** | X. Zhou (Huawei), "Think PAM4 SerDes", Asian IBIS Summit 2017 ([pdf](zhou.pdf)) | Short slide deck | Intuition for CTLE, FFE and DFE: how many FFE taps, where an FFE fails, what one DFE tap buys |
| **CMIS** | OIF-CMIS 5.3, §7.1.4 ([pdf](OIF-CMIS-05.3.pdf)) | Specification | The SNR and LTP monitor definitions that the simulator reports |

## 2. The big picture: a PAM4 link

```mermaid
flowchart LR
    subgraph TX["Transmitter"]
        direction LR
        B["Bits"] --> M["Gray map<br/>2 bits per symbol"] --> TF["TX FFE<br/>3 taps"] --> DR["Driver"]
    end
    subgraph CH["Channel"]
        L["Loss, reflections,<br/>crosstalk"]
    end
    subgraph RX["Receiver"]
        direction LR
        T["Termination"] --> C["CTLE<br/>3 stages"] --> G["VGA / AGC"] --> S["Sampler<br/>or ADC"] --> E["FFE and/or DFE"] --> SL["Slicer"] --> F["FEC decoder"]
        CDR["Clock recovery<br/>CDR"] -.-> S
    end
    DR --> L --> T
```

| Block | Job in one line |
|---|---|
| Gray map | Turns each pair of bits into one of four levels, so a wrong decision between neighbors costs one bit |
| TX FFE | Pre-distorts the signal at the transmitter (de-emphasis) to offset channel loss |
| Channel | Package, board traces, vias, connectors, cable. Low-pass, so symbols smear into each other (ISI) |
| Termination | Matches the line impedance; can add some passive equalization (Aggarwal) |
| CTLE | Analog high-pass filter that boosts what the channel attenuated, and boosts noise and crosstalk by the same amount |
| VGA / AGC | Sets the signal amplitude for the sampler or ADC |
| Sampler or ADC | Takes one sample per symbol, at the time the CDR chooses |
| FFE / DFE | Removes the remaining ISI: FFE linearly, DFE by subtracting the effect of past decisions |
| Slicer | Decides which of the four levels was sent |
| FEC | Corrects the remaining errors. PAM4 links are designed to have raw errors |

## 3. PAM4 basics

- **Four levels, two bits per symbol.** Levels are often written −3, −1, +1,
  +3, with Gray coding so that adjacent levels differ by one bit (Zhang).
- **Half the bandwidth of NRZ.** For the same bit rate, PAM4 runs at half the
  symbol rate, so its Nyquist frequency is halved. 112 Gb/s PAM4 is 56 GBd,
  with Nyquist at 28 GHz (Liu, Aggarwal).
- **Three small eyes.** Each eye is one third of the NRZ eye height, a 9.5 dB
  SNR penalty, and more than 11 dB in practice once nonlinearity is counted
  (Zhang). The worst of the three eyes sets the margin.
- **Narrower eyes in time.** The eye width is only about 1/2 to 2/3 UI,
  because transitions between distant levels take longer (Zhang).
- **Less tolerant of ISI.** Without equalization, an NRZ eye starts to close
  at about 10 dB of channel loss and a PAM4 eye at about 4.5 dB (Zhang, rule of
  thumb).
- **Raw errors are expected.** PAM4 links run at raw BER of about 1e-6 to
  3e-4 and rely on FEC, usually the "KP4" Reed–Solomon code RS(544, 514)
  (Zhang, Tektronix).
- **When PAM4 beats NRZ:** on channels whose loss rises sharply between the
  PAM4 and NRZ Nyquist frequencies, for example with a deep suck-out (Zhang).

## 4. What degrades the signal

```mermaid
flowchart TB
    I["What closes a PAM4 eye"] --> D["Deterministic<br/>repeatable, can be equalized"]
    I --> U["Interference<br/>bounded, but not correlated with our data"]
    I --> R["Random<br/>can only be filtered or tolerated"]
    D --> D1["ISI from loss<br/>skin effect and dielectric"]
    D --> D2["Reflections<br/>impedance mismatches"]
    D --> D3["Nonlinearity<br/>level mismatch, compression"]
    D --> D4["Skew and<br/>mode conversion"]
    U --> U1["Crosstalk<br/>NEXT and FEXT"]
    U --> U2["Sinusoidal jitter SJ"]
    R --> R1["Thermal noise<br/>TX and RX"]
    R --> R2["Random jitter RJ"]
```

| Impairment | What it is | Why PAM4 cares | What helps | Source |
|---|---|---|---|---|
| Insertion loss | Skin effect (rises with √f) and dielectric loss (rises with f) attenuate high frequencies. The gentle skin-effect slope at low frequencies leaves a **long ISI tail** | Eye closes at about 4.5 dB of loss without equalization | CTLE, FFE, DFE; a mid-band CTLE stage for the long tail | Aggarwal §3.3.3.1; Zhang |
| Reflections | Echoes from impedance mismatches; seen as ripple in the loss curve (ILD, insertion-loss deviation) and as notches | Up to 3× worse than in NRZ; can hurt more than loss | DFE within its span. An FFE cannot fill a resonant notch | Zhang; Zhou p. 17 |
| Crosstalk | Coupling from neighboring lanes: NEXT (near end) and FEXT (far end). Measured as PSXT, ICR or ICN | About 3× worse than in NRZ. Peak-to-peak matters, up to 11× rms with more than 3 aggressors | A DFE does not amplify it; CTLE peaking does | Zhang; Tektronix §3.2 |
| Thermal noise | Random noise from transistors and resistors | Smaller eyes, so less noise margin | Less peaking; lower-noise front end | Aggarwal §4.3 |
| Jitter | Timing noise: random (RJ), sinusoidal (SJ), even-odd (EOJ), MSB/LSB skew | Narrow PAM4 eyes leave little timing margin | A CDR that tracks low-frequency jitter | Tektronix §6.3; Zhang |
| Nonlinearity | Unequal level spacing (RLM below 1), amplifier compression | Shrinks one eye more than the others. A DFE assumes a linear system | Separate threshold adaptation per eye | Zhang; Tektronix §4.6.1 |
| Skew and mode conversion | P and N wires of a pair arrive at different times, so part of the signal becomes common-mode | 15 ps of skew raised SDC21 by more than 30 dB in one example | Layout | Zhang |

## 5. Equalization: who fixes what

The easiest way to see equalization is the **pulse response**: what the
receiver sees when one symbol is sent. Every part of it that is not the main
cursor is ISI.

```mermaid
flowchart LR
    P["Pulse response<br/>of one symbol"] --> PRE["Pre-cursors<br/>before the main sample"]
    P --> POST["Early post-cursors<br/>about 1 to 10 UI after"]
    P --> TAIL["Long tail<br/>tens of UI after"]
    PRE --> X1["TX FFE pre-tap,<br/>RX FFE pre-taps, CTLE"]
    POST --> X2["DFE taps,<br/>RX FFE post-taps,<br/>CTLE HF stage"]
    TAIL --> X3["CTLE mid-band stage,<br/>or an IIR DFE"]
```

| | TX FFE | CTLE | RX FFE | DFE |
|---|---|---|---|---|
| Where | Transmitter | Receiver, analog, before sampling | Receiver: analog, or digital after an ADC | Receiver, after the slicer decision |
| Linear? | Yes | Yes | Yes | No: uses past decisions |
| Pre-cursor ISI | Yes | Partly | Yes | No |
| Post-cursor ISI | Yes | Yes | Yes, within its taps | Yes, within its taps |
| Long tail (tens of UI) | No | Yes, with a mid-band stage | Only with dozens of taps | Only with many taps or an IIR DFE |
| Boosts noise and crosstalk? | Boosts crosstalk coupled at the receiver side | Yes | Yes | No |
| Main limits | Few taps; reduces launch amplitude | Fixed shape per setting; settings are chosen by search | Noise enhancement; cannot fill notches | Error propagation; timing loop is hard at high speed |

**Rules of thumb from the documents**

- "(FFE XOR CTLE) OR DFE": most PAM4 systems use TX FFE or CTLE, plus a DFE
  (Tektronix §3.2).
- More than 3 TX FFE taps shows little benefit (Tektronix §3.2).
- FFE length must match the ISI span. On a 26 dB channel with ISI beyond 20
  UI, FFEs with 1/1, 5/3 and 10/10 pre/post taps give bad, better and best
  eyes (Zhou p. 15).
- An FFE cannot recover a resonant channel, its "dead zone" (Zhou p. 17).
- Adding one DFE tap raised the equalized main cursor by about 50% (Zhou
  p. 16–18).
- Replacing the mid-band CTLE stage would take "a multi-dozen-tap DFE/FFE"
  (Aggarwal §3.3.3.1).

## 6. The three-stage CTLE

### 6.1 Why three stages

The channel loss curve has two different shapes. Near Nyquist it falls
steeply. At low and mid frequencies it falls gently, because skin-effect loss
grows only as √f. One peaking stage has a fixed +20 dB/decade slope, so it
cannot match both shapes. A second stage matches the gentle part and removes
the long ISI tail (Aggarwal §3.3.3.1). Each stage has its own frequency band
and its own setting.

```mermaid
flowchart LR
    IN["From the channel"] --> S1["Stage 1: HF peaking<br/>boosts near Nyquist<br/>fixes early post-cursors"]
    S1 --> S2["Stage 2: mid-band<br/>matches the gentle skin-effect slope<br/>removes the long ISI tail"]
    S2 --> S3["Stage 3: low-frequency stage or buffer<br/>sets low-frequency gain, drives the load"]
    S3 --> OUT["To VGA and sampler"]
```

### 6.2 Two published designs

| | Liu (112 Gb/s, 56 GBd) | Aggarwal (112 Gb/s, 56 GBd) |
|---|---|---|
| Stage 1 | HF: boosts near Nyquist. DC gain −20 dB, peak gain up to 17 dB | HF boost: zero 3 GHz, pole 28 GHz, plus an inductor zero at 28 GHz |
| Stage 2 | MF: removes the long ISI tail. DC gain −6 dB, peak gain 0 dB, peak at a constant 10 GHz | MF boost, the "long-tail ISI equalizer": zero 150 MHz, pole 200 MHz |
| Stage 3 | LF: constant DC gain 0 dB | Buffer stage driving a 100 fF load |
| Other | Each stage also limited by parasitics | Parasitic pole at 42 GHz in each stage; overall DC gain −10 dB |
| Followed by | VGA, saturating amplifier, 4-tap DFE | Output buffer (the thesis covers the AFE only) |

Aggarwal's model is

> A(s) = k · (1 + s/ω_z,hf)/(1 + s/ω_p,hf) · (1 + s/ω_z,mf)/(1 + s/ω_p,mf) · 1/(1 + s/ω_p,par)³ (Eq. 3.16, Table 3.1)

On the thesis's long-reach channel (30 dB loss at 28 GHz), adding the mid-band
stage opened the center eye from 26 to 60 mVpp and from 42% to 57% UI (Figs.
3.22–3.23).

### 6.3 Practical details from the thesis

- **Noise.** The front end adds 2 mV rms at its output, 1.4 mV rms referred to
  the input (integrated to 50 GHz). Most comes from the HF-stage transistors
  and from high frequencies (§4.3).
- **PVT.** Five corners: TT 0.8 V / 80 °C, FF 0.84 V / 0 °C, SS 0.76 V /
  125 °C, SF and FS. The nominal trim setting is not optimal at other corners.
  The weak corner shows more long-tail ISI and the strong corner more ringing;
  above 10–15 GHz the process limits bandwidth (Table 4.1, Figs. 4.14–4.17).
- **Trims.** Each knob has 3–5 bits, for example 5 bits for the HF zero, and
  separate trims for the MF zero, gains, loads and bias (Table 5.1).

### 6.4 Comparison with this repository

Frequencies in cycles/UI (frequency divided by symbol rate) make designs at
different rates comparable. At 56 GBd, Nyquist is 0.5 cycles/UI.

| Stage example | Frequency | cycles/UI at 56 GBd |
|---|---|---|
| Aggarwal HF zero / pole | 3 GHz / 28 GHz | 0.054 / 0.5 |
| Liu MF peak | 10 GHz | 0.18 |
| Aggarwal MF zero / pole | 150 MHz / 200 MHz | 0.0027 / 0.0036 |
| This repository, all three stages | — | zeros 0.07–0.42 |

All three stages of the repository's catalog sit in the HF and mid-band
range, so none of them is a long-tail stage. A probe in the V2 plan (§3.7)
added a low-frequency shelf and gained 0.3–4.8 dB of SNR, most with short
equalizers.

## 7. FFE and DFE in more detail

### 7.1 FFE (feed-forward equalizer)

- A FIR filter: output = Σ tapₖ · input(n − k). Taps before the main tap
  cancel pre-cursors, taps after it cancel post-cursors.
- Example 4-tap FFE: [−1/12, 2/3, −1/6, 1/12]. A 2-tap FFE [0.65, −0.35] gives
  10.4 dB of gain at Nyquist relative to DC (Zhou pp. 8–9).
- Taps are adapted by zero-forcing or LMS (Zhou p. 12). In an ADC receiver
  the FFE is digital (Zhou p. 14).
- TX FFE example for a 10 dB link: {−0.1, 0.675, −0.225}. With PAM4, a 3-tap
  TX FIR produces 4³ = 64 output levels (Zhang).

### 7.2 DFE (decision feedback equalizer)

```mermaid
flowchart LR
    X["Sample after<br/>CTLE and FFE"] --> SUM(("subtract"))
    SUM --> SL["Slicer<br/>decides −3, −1, +1 or +3"]
    SL --> DEC["Decision"]
    DEC --> FB["Feedback filter<br/>b1·d(n−1) + … + bN·d(n−N)"]
    FB --> SUM
```

- It subtracts the ISI that past symbols left on the current sample. It
  cancels post-cursors without amplifying noise or crosstalk (Liu, Tektronix).
- **Error propagation.** A wrong decision feeds back wrong ISI and can cause
  a burst of errors. 1/(1+D) precoding limits bursts: in Zhang's 1-tap example
  the longest error run fell from 11 symbols to 2.
- **Speed.** The first tap's feedback must settle within one UI. Unrolling
  avoids this by computing all possible outcomes ahead: 4ⁿ comparator sets for
  n unrolled taps, doubled for half-rate clocking (Zhang).
- **Long tails.** An IIR DFE cancels many post-cursors cheaply. A mid-band CTLE
  can also do it, but it amplifies noise and crosstalk (Zhang).

## 8. Receiver architectures

```mermaid
flowchart TB
    subgraph AN["Analog or mixed-signal receiver, for example Liu"]
        direction LR
        A1["3-stage CTLE"] --> A2["VGA and<br/>saturating amp"] --> A3["DFE summer<br/>4 taps, half rate"] --> A4["Comparators:<br/>3 data + 4 auxiliary"]
        A4 -.->|past decisions| A3
        A5["Edge comparators and<br/>bang-bang CDR"] -.-> A4
    end
    subgraph DG["ADC and DSP receiver, the type this repository simulates"]
        direction LR
        D1["CTLE"] --> D2["AGC"] --> D3["ADC<br/>one sample per UI"] --> D4["DSP FFE,<br/>plus DFE or MLSE"] --> D5["Slicer"]
        D6["Baud-rate CDR,<br/>for example Mueller–Müller"] -.-> D3
    end
```

| | Analog / mixed-signal | ADC + DSP |
|---|---|---|
| Strength | Lower power; decades of NRZ design experience | Flexible, more powerful algorithms (long FFE, MLSE) |
| Weakness | Each block needs fine tuning as margins shrink | Complexity and power |
| What it can observe | Comparator outputs, edge samples, eye monitor | One sample per symbol: a "sampled eye" only |
| Trend | — | PAM4 is pushing receivers toward ADC + DSP (Zhou p. 20) |

## 9. Clock and data recovery (CDR)

The CDR decides when to sample. Two families appear in the documents (Zhang,
Liu):

- **2× oversampled bang-bang.** Extra "edge" comparators sample halfway
  between symbols. Each edge says only early or late. For PAM4, using only the
  cleanest transitions sharpens the timing at the cost of fewer updates. PAM4
  has transitions on 75% of symbols, against 50% for NRZ.
- **Baud-rate.** One sample per symbol. Mueller–Müller (MM) adjusts the phase
  until the pulse is symmetric around the main cursor, h(−1) = h(+1). A
  sign-sign MMSE version minimizes the error instead.

```mermaid
flowchart TD
    A["From baud-rate samples, estimate<br/>the pulse one UI before and after<br/>the main cursor: h(−1) and h(+1)"] --> Q{"Which is larger?"}
    Q -->|"h(+1) larger"| EA["Sampling too early:<br/>move the clock later"]
    Q -->|"h(−1) larger"| LA["Sampling too late:<br/>move the clock earlier"]
    Q -->|equal| K["Locked"]
```

A baud-rate CDR does not guarantee sampling near the center of the eye
(Zhang). In this project, the sampling-phase rule alone can change which CTLE
setting looks best (V2 plan §3.2).

## 10. Adaptation

**What gets adapted:** VGA gain, CTLE setting, FFE taps, DFE taps, slicer
thresholds and CDR phase. Adaptation replaces manual searches, which are
impossible for complex equalizers, and tracks temperature drift (Zhang).

```mermaid
flowchart LR
    Y["Equalized sample y"] --> DS["Data comparators<br/>pick the symbol d"]
    Y --> AX["Auxiliary comparator<br/>is y above or below<br/>the expected level of d?"]
    AX --> ER["sign of error"]
    DS --> UP["Sign-sign LMS<br/>tap: step by sign(error) · sign(past symbol)<br/>level: step by sign(error)"]
    ER --> UP
    UP -.->|new taps and levels| Y
```

- **Liu's scheme.** Three data comparators decide the symbol. Four auxiliary
  comparators (AHP, ALP, AHN, ALN) sit at the expected signal levels and give
  the error sign. Sign-sign LMS adapts the DFE taps and the levels together.
- **Slicer names (Zhang).** Data latches DH, DZ, DL; error latches EHP, ELP,
  ELN, EHN; crossing latches CH, CZ, CL. With a linear signal DH = 2·ELP and
  EHP = 3·ELP, but real signals are not linear, so adapt each one separately.
- **A typical link-up order** (general practice, and designs differ; the
  equalizer loops often run together):

```mermaid
flowchart LR
    A["Signal detect"] --> B["Gain: VGA / AGC"] --> C["CTLE setting"] --> D["CDR lock"] --> E["FFE and DFE taps"] --> F["Slicer thresholds"] --> G["Data mode,<br/>keep tracking"]
```

The CTLE step is usually a search over discrete codes with a measurement at
each code. This is the acquisition time the ML project tries to shorten.

## 11. Measuring link quality

- **CMIS SNR** (electrical lane). For each of the three eyes,
  SNRᵢ = ½ · (μᵢ₊₁ − μᵢ)² / (σᵢ₊₁² + σᵢ²), where μ and σ are the mean and
  standard deviation of the two neighboring levels. Reported SNR (dB) =
  10·log10(min SNRᵢ). The optical-lane form is (μᵢ₊₁ − μᵢ)/(σᵢ₊₁ + σᵢ). Accuracy
  ±3 dB; registers use 1/256 dB units (CMIS §7.1.4).
- **CMIS LTP.** LTPᵢ = (Pᵢ₊₁ + Pᵢ)/(2·Vᵢ): the average height of two
  neighboring histogram peaks over the lowest valley between them; reported as
  10·log10(min LTPᵢ) (CMIS §7.1.4.2).
- **EH6 and EW6.** Eye height and width at the BER = 1e-6 contour, taken on
  the worst eye. **VEC** is the vertical eye closure in dB (Zhang, Tektronix).
- **SER and BER.** With Gray coding, a symbol error usually costs one bit, so
  BER ≈ SER/2. ADC receivers often estimate BER from the MSE (Zhang).
- **COM (channel operating margin).** An SNR-like figure in dB: signal
  amplitude over the combined noise from ISI, crosstalk, jitter and noise. It
  is computed from channel S-parameters with reference TX FFE, CTLE and DFE
  models, searching for the best equalizer settings. COM does not model CDR
  timing (Zhang). The stress tests use channels with COM just under 3 dB
  (Tektronix §6.4).

## 12. Stress testing: making hard but realistic cases

The Tektronix note describes how to build a stressed signal that tests a
receiver at its limit. The same recipe gives the simulator varied and
realistic training data.

### 12.1 Channel shape formula

IL(f) = a0 + a1·√f + a2·f + a3·f² + a4·f³ (dB). Standards set ranges for each
coefficient instead of one loss number, so many channel shapes share the same
loss at Nyquist (Tektronix §6.4, Table 6).

### 12.2 Two interference tests

| | Test 1 | Test 2 |
|---|---|---|
| Idea | Low loss, high crosstalk | High loss, low crosstalk |
| Loss at Nyquist, 100GBASE-KP4 (13.6 GBd) | 14.4 dB | 33 dB |
| Loss at Nyquist, 19–29 GBd | 10 dB | 20 dB |
| Common settings | 800 mV swing, RLM 0.92, TX SNR 31 dB in COM, 4th-order Bessel–Thomson reference filter | Same |
| Calibration | Reduce swing until COM is just under 3 dB | Same |

Because both tests are held at the same COM, the low-loss test needs more
crosstalk. A reasonable ICN is about 3 mV, with about 1.3 mV rms NEXT and
3.5 mV rms FEXT (Tektronix §4.5.2, §6.4).

### 12.3 Jitter and noise tolerance

Apply ISI, bounded jitter (SJ or crosstalk), random jitter (RJ), and reduce
the swing until EH6 and EW6 just meet their targets (example: 50 mV and
0.25 UI), with VEC near 5.5 dB (Tektronix §6.3.3).

```mermaid
flowchart TD
    S1["Step 1: Pick the channel IL(f)<br/>Test 1 or Test 2"] --> S2["Step 2: Add crosstalk aggressors<br/>NEXT and FEXT, not synchronized<br/>with the victim"]
    S2 --> S3["Step 3: Add jitter<br/>bounded SJ and random RJ"]
    S3 --> S4["Step 4: Set worst-case level mismatch<br/>RLM = 0.92"]
    S4 --> S5["Step 5: Reduce the swing until the target<br/>is just met: COM just under 3 dB,<br/>or the EH6 and EW6 targets"]
    S5 --> S6["Step 6: Calibrate with QPRBS13,<br/>test with QPRBS31"]
    S6 --> Q{"BER below 1e-6 or 1e-5<br/>before FEC?"}
    Q -->|yes| PASS["Pass"]
    Q -->|no| FAIL["Fail"]
```

### 12.4 Test patterns

| Pattern | Length | Use |
|---|---|---|
| QPRBS13 | 8191 symbols per cycle | Calibration; spectrally rich and short enough for accurate eye measurements (Tektronix, Zhang) |
| QPRBS31 | Very long | Receiver tests; exercises far more ISI combinations (Tektronix §6.1) |
| PRQS10 | About 1M symbols | A PAM4-native pseudo-random pattern (Zhang) |
| JP03A / JP03B | Short repeating {0, 3} patterns | Transmitter jitter: RJ, PJ, even-odd jitter (Zhang) |
| Linearity pattern | 160 symbols | Transmitter level mismatch, RLM (Zhang) |

### 12.5 From stress recipe to simulator dataset

| Tektronix knob | Simulator knob (V2 plan §7) |
|---|---|
| IL(f) coefficient ranges | Channel family with independent √f, f and f³ shares |
| Test 1 / Test 2 | Two test-only stress families |
| Unsynchronized NEXT and FEXT, ICN | Aggressors through the victim CTLE, own patterns and phases |
| RJ, SJ | Random sampling-time offsets; SJ later, with a CDR loop |
| RLM 0.92 | TX level mismatch 0.92–1.0 |
| Reduce swing until the target is met | "Calibrated stress": raise noise until the reference receiver just meets a target SNR |
| QPRBS13 / QPRBS31 | Reference bursts from QPRBS13; labels and verification on long data |

## 13. Key numbers

| Quantity | Value | Source |
|---|---|---|
| 112 Gb/s PAM4 symbol rate, Nyquist | 56 GBd, 28 GHz | Liu, Aggarwal |
| 400GbE lane (802.3bs CDAUI-8) | 53.125 Gb/s = 50 × 257/256 × 544/514 | Zhang |
| CEI-56G-PAM4 reach classes | VSR up to 10 dB, raw BER below 1e-6; MR up to 21 dB, below 1e-6; LR up to 31 dB, below 3e-4 | Zhang |
| 100GBASE-KP4 | 4 × 13.6 GBd PAM4, 33 dB | Zhang, Tektronix |
| KP4 FEC | RS(544, 514), corrects up to 15 ten-bit symbols per codeword, about 7–8 dB coding gain | Zhang |
| PAM4 SNR penalty against NRZ | 9.5 dB, more than 11 dB in practice | Zhang |
| Eye starts to close without equalization | NRZ at about 10 dB loss, PAM4 at about 4.5 dB | Zhang |
| RLM limits | ≥ 0.95 for CEI MR and LR; 0.92 worst case for KP4 | Zhang, Tektronix |
| Crosstalk peak-to-peak over rms | Up to 11 with more than 3 aggressors | Zhang |
| One DFE tap | About +50% main cursor | Zhou |
| Front-end noise (thesis AFE) | 1.4 mV rms input-referred, 2 mV rms output | Aggarwal |
| Receiver BER requirement | 1e-6 or 1e-5 before FEC | Tektronix |

## 14. How the references map to this repository

| Concept | Module in `src/serdes_sim/` | Status |
|---|---|---|
| Gray PAM4 mapping | `signal.py` | Implemented |
| PRBS patterns | `prbs.py` | Binary LFSR PRBS; the standard QPRBS13/31 constructions are not implemented |
| TX FFE | `tx.py` (`three_tap_tx`) | Implemented; used by `datasets.py`, not by the CTLE benchmark |
| Lossy channel | `channel.py` | √f plus f loss, minimum phase. Simpler than the IL(f) formula |
| Measured channels | `touchstone.py` | Reads .sNp S-parameters into an impulse response |
| Reflections | `channel.py` (`add_delayed_echo`) | Integer-UI echo only |
| Crosstalk | `link.py`, `ctle_benchmark.py` | Added after the CTLE, so it does not depend on the CTLE (audit A1) |
| CTLE | `ctle.py`, `ctle_cascade.py` | 3 stages, 125 settings; no long-tail stage (§6.4) |
| FFE and DFE | `equalizers.py`, `adapt.py` (`lms_ffe_dfe`, `ls_ffe_dfe`) | Implemented; the DFE is not used in the ML benchmark |
| MLSE | `mlse.py`, `hybrid.py` | Implemented |
| Slicer thresholds, level estimates | `slicer.py` | Implemented |
| Worst-case eye (peak distortion) | `pda.py` | Implemented |
| CMIS SNR and LTP | `eye.py` | Implemented; LTP deviates from CMIS (audit A6) |
| KP4 FEC | `fec.py` | RS(544, 514) implemented |
| CDR | — | Not modeled; the sampling phase comes from a peak rule (audit A2) |
| Jitter, RLM, precoding, COM | — | Not modeled |

## 15. How the references feed the ML-equalizer plan

```mermaid
flowchart LR
    R1["Liu, Aggarwal<br/>3-stage CTLE roles"] --> V1["Add a long-tail<br/>CTLE stage"]
    R2["Liu, Zhou, Zhang<br/>CTLE + DFE receivers"] --> V2["Add DFE<br/>profile P4"]
    R3["Tektronix<br/>receiver stress tests"] --> V3["Stress-matrix<br/>dataset"]
    R4["Zhang, Tektronix<br/>COM"] --> V4["Physics selector:<br/>COM computed online"]
    R5["Zhang, Liu<br/>CDR types"] --> V5["CDR proxies and<br/>half-UI sample availability"]
    R6["Aggarwal<br/>noise, PVT, trims"] --> V6["Noise anchors, PVT corners,<br/>larger catalogs"]
```

## 16. Glossary

| Term | Meaning |
|---|---|
| AFE | Analog front end: termination, CTLE, gain stages |
| AGC / VGA | Automatic gain control / variable-gain amplifier |
| Bang-bang CDR | Timing loop that uses only early/late signs from edge samples |
| Baud, GBd | Symbols per second. PAM4 carries 2 bits per symbol |
| COM | Channel operating margin: an SNR-like pass/fail figure for a channel |
| CTLE | Continuous-time linear equalizer: an analog peaking filter |
| Cursor | One sample of the pulse response: main, pre (before) or post (after) |
| DFE | Decision feedback equalizer |
| EH6 / EW6 | Eye height / width at BER 1e-6 |
| FEXT / NEXT | Far-end / near-end crosstalk |
| FFE | Feed-forward equalizer: a FIR filter at TX or RX |
| ICN | Integrated crosstalk noise: one rms number for all aggressors |
| ICR | Insertion-loss-to-crosstalk ratio |
| ILD | Insertion-loss deviation: ripple from reflections |
| IL(f) | Insertion loss versus frequency |
| ISI | Inter-symbol interference: energy from one symbol landing on others |
| LTP | Level transition parameter (CMIS histogram metric) |
| MLSE | Maximum-likelihood sequence estimation |
| MM CDR | Mueller–Müller baud-rate timing recovery |
| Nyquist frequency | Half the symbol rate; 0.5 cycles/UI |
| PSXT | Power sum of crosstalk |
| PVT | Process, voltage, temperature corners |
| QPRBS13 / 31 | PAM4 pseudo-random test patterns |
| RJ / SJ | Random / sinusoidal jitter |
| RLM | Ratio of level mismatch: 1.0 means equally spaced levels |
| SS-LMS | Sign-sign least mean squares adaptation |
| UBHPJ / UUGJ | Uncorrelated bounded high-probability jitter (SJ, crosstalk) / uncorrelated unbounded Gaussian jitter (RJ) |
| UI | Unit interval: one symbol period |
| VEC | Vertical eye closure, in dB |

## 17. Where to look in each document

- **Liu.** §2.2 the DFE with data, auxiliary and edge samplers; §2.3 the
  receiver and the three CTLE stages; the simulation section with the CTLE
  curves (Fig. 13) and threshold convergence (Fig. 14).
- **Aggarwal.** §3.3.3.1 why the mid-band stage is needed (Table 3.1, Figs.
  3.17–3.23); §4.3 thermal noise; Table 4.1 and Figs. 4.14–4.17 PVT; Table 5.1
  trim knobs.
- **Tektronix.** §3.1 FEC and Gray coding; §3.2 equalization; §3.3 test
  signals; §4 transmitter tests (RLM, VEC, ICN); §6.1 test patterns; §6.3
  jitter and noise tolerance; §6.4 interference and crosstalk tolerance (Table
  6, Fig. 18).
- **Zhang.** Slides on reflections and crosstalk, PAM4 impairments, CDR types
  (bang-bang, MMSE, Mueller–Müller), analog versus ADC receivers, DFE
  unrolling and IIR DFE, adaptation, precoding, FEC, COM, test patterns and
  RLM.
- **Zhou.** pp. 5–7 CTLE; pp. 8–15 FFE and tap count; pp. 16–18 DFE; p. 20
  summary.
- **CMIS.** §7.1.4 SNR and LTP (pp. 100–101).
