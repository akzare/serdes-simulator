# Three-stage CTLE benchmark V2 (Stages 1a to 3, Stage 5 gate)

## Status and scope

This document defines two benchmark profiles of the
[V2 plan](ML_EQUALIZER_V2_PLAN.md), the Stage 2 physics selector that is
scored on them, the Stage 3 fast evaluator and the Stage 5 ML gate:

| Profile | Stage | Content |
|---|---|---|
| `ml-equalizer-3stage-sim-v2` | 1a | The receiver model below and the 625-candidate catalog |
| `ml-equalizer-3stage-sim-v2b` | 1b | Stage 1a plus the rest of the plan's section 5.1 and a 1,715-candidate catalog ([Stage 1b profile](#stage-1b-profile-ml-equalizer-3stage-sim-v2b)) |

Stage 2 adds no benchmark profile. Its selector picks a CTLE from a short
reference acquisition and is scored on Stage 1b labels
([Stage 2](#stage-2-physics-selector-v2-physics-selector-v1)). Its gate
passed on 2026-12-31 ([result](#result-2026-12-31)).

Stage 3 adds no benchmark profile either. Its fast evaluator measures one
candidate the way a receiver could: briefly, and with new noise each time
([Stage 3](#stage-3-fast-evaluator-v2-fast-evaluator-v1)). Its settings and
gate were fixed before any run (plan §9.1). On 2027-01-01 the gate failed:
the top-5 check passed, the fast search did not
([result](#result-2027-01-01)).

Stage 5 adds no benchmark profile. Its gate runs physics without the A/2
record (A, B and C only) against the stored labels, to see whether ML has
any room ([Stage 5](#stage-5-ml-gate-baud-rate-physics-v2-baud-rate-selector-v1)).
Its settings and gate were fixed before any run (plan §9.2). It has not run
yet.

Stage 1a changes the receiver model of
[benchmark V1](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md) where the
[V1 audit](ML_EQUALIZER_V1_AUDIT.md) found modeling gaps. Each stage has a
diagnostic that answers one question before any ML work: **does the CTLE
choice matter?** Every Stage 1b term has an "off" default, and with all of
them off the evaluator gives exactly the Stage 1a numbers.

V1 stays unchanged and reproducible. Its code (`ctle_benchmark.py`,
`ctle_cascade.py`) and its Phase 2–5 datasets and models are not touched. V2
lives in new modules:

| Module | Content |
|---|---|
| `serdes_sim.ctle_cascade_v2` | 625- and 1,715-candidate catalogs, shelf stage, AFE, PVT corners, frequency-domain filtering |
| `serdes_sim.ctle_benchmark_v2` | Receiver profiles, crosstalk, clock recovery, Stage 1b impairments, candidate evaluator, coarse-to-fine |
| `serdes_sim.ctle_v2_diagnostic` | Stage 1a diagnostic command |
| `serdes_sim.ctle_v2_analysis` | Analysis of a finished Stage 1a run |
| `serdes_sim.ctle_v2_range_probe` | Catalog-range probe (it led to the 1,715-candidate catalog) |
| `serdes_sim.ctle_v2b_diagnostic` | Stage 1b diagnostic command |
| `serdes_sim.ctle_v2b_analysis` | Analysis of a finished Stage 1b run (one folder, or the folders of a run split by profile) |
| `serdes_sim.ctle_physics_v2` | Stage 2 physics selector: reference acquisition, pulse and noise fits, figure of merit, oracle |
| `serdes_sim.ctle_v2_validation_labels` | Stage 2 validation labels: two more scenario families, measured with the Stage 1b benchmark |
| `serdes_sim.ctle_v2_selector` | Stage 2 diagnostic and gate: the selector against the labels |
| `serdes_sim.ctle_v2_checkpoint` | Checkpoints of the long Stage 2, 3 and 5 runs: one file per finished task, `--resume` |
| `serdes_sim.ctle_fast_v2` | Stage 3 fast evaluator: a short measurement with its own random streams, its symbol count, the fast search |
| `serdes_sim.ctle_v2_fast_diagnostic` | Stage 3 diagnostic and gate: fast choices against full-evaluator choices |
| `serdes_sim.ctle_physics_baud_v2` | Stage 5 baud-rate physics: the joint fit of A's half-UI samples, its priors, the selector without A/2 |
| `serdes_sim.ctle_v2_ml_gate` | Stage 5 ML gate: baud-rate physics against the labels |
| `serdes_sim.ctle_v2_baud_rate_probe` | Stage 5 probe: the gate's designs on new links, scored by the oracle |

Like V1, every block is a behavioral, linear model. None of it is a
transistor-level design, a device codebook or a CMIS compliance test.

## What changes from V1

| Item | V1 | V2 | Audit item |
|---|---|---|---|
| CTLE catalog | 3 stages, 125 tuples | V1 stages plus a low-frequency shelf: 625 tuples; shelf code 0 is exactly V1 | Long-tail stage missing |
| Front end | None; input noise white to 8 cycles/UI | 4th-order Bessel–Thomson AFE at 0.75 cycles/UI on signal, noise and crosstalk | A3 (noise aliasing) |
| Filtering | Signal: bilinear digital filters. Noise: analog responses | Both use the same analog responses, applied on an FFT grid | A7 |
| Noise | Input noise only | Input noise plus white noise after the CTLE (σ_post) | A3 (no post-CTLE noise) |
| Crosstalk | Added after the CTLE, the same for every candidate | NEXT and FEXT pass through the victim's shelf, CTLE and AFE | A1 |
| Timing | Each candidate sampled at its own peak (1/16 UI) | Mueller–Müller or bang-bang lock at 1/64 UI | A2 |
| Receiver | FFE 3+1+12 | Profiles P1–P4, including a 4-tap DFE | — |
| Pulse window | 4 + 40 UI | 4 + 200 UI, long enough for the shelf's tail | — |
| LTP | Smaller of the two peaks | CMIS average of the two peaks | A6 |

## Receiver and signal model

```text
PAM4 symbols -> one-UI rectangular pulse -> lossy channel (+ optional echo)
    -> + input noise (sigma_in) and NEXT/FEXT aggressors at the receiver input
    -> shelf -> low CTLE -> mid CTLE -> high CTLE -> AFE
    -> + noise after the CTLE (sigma_post) -> sampler at the locked phase
    -> FFE (+ DFE for P4) -> slicer
```

Units: time in UI, frequency in cycles/UI (Nyquist is 0.5), signal in PAM4
level units (levels −3, −1, +1, +3). The waveform is simulated at 16 samples
per UI; clock recovery works at 64 samples per UI.

### Shelf stage

```text
H_S(s) = g * (1 + s/wz) / (1 + s/wp),   g = 10**(-d/20),   wp = wz * 10**(d/20)
```

`s` is in rad/UI and `wz = 2*pi*fz`. The shelf has 0 dB gain at high
frequency and −d dB at DC, so it lowers the low-frequency part of the
response relative to the peaking band. That is how it acts on the long ISI
tail of skin-effect channels. Settings:

| Shelf code | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Depth d (dB) | 0 (off) | 1.5 | 3.0 | 4.5 | 6.0 |

The zero is at `fz = 0.008` cycles/UI (0.45 GHz at 56 GBd), in the range where
the V2 plan's probe found the best zero (section 3.7). Code 0 is exactly
`H_S = 1`.

### CTLE stages and AFE

The low, mid and high stages and their 5 settings each are unchanged from V1
(one zero, two poles, unity DC gain; see the V1 document). The AFE is a
4th-order Bessel–Thomson low-pass whose −3 dB point is at 0.75 cycles/UI
(42 GHz at 56 GBd). The full receiver response is

```text
H(f) = H_S(f) * H_L(f) * H_M(f) * H_H(f) * H_AFE(f)
```

It is evaluated analytically on the FFT grid (8,192 points, 512 UI) and
multiplied with the channel's spectrum. The Nyquist bin of the 16-sample grid
is set to zero; the AFE leaves almost no energy there. A band-limited
interpolation (zero-padding the spectrum) gives 64 samples per UI. The
response to one symbol is the impulse response convolved with a one-UI
rectangle.

### Channel

The V1 minimum-phase loss model, `exp(-(a*sqrt(f) + b*f))`, with loss given
at Nyquist and a skin-effect share. The impulse response is 4,096 samples
(256 UI) long. An optional V1 integer-UI echo is supported but not used by the
Stage 1a diagnostic.

### Noise

- **Input noise `sigma_in`:** white, per oversampled sample, over
  −8 ≤ f < 8 cycles/UI, added at the receiver input. It passes through the
  candidate's shelf, CTLE and AFE. After sampling once per UI its PSD is
  ```text
  S(f) = (sigma_in**2 / 16) * sum_m |H(f + m)|**2,   0 <= f <= 0.5
  ```
  As in V1, it is generated by filtering symbol-rate white noise with a
  256-tap minimum-phase FIR of this PSD (4,096-point grid).
- **Noise after the CTLE `sigma_post`:** white at the sampler, the same for
  every candidate (buffer, sampler and ADC noise).
- `input_noise_sigma(rms, ...)` converts a declared rms after the AFE into
  `sigma_in`: `sigma_in = rms / sqrt(mean(|H_AFE(f)|**2))` over the
  oversampled band (Parseval).

### Crosstalk

Two independent PAM4 aggressors with their own symbol streams:

| Aggressor | Coupling | Why |
|---|---|---|
| NEXT | High-pass `(j f/fc) / (1 + j f/fc)`, fc = 0.25 cycles/UI | Near-end coupling grows with frequency and does not cross the channel |
| FEXT | `(j f / 0.5)` times the victim channel | Far-end coupling travels along the line and is attenuated like the victim |

Each aggressor's level is its rms at the receiver input, after the AFE and
before the CTLE: `rms**2 = 5 * (1/R) * sum(p_R**2)`, where `p_R` is its
symbol response at R = 64 samples per UI and 5 is the mean of the squared
PAM4 levels. Both aggressors then pass through the victim's shelf, CTLE and
AFE, so stronger peaking passes more crosstalk. They are sampled 0.37 UI
after the victim's sampling instant (rounded to 1/64 UI), because their clocks
are not synchronized with the victim's. Each aggressor's symbol-spaced pulse
keeps 8 samples before its largest sample and 200 after.

## Finite CTLE catalog

A candidate is `(S_s, L_i, M_j, H_k)` with ID `ctle-S{s}-L{i}-M{j}-H{k}`, every
code in 0–4: `5**4 = 625` candidates. The order is shelf code first, then the
V1 order, so the first 125 candidates are the V1 catalog with the shelf off.

- **V1 reference:** `ctle-S0-L2-M2-H2`, the V1 reference CTLE (position 62).
- **Catalog center:** `ctle-S2-L2-M2-H2`.
- **Model descriptors:** `normalized_controls = (d/6, u_L, u_M, u_H)`, the shelf
  depth fraction followed by the V1 descriptors. As in V1, IDs and integer
  codes are not model features.

## Clock recovery

The sampling instant is chosen on the victim's symbol response at 1/64 UI,
within ±0.5 UI of its peak. T is one UI.

| Rule | Lock condition | Used by |
|---|---|---|
| `mm` (Mueller–Müller) | `p(t − T) = p(t + T)`: equal first pre- and post-cursor | P1–P3 (baud-rate ADC receiver) |
| `bb` (bang-bang) | `p(t − T/2) = p(t + T/2)`: edge samplers half a UI away see the mean zero crossing | P4 (2× oversampled receiver) |
| `peak` | Largest value of the pulse (the V1 rule) | Comparison only |

If several lock points exist, the one closest to the peak is used. If none
exists, the instant with the smallest mismatch is used and the result is
flagged `timing_locked = False`.

## Receiver profiles

| Profile | FFE (pre + main + post) | DFE taps | Clock rule | Models |
|---|---|---|---|---|
| P1 | 1 + 1 + 4 | 0 | `mm` | Short-FFE ADC receiver (primary) |
| P2 | 2 + 1 + 8 | 0 | `mm` | Medium FFE |
| P3 | 3 + 1 + 12 | 0 | `mm` | The V1 equalizer (control) |
| P4 | 1 + 1 + 2 | 4 | `bb` | Mixed-signal receiver with a DFE (Liu et al.) |

Each profile is a separate benchmark result. Profiles are never mixed in one
dataset.

## Candidate evaluation

For each scenario, `prepare` builds the channel, the crosstalk sources and
every random stream once. Then, for each candidate:

1. Compute the receiver response `H(f)` once; it is used for the signal and
   both aggressors.
2. Build the victim's symbol response at 64 samples per UI and lock the clock.
3. Sample it once per UI: 4 pre-cursors, the main cursor and 200
   post-cursors.
4. Build the candidate's input-noise FIR and the aggressors' symbol-spaced
   pulses.
5. Form the received samples for a training stream and a separate
   measurement stream (signal + ISI, input noise, `sigma_post` noise,
   crosstalk).
6. Skip a settling period:
   `max(pulse length + FFE taps + DFE taps, noise FIR taps, longest crosstalk pulse)`
   symbols.
7. Train the FFE (and the DFE) on the training stream with the known symbols:
   - `nlms`: normalized LMS, `mu = 0.01`, main tap starting at 1 (the V1
     label definition);
   - `ls`: the block least-squares (MMSE) solution on the same samples, which
     NLMS approaches when it converges.
8. Scale the slicer thresholds by the equalized signal's gain
   (`adapt.estimate_scale`).
9. Equalize the measurement stream. The DFE uses its own decisions, so
   errors propagate. The fast implementation gives exactly the result of a
   sample-by-sample DFE.
10. Score: CMIS electrical SNR of each eye from the per-level means and
    standard deviations; the selection score is the minimum of the three.
    Histogram LTP (CMIS average rule) is reported as a guardrail only.

A measurement is invalid (score −∞, with a reason) when samples are not
finite, a PAM4 level has fewer than two samples, or the level means are not
strictly increasing.

Random streams come from `SeedSequence((seed, 2, round(1000*loss_db),
round(1000*skin_fraction), round(1e4*sigma_in), round(1e4*sigma_post)))`, with
ten named children (victim symbols, input noise, post noise, NEXT and FEXT
symbols, for training and for measurement; Stage 1b appends six more, see
its random streams). Every candidate and every profile
of a scenario uses the same streams (common random numbers). Crosstalk and
echo are not part of the seed, so scenarios that differ only in crosstalk
share their victim and noise streams, which makes their comparison paired.

## Coarse-to-fine baseline

The V1 search, generalized to any number of controls:

1. Coarse grid: codes {0, 2, 4} for every control. That is 27 points for the
   125-candidate catalog (exactly V1's grid) and 81 for 625. (The seven-code
   stages of Stage 1b use {−2, 1, 4}; see the Stage 1b catalog.)
2. Refinement: every candidate whose codes all differ by at most 1 from the
   best coarse point (Chebyshev distance ≤ 1).
3. Select the best measured candidate; break exact ties by candidate ID.

Inside the refinement neighborhood only its center is a coarse point. So the
search measures 34–53 candidates on the 125 catalog and 96–161 on the 625
catalog, depending on how many codes of the coarse winner sit at the edge
(0 or 4).

## Evaluator configuration

`CtleBenchmarkV2Config` defaults. Changing any of them, the catalog, a
coupling model or a clock rule changes the benchmark and needs a new version.

| Setting | Default |
|---|---|
| Samples per UI / timing resolution | 16 / 64 |
| Channel impulse / filtering FFT | 4,096 samples (256 UI) / 8,192 samples (512 UI) |
| Training / measurement symbols | 50,000 / 50,000 |
| Pulse window | 4 pre-cursors, 200 post-cursors |
| Trainer | `nlms` (`mu = 0.01`); the Stage 1a diagnostic passes `ls` |
| Input-noise FIR | 256 taps on a 4,096-point grid |
| AFE bandwidth | 0.75 cycles/UI |
| Shelf zero | 0.008 cycles/UI |
| Lead delay before filtering | 8 UI |
| Crosstalk window | 8 samples before the peak, 200 after |

## Stage 1a diagnostic

`python -m serdes_sim.ctle_v2_diagnostic` measures all 625 candidates for
every profile in every declared scenario. The 125-candidate results are the
shelf-0 part of the same measurements. Commands are in
[`ML_EQUALIZER_COMMANDS.md`](ML_EQUALIZER_COMMANDS.md).

### Scenario grid (`v2-stage1a-diagnostic-v1`)

| Factor | Values |
|---|---|
| Loss at Nyquist | 12, 20, 28 dB |
| Skin-effect share | 0.35, 0.65 |
| Noise `low` | 2 mV rms input-referred after the AFE, 1 mV after the CTLE |
| Noise `high` | 5 mV rms input-referred after the AFE, 2 mV after the CTLE |
| Crosstalk | `none`, or `icn3`: 3 mV rms ICN with FEXT rms = 3 × NEXT rms |
| Seed | 1 |

That is 24 scenarios, with IDs such as `loss-20-skin-065-noise-low-xt-icn3`.
Millivolts are converted with an 800 mV peak-to-peak launch: the outer levels
are 6 level units apart, so one level unit is 133.3 mV. The noise levels sit
inside the V2 plan's 1.4–5 mV range, and 3 mV is inside its 0–4 mV ICN range.

### Metrics

Per profile, per catalog (125 and 625) and per scenario:

- **Oracle headroom:** the best candidate minus the V1 reference
  `ctle-S0-L2-M2-H2`, and minus the catalog center.
- **Best-constant regret:** the oracle minus the single candidate with the best
  mean score over all scenarios. It is chosen on the same scenarios it is
  scored on, so it is optimistic.
- **Near ties:** candidates within 0.05 dB of the oracle, the oracle included.
- **Coarse-to-fine:** its regret and number of evaluations, replayed on the
  stored measurements (identical to running it, because of the common
  random numbers).
- **Shelf benefit:** the 625 oracle minus the 125 oracle, and the oracle's
  shelf code.
- **Failures:** invalid measurements and clock-recovery lock failures.

### Gate

Stage 1 passes if at least one profile has a mean oracle headroom over
`ctle-S0-L2-M2-H2` of at least 0.5 dB with the 625-candidate catalog (V2 plan,
section 9). The 125-candidate value and every other metric are reported next
to it. The gate never removes a scenario.

### Outputs

| File | Content |
|---|---|
| `manifest.json` | Versions, evaluator settings, profiles, every scenario's declared and derived values, candidate IDs |
| `candidate_scores.csv` | One row per profile, scenario and candidate: codes, validity, per-eye and minimum SNR, training MSE, sampling offset, lock flag, decision errors, LTP |
| `scenario_summary.csv` | One row per profile, scenario and catalog: the metrics above |
| `summary.json` | Statistics per profile and catalog, means per loss level, shelf statistics, the gate |
| `report.md` | The gate and the main tables, readable |

### Trainer and run time

The diagnostic uses the converged `ls` trainer by default. The question is a
physical one (how much the CTLE choice matters with a well-trained
equalizer), and COM also uses an optimized rather than an adaptive equalizer.
In a development probe at 20 dB loss with 50,000 training symbols, NLMS was
within 0.03 dB of LS for P1 and P3. For P4 it was 0.9 dB below: its joint
normalization over FFE and DFE inputs slows FFE convergence. The NLMS label
definition for P4 is therefore an open item for Stage 3. `--trainer nlms`
runs the adaptive trainer, about 15 times slower.

With `ls`, one candidate takes about 40 ms, so the 60,000 evaluations
(4 profiles × 24 scenarios × 625 candidates) take about 40 CPU-minutes.

## Stage 1b profile (`ml-equalizer-3stage-sim-v2b`)

Stage 1b adds the parts of the V2 plan's section 5.1 that Stage 1a left out,
and widens the catalog as the catalog-range probe suggested. Each new term is
a field of `CtleScenarioV2` (or of `CrosstalkImpairment`) whose default is
"off", so a scenario that does not set it is exactly the Stage 1a scenario,
bit for bit.

| Term | Scenario field | Default (off) | Model |
|---|---|---|---|
| Reflections at any delay | `reflections` | `()` | Copies of the channel response, scaled by `rho` and delayed by `delay_ui` (fractions of a UI allowed) |
| TX FFE | `transmitter.ffe_pre`, `.ffe_post` | 0, 0 | 3-tap FIR; the main tap is 1 − abs(pre) − abs(post) |
| Level mismatch (RLM) | `transmitter.rlm` | 1.0 | Inner levels sent at −rlm and +rlm |
| TX noise | `transmitter.snr_db` | None | White noise on every transmitted symbol, SNR_TX below the level power |
| Noise at the HF stage's output | `sigma_hf` | 0 | White noise that passes the later stages and the AFE |
| Aggressor clock offset | `crosstalk.frequency_offset_ppm` | 0 | The aggressors' sampling phase drifts and slips |
| Random jitter | `jitter_rms_ui` | 0 | First-order sampling-time error |
| PVT corner | `corner` | None | Scales the zeros, poles and AFE bandwidth of every candidate |

### Signal model

```mermaid
flowchart LR
    S["PAM4 symbols"] --> TX["TX: levels -3, -rlm, +rlm, +3<br/>+ TX noise, then 3-tap FFE"]
    TX --> CH["Lossy channel<br/>+ reflections"]
    CH --> A1(("+"))
    XT["sigma_in, NEXT, FEXT<br/>(aggressor clocks may drift)"] --> A1
    A1 --> H["High CTLE<br/>(HF stage)"]
    H --> A2(("+"))
    HF["sigma_HF"] --> A2
    A2 --> M["Mid CTLE"] --> L["Low CTLE"] --> SH["Shelf"] --> AFE["AFE"]
    AFE --> A3(("+"))
    PN["sigma_post"] --> A3
    A3 --> SM["Sampler<br/>(+ random jitter)"] --> EQ["FFE (+ DFE)"] --> SL["Slicer"]
```

A PVT corner scales the zeros and poles of the shelf and of the three CTLE
stages, and the AFE bandwidth. The receiver trains on, and slices, the
nominal levels −3, −1, +1, +3, whatever the transmitter sent.

The stages are linear, so their order does not change the signal. It only
decides which stages shape noise that is generated inside the chain. As in
published three-stage CTLEs, the high-frequency (HF) stage comes first, so
σ_HF passes the mid stage, the low stage, the shelf and the AFE, but not the
HF stage itself.

### Catalog: 1,715 candidates

Every stage gets two codes below code 0, with more peaking: its zero ladder
continues downward with its average step, and the poles stay those of code 0.
Codes 0–4 are exactly the V1 settings, and the shelf keeps its five codes.
That gives 5 × 7 × 7 × 7 = 1,715 candidates with IDs such as
`ctle-S2-L-2-M1-H4`.

| Stage | Poles fp1, fp2 | Zero at code −2, −1, 0, 1, 2, 3, 4 (cycles/UI) |
|---|---|---|
| Low | 0.15, 0.60 | 0.055, 0.0625, 0.070, 0.078, 0.085, 0.093, 0.100 |
| Mid | 0.35, 1.00 | 0.105, 0.1225, 0.140, 0.158, 0.175, 0.193, 0.210 |
| High | 0.70, 1.50 | 0.210, 0.245, 0.280, 0.315, 0.350, 0.385, 0.420 |

- **Nested catalogs:** the candidates with every stage code in 0–4 are the
  625-candidate catalog, in its own order; with the shelf off as well, they
  are the 125-candidate V1 catalog.
- **V1 reference:** `ctle-S0-L2-M2-H2`, unchanged.
- **Catalog center:** `ctle-S2-L1-M1-H1` (the middle of −2..4 is code 1).
- **Model descriptors:** `normalized_controls` continue the V1 scale below 0
  (−0.25 per code below code 0).
- **Coarse-to-fine:** each control's coarse codes are the fewest evenly spaced
  codes, both ends included, that leave at most two codes between two coarse
  codes: {0, 2, 4} for five codes (as in Stage 1a) and {−2, 1, 4} for seven.
  The one-step refinement then reaches every code. The 1,715-candidate catalog
  also has 81 coarse points (3 shelf × 3 × 3 × 3 stage codes).

### Reflections

`FractionalEcho(rho, delay_ui)` adds `rho * h(t - delay_ui)` to the channel
response `h`. The delay can be any number of UI, so the channel response is
multiplied by

```text
1 + sum_k rho_k * exp(-j*2*pi*f*delay_k)        (f in cycles/UI)
```

This is applied on an FFT grid long enough that the delayed copies do not
wrap around. One echo dips to `1 − |rho|` every `1/delay` cycles/UI; two
echoes in antiphase at the same frequency make a deeper notch. Every delay
must be shorter than the 256-UI channel window. The V1 integer-UI `echo` and
`reflections` cannot be used together.

### Transmitter: FFE, RLM and TX noise

`TransmitterImpairment(ffe_pre, ffe_post, rlm, snr_db)`:

- **FFE:** symbol slot n sends `pre * a[n+1] + main * a[n] + post * a[n-1]`,
  with `main = 1 − |pre| − |post|` (`tx.three_tap_tx`: the peak swing is
  fixed). It is applied to the channel response as
  `pre * h(t) + main * h(t − T) + post * h(t − 2T)`, which is the FFE with a
  one-UI delay (a causal FFE must wait one UI for the next symbol). FEXT
  couples along the same line, so it includes the FFE; NEXT does not.
- **RLM:** the transmitted levels are −3, −rlm, +rlm, +3. The middle eye is
  then rlm times its nominal height, as with COM's RLM factor. Planning range
  0.92–1.0.
- **TX noise:** a white Gaussian value is added to every transmitted symbol,
  with `sigma = sqrt(mean(level**2)) * 10**(−SNR_TX/20)` over the four
  transmitted levels. It reaches the sampler through the same pulse response
  as the signal, FFE included, as in COM. Planning range 29–33 dB.

### σ_HF: noise at the HF stage's output

White noise of std `sigma_hf` per oversampled sample, generated at the output
of the high-frequency stage. It is shaped like the input noise (a
minimum-phase FIR of its folded PSD), but with the response of the shelf,
low stage, mid stage and AFE only, so the HF stage's own peaking does not
amplify it. Two candidates that differ only in the high-stage code shape it
identically. Like `sigma_in`, it is declared as an rms after the AFE alone and
converted with `input_noise_sigma`.

### Aggressor clock offset

With `frequency_offset_ppm` ≠ 0, the aggressors' clock runs that many parts
per million faster (or slower, if negative) than the victim's. Their sampling
phase starts at `phase_offset_ui` (0.37 UI) and moves by `ppm × 1e-6` UI per
symbol, so it passes through every phase. Each time it crosses a whole UI,
the aggressor slips by one symbol. For every candidate the evaluator builds a
table of the aggressor's symbol-spaced pulse at each 1/64-UI phase step (row 0
is the fixed-phase pulse) and convolves the aggressor's symbols with the row
of the current phase, in runs of equal phase. A faster aggressor clock sends
more symbols, so `ceil(offset × n) + 2` extra aggressor symbols are drawn,
only when the offset is not 0.

### Random jitter

The sampling instant of symbol n is `tau[n]` UI late, Gaussian with rms
`jitter_rms_ui` (at most 0.1 UI). To first order the sample changes by
`tau[n]` times the slope of the received signal:

```text
rx[n] += tau[n] * sum_k a[n−k] * slope[k]
```

The slope is the pulse's central difference over one 1/64-UI step on each
side (`pulse_slope`). The jitter also moves the sampling instant of the noise
and the crosstalk; that term is a product of two small quantities and is
neglected.

### PVT corners

`CtleCorner(zero_scale, pole_scale, parasitic_scale, afe_scale)` multiplies
one kind of frequency of every candidate:

| Scale | Multiplies | Planning range |
|---|---|---|
| `zero_scale` | Each CTLE stage's zero, and the shelf's zero and pole together (its depth is a resistor ratio, which tracks) | 0.88–1.12 |
| `pole_scale` | Each CTLE stage's first pole fp1 | 0.88–1.12 |
| `parasitic_scale` | Each CTLE stage's second (parasitic) pole fp2 | 0.80–1.10 |
| `afe_scale` | The AFE bandwidth | 0.90–1.10 |

Equal scales move the whole response along the frequency axis; unequal zero
and pole scales also change the peaking (the plan's "peaking-Q change"). All
scales 1.0 give exactly the nominal response. Scales must be within 0.5–2.0,
and every stage must keep `fz < fp1 < fp2` in the corner. The noise and
crosstalk levels stay declared with the nominal AFE.

### Random streams

`prepare` spawns 16 named `SeedSequence` children: the ten Stage 1a streams,
in the same order, then six new ones (HF noise, TX noise and jitter, for
training and for measurement). The first ten children, and so every Stage 1a
stream, are unchanged. A new stream is drawn only when its term is on. The new
terms are not part of the seed entropy, so a scenario with a Stage 1b term
shares the victim symbols, noise and aggressor symbols of the same scenario
without it: their comparison is paired.

## Stage 1b diagnostic

`python -m serdes_sim.ctle_v2b_diagnostic` measures all 1,715 candidates for
every profile in each of 72 declared scenarios
(`v2-stage1b-diagnostic-v1`). The 625- and 125-candidate catalogs are parts of
the same measurements. Commands are in
[`ML_EQUALIZER_COMMANDS.md`](ML_EQUALIZER_COMMANDS.md).

### Scenario families

| Family | Scenarios | IDs | Content |
|---|---|---|---|
| `base` | 24 | Stage 1a IDs | The Stage 1a grid, every Stage 1b term off. Its 625-candidate part reproduces a Stage 1a run exactly (`--check-against`). |
| `extended` | 24 | `ext-<Stage 1a ID>` | The same 24 scenarios with the terms every link has: SNR_TX 31 dB, RLM 0.96, σ_HF 1.4 mV, random jitter 0.01 UI rms and, where there is crosstalk, aggressors 100 ppm off the victim's clock. No reflections, TX FFE or PVT corner. |
| `stress` | 24 | `stress-<variant>-<center ID>` | One term at a time, at a stronger value, on two base scenarios (the centers) |

The extended values are the middle of the plan's ranges: SNR_TX 29–33 dB,
RLM 0.92–1.0, random jitter 0–0.02 UI. For σ_HF, Aggarwal (section 4.3)
reports 1.4 mV rms of integrated input-referred CTLE noise, most of it from
the HF stage. ±100 ppm is the Ethernet clock tolerance.

The stress centers are `loss-12-skin-065-noise-low-xt-icn3` and
`loss-28-skin-065-noise-low-xt-icn3` (low and high loss, the larger skin
share, low noise, 3 mV crosstalk so the drift variant applies). The twelve
variants:

| Variant | Term |
|---|---|
| `refl-echo` | One echo, rho 0.05 at 7.4 UI: beyond the equalizer span of P1 (4 post-cursor FFE taps) and P4 (2 post-cursor FFE taps plus 4 DFE taps), inside the FFE span of P2 (8 post-cursor taps) and P3 (12) |
| `refl-notch` | Two echoes, rho 0.10 at 10/3 and 50/9 UI: a −1.9 dB notch at 0.45 cycles/UI |
| `tx-ffe-mild` | TX FFE pre-cursor −0.05, post-cursor −0.10 |
| `tx-ffe-strong` | TX FFE pre-cursor −0.10, post-cursor −0.20 |
| `rlm` | RLM 0.92 (COM's value) |
| `tx-noise` | SNR_TX 29 dB |
| `hf-noise` | σ_HF 3 mV rms |
| `xt-drift` | Aggressor clocks 100 ppm off the victim's |
| `rj` | Random jitter 0.02 UI rms |
| `pvt-slow` | Zeros and poles × 0.88, parasitic poles × 0.80, AFE × 0.90 |
| `pvt-fast` | Zeros and poles × 1.12, parasitic poles × 1.10, AFE × 1.10 |
| `pvt-peaking` | Zeros × 0.94, first poles × 1.06 (more peaking) |

An uncancelled echo of amplitude rho limits a PAM4 eye SNR to about
0.2 / rho² (19 dB for rho 0.05), so the reflection values stay well below the
plan's upper limit of 0.15.

### Metrics

Per profile, family, catalog (125, 625 and 1,715) and scenario, the Stage 1a
metrics: oracle headroom over `ctle-S0-L2-M2-H2` and over the catalog center,
best-constant regret (the constant is chosen per family and catalog, on the
scenarios it is scored on, so it is optimistic), near ties, coarse-to-fine
regret and evaluations, and failures. In addition:

- **Range benefit:** the 1,715 oracle minus the 625 oracle (the extended
  stage codes' gain), and how often the best candidate uses code −2, the new
  edge, in each stage.
- **Shelf benefit:** the 625 oracle minus the 125 oracle.
- **Paired changes:** each extended scenario minus its base scenario, and each
  stress variant minus its center: best SNR, reference SNR and headroom
  (1,715 catalog), and whether the best candidate changes.

### Gate

Stage 1b passes if at least one profile has a mean oracle headroom over
`ctle-S0-L2-M2-H2` of at least 0.5 dB with the 1,715-candidate catalog in the
`extended` family: the Stage 1a gate, rerun on the extended profile (V2 plan,
section 9). The 125 and 625 values and the other families are reported next
to it. The gate never removes a scenario.

### Outputs

The Stage 1a files, with these changes:

| File | Content |
|---|---|
| `manifest.json` | Stage 1a fields plus each scenario's family, variant, base scenario and Stage 1b terms, the extended and stress definitions, and the zeros and poles of every stage code |
| `candidate_scores.csv` | Stage 1a columns plus `family` and `in_625_catalog` |
| `scenario_summary.csv` | One row per profile, scenario and catalog (125, 625, 1,715), plus `family`, `variant`, `base_id`, the oracle's stage codes and the range benefit |
| `summary.json` | Statistics per profile, family and catalog, paired changes, stress effects, the gate and the consistency check |
| `report.md` | The gate, the consistency check and the main tables, readable |

### Run time

72 scenarios × 4 profiles × 1,715 candidates is 493,920 evaluations. On one
core an evaluation takes 25–90 ms with the `ls` trainer (more for P4 at high
loss, and with the extended terms), about 7 CPU-hours in all. Each parallel
worker runs slower than a single process (about half the speed with 6
workers on an 8-thread machine), so there the run takes about 2–3 hours with
the default 7 workers. Results stay in memory
without their LTP histograms (about 0.6 KB per evaluation, 0.3 GB in all) and
are written at the end.

### Analysis

`python -m serdes_sim.ctle_v2b_analysis` (`v2-stage1b-analysis-v1`) reads a
finished run, or the folders of a run split by profile, and measures nothing.
It writes `analysis.md` and `analysis.json` with nine checks: the gate
recomputed, pass or fail at the 11 dB floor, timing shifts of the best
candidates, the regret of a stale choice, catalog edges, the score surface
near the best candidate, fixed-setting baselines (in sample and leave one
out), coarse-to-fine against the plan's quality bar, and the extended-minus-base
changes. The sections and commands are in
[ML_EQUALIZER_COMMANDS.md](ML_EQUALIZER_COMMANDS.md).

`python examples/ml_results_figure.py` draws the figure in `docs/RESULTS.md` from the same
analysis: the gate's headroom per profile and catalog, and the mean regret of
the reference CTLE, the leave-one-out constant and loss table, and
coarse-to-fine, all in the `extended` family. With `--selector`, it adds the
Stage 2 physics selector's row on the same scenarios.

## Stage 2: physics selector (`v2-physics-selector-v1`)

The selector chooses a CTLE without measuring every candidate (V2 plan,
sections 5.2 and 5.3). The receiver records a known pattern at a few
reference settings, fits the pulse and the noise from those records, and
predicts the eye SNR of all 1,715 candidates with a closed-form figure of
merit, as COM does. The code is `serdes_sim.ctle_physics_v2`.

```mermaid
flowchart LR
    acq["Reference acquisition<br/>A, A/2, B, C<br/>interleaved, 17,600 symbols"] --> fit["Pulse fit<br/>per setting"]
    fit --> rlm["RLM estimate"]
    fit --> tr["T/2 pulse of A,<br/>moved to every candidate<br/>by H_c / H_A"]
    tr --> lock["Lock per candidate<br/>(evaluator's rule)"]
    fit --> split["Noise split<br/>(5 sources, NNLS)"]
    lock --> fom["Figure of merit<br/>per candidate"]
    split --> fom
    rlm --> fom
    fom --> pick["Choice: the best prediction"]
```

### What the selector knows

| Knows | Does not know |
|---|---|
| The known pattern and its own samples | The channel and its loss |
| The catalog's nominal design (zeros, poles, AFE) | The noise levels and the crosstalk |
| The receiver profile (FFE, DFE, lock rule) | The jitter and the PVT corner |

### Reference acquisition

The transmitter sends a known PRBS13 pattern, Gray-coded to PAM4. The
receiver visits four settings in turn:

| Setting | CTLE | Sampling | Purpose |
|---|---|---|---|
| A | `ctle-S0-L2-M2-H2` (the reference CTLE) | Its lock | The pulse |
| A/2 | The same | Half a UI later | With A, a T/2-spaced pulse |
| B | `ctle-S0-L2-M2-H-2` (high stage at its strongest code) | Its lock | Input noise against HF-stage noise |
| C | `ctle-S0-L-2-M-2-H2` (low and mid stages at their strongest codes) | Its lock | A third noise shaping |

Each visit discards 100 symbols (settling and relock), then records 1,000.
Four rounds of four visits make 4 × 4 × 1,100 = **17,600 symbols**. The
plan's three-setting design (A, A/2, B) takes 13,200.

The settings are interleaved because aggressor clocks drift. At 100 ppm, a
contiguous burst of 4,200 symbols sees only 0.42 UI of drift, and each burst
starts at a different, random aggressor phase. Interleaved segments let every
setting see the same phases, so their noise records can be compared.

The simulated acquisition (`simulate_acquisition`) uses the evaluator's own
signal model and the scenario's truth. Its random streams come from their own
`SeedSequence` (the scenario's seed entropy plus marker 22), so the
evaluator's streams and labels do not change. A drifting aggressor starts at a
random phase.

### Models

| Step | Model |
|---|---|
| Pulse fit | Least squares on the known pattern: free taps from −4 to +40 UI, then a sum of exponentials (5, 20 and 80 UI) out to +200 UI |
| RLM | One extra regressor for the inner levels, at A, B and C |
| Transfer | A's T/2 pulse times H_c(f) / H_A(f) of the nominal design (the AFE cancels) |
| Timing | The evaluator's lock rule (Mueller–Müller or bang-bang) on each rebuilt pulse, at 1/64 UI |
| Noise split | Residual autocorrelation, lags 0–3, at A, B and C: 12 equations, 5 non-negative variances (input, crosstalk with a flat coupling, HF stage, post-CTLE, TX) |
| Figure of merit | The Wiener FFE (with an ideal-feedback DFE for P4) of each profile, then the SNR of the three eyes from the RLM levels; the score is the smallest |

The **oracle** (`oracle_inputs`) runs the same figure of merit on the true
pulses and noise. Its regret is the model error alone; the selector's regret
adds the estimation error.

### Design choices

Development probes chose the design. They scored regret against the oracle
on our own crosstalk-heavy scenarios, not against the labels, so they are
not the gate.

| Choice | Probe result (mean regret against the oracle, dB) |
|---|---|
| Add C (four settings) | P1 0.015, P3 0.031, P4 0.024; the best three-setting design: 0.086, 0.100, 0.078 |
| Interleave the settings | With a random aggressor phase: P4 0.062 (max 0.235) interleaved (4 × 1,000) against 0.103 (max 0.36) contiguous (1 × 4,000) |
| Keep 4 × 1,000 symbols | P4: 0.071 at 4 × 1,000, 0.056 at 8 × 1,000 and at 16 × 1,000; the maximum stays 0.197 |
| Keep the flat crosstalk shape | NEXT, FEXT or the true shape changed P4's mean by at most 0.01 dB, and raised its maximum from 0.235 to 0.375 dB |

The remaining P4 error comes from the noise split. In the two worst P4 cases
(high loss with crosstalk), the true pulses with the estimated noise still
gave 0.20–0.24 dB of regret; the estimated pulses with the true noise gave
0.00–0.06 dB. A longer acquisition does not remove it.

### Validation labels (`v2-stage2-labels-v1`)

`python -m serdes_sim.ctle_v2_validation_labels` measures all 1,715
candidates with the Stage 1b benchmark on two more families. Both have
drifting aggressors (100 ppm), as the Stage 1b analysis advised.

| Family | Scenarios | IDs | Content |
|---|---|---|---|
| `continuous` | 32 | `cont-01` … `cont-32` | Every factor at a continuous value, by Latin hypercube sampling (seed 2027) |
| `stress-drift` | 24 | `sdrift-<variant>-<center ID>` | The Stage 1b stress centers and variants with drifting aggressors (the `xt-drift` variant is then the center itself) |

The continuous factors:

| Factor | Range | Factor | Range |
|---|---|---|---|
| Loss at Nyquist | 12–28 dB | HF-stage noise σ_HF | 0.7–3 mV |
| Skin-effect share | 0.35–0.65 | RLM | 0.92–1.0 |
| Input noise | 2–5 mV | SNR_TX | 29–33 dB |
| Post-CTLE noise | 1–2 mV | Random jitter | 0–0.02 UI rms |
| ICN | −1 to 3 mV (≤ 0: no aggressors; 8 of 32) | | |

The output files have the Stage 1b layout. Run time: 56 scenarios × 4
profiles × 1,715 candidates is 384,160 evaluations, 224 tasks of one profile
and scenario. On a 4-core, 8-thread laptop with 6 workers the run took
225 minutes (about 6 minutes per task and worker).

### Selector diagnostic (`v2-stage2-selector-diagnostic-v1`)

`python -m serdes_sim.ctle_v2_selector` reads label runs (the Stage 1b run
and the Stage 2 labels) and measures no candidate. For every scenario it:

1. rebuilds the scenario with the code that declared it, and checks it against
   its manifest entry;
2. simulates one acquisition per lock rule (P1–P3: Mueller–Müller, P4:
   bang-bang) and design;
3. runs the selector for every profile and design, and the oracle (unless
   `--no-oracle`);
4. scores each choice against the labels.

**Regret** is the best label minus the label of the chosen candidate, in dB.

| Metric | Meaning |
|---|---|
| Regret | Mean, 95th percentile, maximum, and scenarios above 0.2 and 0.5 dB |
| Top-5 regret | The best label among the five best predictions (physics plus five measurements) |
| Spearman, bias | Rank correlation and mean difference of predictions and labels |
| Lock error | Predicted against measured lock offset, UI |
| Condition, residual | The noise split's condition number and unexplained share |
| RLM error | Estimated minus true RLM |
| Oracle regret | The figure of merit's model error alone |
| Baselines | The reference CTLE, coarse-to-fine (replayed on the labels), and a loss lookup table (one CTLE per loss from the Stage 1b `extended` family, leave one out) |

**Gate** (plan section 9): for every profile, the four-setting design's mean
regret over the validation families (`extended`, `continuous`,
`stress-drift`) is at most 0.1 dB, and no choice has an invalid label. The
`base` and `stress` families are reported with a caveat: their aggressors keep
a fixed phase, and the best label there often exploits that phase (the Stage
1b finding), which a model of averaged crosstalk cannot see.

| File | Content |
|---|---|
| `predictions.csv` | One row per profile, scenario and design: choice, regret, diagnostics, baselines |
| `manifest.json` | Versions, label runs, design settings, acquisition lengths, operation counts |
| `summary.json` | Statistics per profile, design and family, and the gate |
| `report.md` | The gate, then regret, baselines and diagnostics per profile |

### Cost

| Method | Symbols before the choice | Operations |
|---|---|---|
| Physics, four settings | 17,600 | About 540 million multiply-accumulates for 1,715 candidates (P1 538M, P3 546M); per candidate, the lock window takes 266 thousand of 317 thousand |
| Physics, three settings | 13,200 | About the same |
| Coarse-to-fine | 100,000 per evaluation (81 coarse points plus up to 80 neighbors) | A full equalizer training per evaluation |

The catalog model (nominal transfer ratios and noise shapes) is a table of
the CTLE design. Building it takes about a minute per worker process, once;
it is not part of the selector's cost.

Run time: the oracle takes 26–56 s per scenario and lock rule, the selector
a few seconds per scenario. The 128 scenarios of both label runs, with the
oracle, took 40 minutes on a 4-core, 8-thread laptop with 6 workers.

### Checkpoints and resume

Both Stage 2 tools keep each finished task in `<output>.checkpoint/`
(module `ctle_v2_checkpoint`): one file per task (labels: one profile in one
scenario; selector: one scenario), plus `fingerprint.json`, the run's
manifest. Each file is written under a temporary name, then renamed, so a
stop never leaves a half file.

| Situation | What the tool does |
|---|---|
| New run | Creates the folder and measures every task |
| Folder exists, no `--resume` | Refuses, so finished tasks are never lost by mistake |
| `--resume`, same settings and versions | Loads the finished tasks and measures only the rest |
| `--resume`, other settings or versions | Refuses: tasks of different settings are never mixed |
| Outputs written | Deletes the folder |

A resumed run gives the same files, byte for byte, as an uninterrupted run
(tested). The labels are deterministic, so the order in which tasks finish
does not matter.

### Result (2026-12-31)

The gate passed for every profile. Mean regret of the four-setting design
on the 80 validation scenarios (`extended`, `continuous`, `stress-drift`):

| Profile | Mean regret (dB) | 95th percentile (dB) | Invalid choices | Coarse-to-fine (dB) |
|---|---|---|---|---|
| P1 | 0.024 | 0.094 | 0 | 0.050 |
| P2 | 0.037 | 0.151 | 0 | 0.012 |
| P3 | 0.035 | 0.125 | 0 | 0.004 |
| P4 | 0.060 | 0.276 | 0 | 0.124 |

- The split is well conditioned: median condition number 36–38, at most 55.
  Without setting C it is about 81 (at most 158), and the regret grows
  1.4–2×.
- The oracle's mean regret is below 0.003 dB: the figure of merit is nearly
  exact, and the error is in the estimates, chiefly the noise split.
- The `stress` family (fixed-phase aggressors, not in the gate): 0.30–0.41 dB
  for P1–P3, 0.08 dB for P4.

The full analysis is in the
[algorithm note, section 8.4](ML_EQUALIZER_ALGORITHM_AND_MODEL.md#84-stage-2-physics-picks-the-ctle).

## Stage 3: fast evaluator (`v2-fast-evaluator-v1`)

A receiver measures one CTLE setting at a time, briefly, and each
measurement sees new noise. The full evaluator cannot work like that: it
measures every candidate on 100,000 symbols, and all candidates of a scenario
share the same random streams. Stage 3 defines a fast evaluator that a
receiver could run, and checks that its choices are as good as the full
evaluator's. The settings and the gate were fixed in
[plan §9.1](ML_EQUALIZER_V2_PLAN.md#91-stage-3-pre-registration-frozen-2026-12-31-before-any-stage-3-run)
before any run.

### Fast measurement

It is the Stage 1b evaluator itself, with shorter streams and a new seed
(module `ctle_fast_v2`). Fast and full results therefore differ only in
length, training and noise, never in the signal model.

| Step | Symbols | What happens |
|---|---|---|
| Settle | 256 | Wait after the CTLE switch. The slowest pole (the shallowest shelf, about 17 UI) decays by about e⁻¹⁵ |
| FFE delay | 5–7 | The decision delay: the cursor (4) plus the FFE's pre-cursor taps |
| Training | 2,000 | Least squares on known symbols; P4 solves its FFE and DFE jointly |
| Measurement | 8,000 | The CMIS minimum eye SNR: the score |
| **Charged per try** | **10,261–10,263** | P1 and P4 10,261, P2 10,262, P3 10,263 |

- **New streams every time.** Each measurement has its own seed,
  `SeedSequence((scenario seed, 33, CRC-32 of the scenario ID, profile, draw, task, candidate))`.
  Marker 33 keeps these streams apart from the evaluator's (2) and the
  Stage 2 acquisition's (22). A drifting aggressor starts at a random phase
  (k/64 UI).
- **Not charged:** the simulation keeps training and measurement in separate
  streams, so it draws a second warm-up in front of the measurement.
  Hardware measures right after training, so that warm-up is not counted.
- **Idealization:** the clock lock uses the candidate's true pulse, as in the
  labels and the Stage 2 acquisition: no lock noise and no clock-recovery
  time.
- **NLMS** (μ = 0.01, from a pass-through start, on the same symbols) is a
  P4 sensitivity only. The labels stay the full evaluator with LS.

### Diagnostic (`v2-stage3-fast-diagnostic-v1`)

`python -m serdes_sim.ctle_v2_fast_diagnostic` reads the Stage 1b run and
the Stage 2 labels, re-runs the Stage 2 physics selector (four settings; it
is deterministic, and `--check-selector` confirms its choices against the
Stage 2 run), and measures.

| Word | Meaning |
|---|---|
| Label | The full evaluator's stored score (50,000 training and 50,000 measured symbols, LS) |
| Regret | The scenario's best label minus the label of the chosen candidate (dB) |
| Full repeat | The full evaluator on a new seed, shared by every candidate it measures: an equally careful choice that sees other noise |
| Added regret | The fast choice's regret minus the full repeat's, same task and draw |
| Draw | New fast streams and one new full repeat; 4 per scenario |

| Task | Fast choice | Full-repeat choice | Gated |
|---|---|---|---|
| `top5` | The best fast measurement among the physics top 5 | The best full-repeat measurement among the same 5 | Yes |
| `search` | Coarse-to-fine, run live on fast measurements (noise can change its path) | Coarse-to-fine on the full repeat | Yes |
| `top5-nlms` | As `top5`, trained by NLMS | As `top5` | No: P4 sensitivity |

**Gate.** For every profile and both gated tasks: over the 80 validation
scenarios (`extended`, `continuous`, `stress-drift`), the mean of each
scenario's mean added regret (over its 4 draws) is at most 0.05 dB, and no
choice is invalid (no valid measurement, or an invalid label). Intervals are
95% t-intervals over scenarios, not over draws.

**Reported, not gated:**

| Item | Content |
|---|---|
| Does the fast check help? | Physics top 1 against physics plus K = 1, 2, 3 or 5 fast checks (the K best predictions, measured once each): mean and p95 regret, symbols. K checks "help" only if the 95% interval of the paired reduction in regret is above zero |
| Combined choice | The best of w × prediction + (1 − w) × measurement, with w = σ_m² / (σ_p² + σ_m²). σ_p and σ_m are the within-scenario error spreads of the prediction and of one fast measurement, set on 24 calibration scenarios (`cal-01` to `cal-24`: the continuous generator with seed 5000), outside the 80 |
| Consistency | On the 81 coarse points of every search: Spearman rank correlation and top-5 overlap with the labels, fast and full repeat; the flip rate (a choice other than the labels' own choice for the task) |
| Winner's optimism | The winner's own fast score minus its label. Picking the maximum biases it upward, so the achieved SNR of every choice is its label |

### Cost

| Method | Symbols before the choice |
|---|---|
| Physics (Stage 2) | 17,600 |
| Physics plus K fast checks | 17,600 + K × 10,261 (P1) |
| Fast search | Its number of tries × 10,261 (measured in the run) |
| Long search | Its number of tries × 100,000 |

The final choice of every method is verified the same way, so verification
is not counted.

### Outputs

| File | Content |
|---|---|
| `report.md` | The gate, both choices per task, consistency, the fast-check study, calibration, symbols, notes |
| `summary.json` | Every number in the report, plus the worker time per task |
| `choices.csv` | One row per profile, scenario, draw and task |
| `checks.csv` | One row per profile, scenario, draw, number of checks and rule |
| `calibration.csv` | The calibration scenarios: prediction, label and fast score of each top-5 candidate |
| `measurements.csv` | Every fast, full-repeat and NLMS measurement, next to its label |
| `manifest.json` | Versions, label runs, fast and label settings, symbol counts, the calibration scenarios |

Each finished task (one profile in one scenario) is kept in
`<output>.checkpoint/`, as in Stage 2 ([checkpoints](#checkpoints-and-resume)).
A search whose coarse measurements are all invalid is kept as a search
without a choice (an invalid choice for the gate), so it cannot stop the run.

### Run time

Measured on a 4-core, 8-thread laptop: one fast measurement takes 63–114 ms
and one full evaluation 120–490 ms. A draw of the hardest scenario
(28 dB, high noise, crosstalk) takes 21 s for P1 and 56 s for P4. The quick
run (10 tasks, 2 workers) took 2.5 minutes. The main run (416 tasks) took
67 minutes with 6 workers; it had been estimated at 2.5 hours.

### Result (2027-01-01)

**The gate failed.** The `top5` task passed for every profile; the `search`
task failed for every profile. No choice was invalid, and the physics top 1
equals the Stage 2 choice in 320 of 320 cases.

| Profile | `top5` added regret (95% interval) | `search` added regret (95% interval) |
|---|---|---|
| P1 | 0.029 (0.023–0.035) | 0.069 (0.058–0.080) |
| P2 | 0.025 (0.020–0.030) | 0.071 (0.059–0.082) |
| P3 | 0.026 (0.021–0.032) | 0.081 (0.072–0.089) |
| P4 | 0.029 (0.023–0.035) | 0.059 (0.042–0.075) |

Mean regret of each way of choosing, over the 80 scenarios (dB):

| Profile | Physics top 1 | Fast search | Long search (full repeat) |
|---|---|---|---|
| P1 | 0.024 | 0.120 | 0.050 |
| P2 | 0.037 | 0.084 | 0.014 |
| P3 | 0.035 | 0.085 | 0.005 |
| P4 | 0.060 | 0.189 | 0.130 |
| Symbols before the choice | 17,600 | 1.14–1.18 million | 10.7–11.4 million |

- **Why the search fails.** One fast try is noisy: the spread of its error
  near the best candidates is 0.12–0.14 dB (the median over scenarios), and
  0.20–0.28 dB in `stress-drift`, where a short window sees only part of the
  drifting aggressor's cycle. Plan §3.5 expected 0.085 dB. The search keeps
  the best of about 114 such tries among near-ties, and that pick costs
  0.06–0.07 dB (the full repeat: at most 0.004 dB). Its noisy coarse step
  also starts from another coarse point in 56–72% of the searches (full
  repeat: 4–13%).
- **The winner looks too good.** Its own fast score is 0.14–0.20 dB (`top5`)
  and 0.19–0.28 dB (`search`) above its label, so it is never reported as the
  achieved SNR.
- **Consistency on the 81 coarse points:** Spearman 0.94–0.99 fast against
  0.997–0.999 for the full repeat; top-5 overlap 2.6–3.6 against 4.6–4.8.
- **Fast checks do not improve the physics choice; K = 1 is recommended.**
  Within a scenario, the prediction's error (0.024–0.039 dB, calibration) is
  2.8–5.5 times smaller than one fast try's (0.11–0.13 dB), so the combined rule
  puts 0.89–0.97 of its weight on the prediction. With the measured rule,
  more checks make the choice slightly worse for P1–P3 (by 0.007–0.014 dB at
  K = 5) and leave P4 unchanged. The combined rule helps only P4, by
  0.006–0.008 dB. One fast try still verifies the chosen link.
- **NLMS (P4 sensitivity):** its fast scores are 1.7 dB below the labels
  (not converged after 2,000 symbols), and its `top5` regret is 0.093 dB
  against 0.060 dB with LS. LS stays the fast trainer; this closes the open
  P4 trainer item.
- **Cost:** the fast search spends 65–67 times the physics acquisition (about
  41 times with one fast check); the long search 605–649 times.

What this means: a short measurement is good enough to check the physics
top 5, but a fast search is not a stand-in for the long search. It stays the
measured, realistic baseline.

## Stage 5 ML gate: baud-rate physics (`v2-baud-rate-selector-v1`)

The Stage 2 selector records A twice: at its lock and half a UI later (A/2).
Together they give A's pulse every half UI, which shows what the CTLE does
near Nyquist. Without A/2, a receiver sees one sample per UI, and the plan
said physics could not see that band. ML was kept for this gap. Stage 5 tests
the claim before any ML data is made: the strongest physics that records
one sample per UI, against the stored labels. Everything was fixed in
[plan §9.2](ML_EQUALIZER_V2_PLAN.md#92-stage-5-ml-gate-pre-registration-frozen-2027-01-01-before-any-stage-5-run)
before any run.

| Word | Meaning |
|---|---|
| Baud-rate physics | The selector without A/2: it records A, B and C only, one sample per UI each |
| T/2 pulse | A's pulse every half UI, 410 samples. The even ones are A's fitted pulse; the odd ones (the half-UI samples) are unknown |
| Lock offset | The lock instant of B (or C) minus that of A, in T/2 samples |
| Prior links | 64 new continuous links (seed 9100, `prior-01` to `prior-64`), outside the 80 validation scenarios |

```mermaid
flowchart LR
    ACQ["Records A, B, C<br/>17,592 symbols"] --> FIT["Pulse fits, RLM<br/>(Stage 2 code)"]
    FIT --> JF["Joint fit: A's half-UI samples<br/>and the B, C lock offsets"]
    PRI["Prior from 64 links<br/>outside the 80"] --> JF
    JF --> T2["A's T/2 pulse"]
    T2 --> REST["Transfer, lock, noise split,<br/>figure of merit (Stage 2 code)"]
    FIT --> REST
    REST --> CH["Chosen CTLE"]
```

### The joint fit

B's and C's CTLE responses relative to A are known (the nominal ratios
H_B/H_A and H_C/H_A). They shape the band near Nyquist differently from A,
so the UI samples of B and C carry information about A's half-UI samples.
Module `ctle_physics_baud_v2` solves for them:

```
cost(o, t_B, t_C) = Σ_r Σ_j (b_r[j] − (S_r(t_r) x)[j])² / v_r[j]      data: B and C
                  + λ · (x/s)ᵀ Q (x/s)                                  prior on the pulse
                  + Σ_r ((t_r − μ_r) / σ_r)²                            prior on the offsets
```

| Term | Meaning |
|---|---|
| x | A's T/2 pulse: A's fitted pulse (even samples) and the unknowns o (odd samples); s is A's fitted cursor |
| b_r | The fitted pulse of B or C: its explicit taps only, cursor −4 to +40 UI (45 taps) |
| S_r(t) | x filtered by the ratio of r and sampled once per UI, t T/2 samples after A's lock: S[j, m] = g[(2j − m) mod 1024], g = IFFT(ratio × e^(2πi k t / 1024)), Nyquist bin zeroed |
| v_r[j] | Variance per tap: r's fit noise, plus A's fit noise carried through S, plus the model error of r. A setting's fit noise is its residual variance / (recorded samples × mean level power) |
| Q, λ | The Gaussian precision of the prior spectrum (circulant), restricted to the pulse window; λ is its scale |
| μ_r, σ_r | The offset prior of the clock rule |

- **Half-UI samples.** For given offsets, o has a closed form (a 205 × 205
  linear system).
- **Offsets.** They are searched on the lock grid (1/64 UI):
  - a coarse grid in 1/16-UI steps within 4σ of μ (at least one step to each
    side);
  - then every 1/64-UI point within 1/16 UI of the best coarse pair.

  The pair with the lowest cost wins (the first one on a tie). That is
  (2R_B + 1)(2R_C + 1) + 81 solves, with R = max(1, ⌈4σ / (1/16 UI)⌉).
- **A-only** (the weak baseline): the same records, but o is the prior's
  conditional mean given A's fit. B and C then serve the noise split only.
- **Everything else is the Stage 2 code:** the pulse fits, RLM, noise split,
  transfer, lock and figure of merit. `SelectorSettings(half_ui_reference=False)`
  drops the A/2 record. The default (`True`) is the Stage 2 selector, bit
  for bit.

### Priors

Computed per clock rule from the simulator's noise-free truth of the prior
links, once per run, and written to `prior.json`:

| Prior | From the prior links |
|---|---|
| Spectrum | Mean of \|FFT₁₀₂₄(x / cursor)\|² of A's true T/2 pulse, floored at 10⁻⁶ of its maximum |
| Scale λ | Maximum likelihood: 205 / the mean of (o − ô)ᵀ Q_oo (o − ô), with ô the conditional mean given the UI samples |
| Offsets μ, σ | Mean and standard deviation of the true lock offsets of B and of C; σ at least one lock step (1/64 UI) |
| Model error | Mean squared misfit per explicit tap of the true B (or C) pulse against the transferred true T/2 pulse, over A's cursor squared |

The continuous family has no reflections, TX FFE or PVT corner, so the
stress-drift scenarios that have them see the prior out of family.

### Designs and gate

| Design | Records | Symbols | Role |
|---|---|---|---|
| `baud-rate` | A, B, C; 4 rounds × 3 × (100 settle + 1,366) | 17,592 | Decides the gate |
| `baud-rate-13200` | A, B, C; 4 × 3 × (100 + 1,000) | 13,200 | Reported |
| `a-only` | The `baud-rate` records | 17,592 | Weak baseline, reported |
| `four-setting` | Stage 2: A, A/2, B, C; 4 × 4 × (100 + 1,000) | 17,600 | Reference; must reproduce the Stage 2 run's choices |

**Gate.** Per profile, over the 80 validation scenarios and the stored
labels: ML stays open if the `baud-rate` design's mean regret is at least
0.1 dB, or if one of its choices has an invalid label. Otherwise ML is
closed for that profile. Every profile closed means: stop ML.

**Reported, not deciding:** p95 and maximum, scenarios above 0.2 and 0.5 dB,
each family, 95% t-intervals over scenarios, the paired gap to
`four-setting` (what A/2 is worth), top-5 regret, and, from the truth, the
errors of the fitted offsets and of the half-UI samples.

### Diagnostic (`v2-stage5-ml-gate-v1`)

`python -m serdes_sim.ctle_v2_ml_gate` reads the Stage 1b run and the Stage 2
labels, builds the prior from the prior links, and runs the four designs on
every validation scenario. `--check-selector` compares the `four-setting`
choices with the Stage 2 selector run (the selector is deterministic, so
all must match).

| File | Content |
|---|---|
| `report.md` | The gate and its decision, every design per profile and family, the estimates against the truth, the prior, the Stage 2 check |
| `summary.json` | Every number in the report, plus the worker time per scenario |
| `choices.csv` | One row per profile, scenario and design: the choice, its regret, top-5 regret, the gap to `four-setting`, rank correlation, bias, lock error, half-UI and offset errors |
| `prior.json` | The prior: spectra, λ, offsets (T/2 samples and UI), model errors, the prior link IDs |
| `manifest.json` | Versions, label runs, the designs and their symbols, the prior's summary, the gate |

Each finished scenario is kept in `<output>.checkpoint/`
([checkpoints](#checkpoints-and-resume)).

### Probe (`v2-baud-rate-probe-v1`)

`python -m serdes_sim.ctle_v2_baud_rate_probe` runs the same four designs on
new continuous links (seed 7300, `probe-01`, ...) and scores each choice
against the oracle (the figure of merit with the true pulses and noise). It
needs no labels, so it can run on links the gate never sees. It refuses
links whose seeds belong to the validation, calibration or prior links.

- Regret here is the estimation error only. The figure of merit's own model
  error (below 0.003 dB in Stage 2) is not in it.
- `--scales 1,2,4` also runs every design with 2× and 4× longer records
  (`four-setting-x2`, ...), for the later P4 step.
- Outputs: `probe.csv` (one row per profile, link and design), `prior.json`,
  `manifest.json`, `summary.json` and `report.md`; checkpoints as above.

It rewrites a rough probe by the user on the production code. It differs
in four ways:

- the prior's scale λ is fitted (the rough probe used 1; on 16 outside
  links the fit gave 547 for Mueller–Müller and 574 for bang-bang);
- the variances use each setting's own counts and levels, A's noise and a
  measured model error;
- the priors are per clock rule;
- the half-UI error is scored against the noise-free truth, not the A/2
  fit.

### Run time

On the 4-core, 8-thread laptop with 6 workers (2027-01-01):

| Run | Tasks | Time | Per task (mean / median / max) |
|---|---|---|---|
| Probe | 24 links | 21 minutes | 301 / 218 / 703 s |
| Gate | 80 scenarios | 67 minutes | 295 / 171 / 1,181 s |

Each worker first builds the catalog's noise model (about 2 minutes, once).

### Result (2027-01-01)

**Every profile closed: stop ML** (plan §9.2, with the full table).

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| `baud-rate` mean regret (dB) | 0.028 | 0.047 | 0.048 | 0.083 |
| 95% interval | 0.018–0.038 | 0.033–0.061 | 0.033–0.062 | 0.059–0.108 |
| Paired gap to `four-setting` | 0.004 | 0.010 | 0.013 | 0.023 |
| `a-only` | 0.269 | 0.292 | 0.381 | 0.106 |

- No choice had an invalid label; `four-setting` repeated the Stage 2 run
  in 320 of 320 choices.
- The joint fit's half-UI error (median, over A's cursor squared) is
  1.0e-3 (MM) and 1.7e-3 (BB), against 1.7e-2 and 1.1e-2 for `a-only`; its
  mean offset errors are within one lock step (0.005–0.015 UI).
- The probe (24 links, oracle-scored) gave 0.025 / 0.039 / 0.028 / 0.052 dB
  for `baud-rate`; the frozen settings were not changed.

## Out of scope

ADC quantization, clipping, CDR loop dynamics and nonlinear blocks remain out
of scope, as in V1.
