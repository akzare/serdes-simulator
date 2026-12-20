# Model and limits

## The simulated chain

```mermaid
flowchart LR
    A[random bits] --> B[PAM4 Gray mapping<br/>levels -3 -1 +1 +3]
    B --> C[pulse response<br/>channel, optional TX FIR and CTLE]
    C --> D[add noise<br/>white, or CTLE-colored]
    D --> E[FFE<br/>trained on separate data]
    E --> F{detector}
    F --> G[slicer + DFE]
    F --> H[MLSE / Viterbi]
    G --> I[bit errors, BER, 95% interval]
    H --> I
    I --> J[RS 544,514: wrong symbols per codeword]
```

Everything runs at **one sample per symbol** (the pulse response is the channel's response to one symbol, sampled once per UI). The oversampled channel appears only where it must: when a pulse response is extracted, when a CTLE is applied, and when an eye diagram is drawn.

## What each stage assumes

| Stage | Assumption | Consequence |
|---|---|---|
| Channel | linear and time-invariant; one thru path | no crosstalk, no nonlinearity, no temperature or aging |
| Driver | ideal one-UI rectangle | no transmitter bandwidth, slew rate, or jitter |
| Sampler | ideal point sampling at the best phase | no sampler bandwidth, aperture, or phase error; no clock recovery |
| Noise | Gaussian, white at the oversampled input, optionally shaped by the CTLE | no crosstalk, no power-supply noise, no signal-dependent noise |
| CTLE | one zero, two poles, ideal analog filter | no CTLE nonlinearity or finite gain-bandwidth |
| FFE / DFE | floating point, trained on a separate random sequence | no input quantization, no adaptation noise unless you choose NLMS |
| Adaptation | batch least squares (`ls`) or normalized LMS (`nlms`) | least squares is an *ideal reference*, not a hardware algorithm |
| MLSE | known response (a chosen target or an estimate), full-length traceback | no truncation, no quantized path metrics |
| Slicing | decision-directed trackers assume the levels move slowly compared with the adaptation time and that the first decisions are mostly right | cannot acquire from far away; start from a block estimate (notebook 7) |
| Hybrid receiver | training uses transmitted symbols; scoring is out of sample; the detector response is estimated or given | no blind training; MLSE limited to four memory taps (256 states) |
| FEC | RS(544, 514) over GF(2^10), t = 15 | the code parameters need checking against the standard; no interleaving or framing |

## Where results can mislead

1. **A BER from few errors is a guess.** Quote the interval, and treat zero errors as an upper bound (`docs/VALIDATION.md`, notebook 3).
2. **BER is not FEC performance.** Error patterns decide how many codewords fail; the independent-error mapping can be wrong by an order of magnitude (notebook 5).
3. **Least-squares training flatters adaptation.** It shows what a receiver *structure* can do. Notebook 4 shows what a simple adaptive algorithm costs.
4. **The CTLE tuner optimizes inside its noise model.** Its prediction matches simulation of the same model to a fraction of a percent; it says nothing about crosstalk or a bandwidth-limited front end. With wideband input noise a CTLE that rolls off early can score well on an easy channel merely by averaging noise, so use `min_peaking_db=0` to search only equalizing CTLEs.
5. **Peak-distortion analysis is a worst case.** A closed worst-case eye does not mean a failing link; a long random sequence almost never produces the worst pattern.
6. **Optional external channel.** The IEEE 802.3ck thru file is a user-supplied local input, not included or covered by measured-data golden values. Conclusions about *which receiver is best* are conclusions about the simulated channel and noise level.

## Not modeled (roadmap)

Sampling jitter and clock recovery, crosstalk aggressors, transmitter equalization optimization, an input ADC model, closed-loop adaptation with quantized coefficients, NRZ signaling, transmission-line models (RLGC / ABCD), and RF PA/DPD modeling (kept in a separate legacy notebook because it is outside wireline SerDes scope).
