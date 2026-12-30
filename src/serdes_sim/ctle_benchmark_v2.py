"""Candidate evaluator for the v2 benchmark profiles (V2 plan, Stages 1a and 1b).

The v1 evaluator (``ctle_benchmark.py``) stays unchanged so v1 results remain
reproducible. This module evaluates the v2 catalogs (``ctle_cascade_v2.py``)
and changes the receiver model as the V2 plan (section 5.1) and the v1 audit
require. Stage 1a (profile ml-equalizer-3stage-sim-v2) added:

* receiver profiles P1-P4: three FFE lengths and one short FFE + 4-tap DFE;
* an AFE bandwidth limit on the signal, the input noise and the crosstalk;
* white noise added after the CTLE (sigma_post), not only at the input;
* NEXT and FEXT crosstalk that passes through the victim's CTLE, so peaking
  changes how much crosstalk reaches the sampler (fixes audit item A1);
* a declared clock-recovery rule: Mueller-Mueller (MM) or bang-bang (BB) lock
  at 1/64-UI resolution, instead of "sample each candidate at its own peak"
  (fixes audit item A2);
* a pulse window of 200 UI, long enough for the shelf stage's tail;
* CMIS-style LTP, the average of the two neighboring peaks (audit item A6).

Stage 1b (profile ml-equalizer-3stage-sim-v2b) adds the rest of section 5.1,
each as an optional scenario term that is off by default:

* reflections at fractional-UI delays (FractionalEcho), which create notches;
* a transmitter with a 3-tap FFE, level mismatch (RLM) and TX noise
  (TransmitterImpairment);
* sigma_HF, noise generated at the output of the high-frequency CTLE stage;
* a clock-frequency offset of the crosstalk aggressors, so their sampling
  phase drifts instead of staying at 0.37 UI;
* random jitter (RJ) of the sampling instant;
* PVT corners of the CTLE and AFE (CtleCorner).

With every new term off, a scenario gives exactly the Stage 1a result.

Signal model, one symbol-spaced sample per UI at the locked sampling phase:

    rx[n] = sum_j pulse[j] * x[n - j]                 (victim signal and ISI)
          + (w_in * noise_taps)[n]                    (input noise through CTLE + AFE)
          + (w_hf * hf_taps)[n]                       (noise from the HF stage's output)
          + w_post[n]                                 (noise added after the CTLE)
          + sum_j xt_pulse[j] * b[n - j]              (each crosstalk aggressor)
          + tau[n] * sum_j slope[j] * x[n - j]        (random jitter, to first order)

where x is the transmitted level stream (the PAM4 levels -3, -1, +1, +3, with
the RLM inner levels and TX noise if declared), b are independent aggressor
level streams, w_in, w_hf and w_post are white Gaussian streams, tau is the
random sampling-time error and slope is the pulse's time derivative. The TX
FFE and the reflections are part of the channel, so they are inside pulse.
Every candidate in a scenario reuses the same streams (common random numbers,
as in v1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import oaconvolve

from .adapt import LmsResult, decision_delay, estimate_scale, lms_ffe_dfe
from .channel import add_delayed_echo, add_fractional_echoes, lossy_channel_impulse
from .ctle_benchmark import EchoImpairment
from .ctle_cascade_v2 import (
    CATALOG_VERSION_V2,
    CATALOG_VERSION_V2B,
    DEFAULT_AFE_BANDWIDTH,
    DEFAULT_SHELF_ZERO,
    CtleCorner,
    CtleV2Candidate,
    afe_analog,
    analog_response,
    candidate_response,
    filtered_impulse,
    noise_shaping_taps_v2,
    rectangle_pulse,
)
from .equalizers import ffe_output, slice_pam4
from .eye import HistogramLtp, electrical_eye_snr_db, histogram_ltp, soft_level_stats
from .signal import LEVELS, symbols_to_levels
from .tx import apply_symbol_spaced_fir, three_tap_tx

# Written into every v2 result so it cannot be confused with v1 output.
BENCHMARK_ID_V2 = CATALOG_VERSION_V2

# The Stage 1b profile: the 1715-candidate catalog and the Stage 1b scenario terms.
BENCHMARK_ID_V2B = CATALOG_VERSION_V2B

# Largest random-jitter rms accepted, in UI. Jitter is modeled to first order
# (sample + time error x slope), which is accurate only for small errors; the V2
# plan's range is 0-0.02 UI.
MAX_JITTER_RMS_UI = 0.1

# Largest aggressor clock-frequency offset accepted, in ppm (parts per million).
# Ethernet clocks are within +-100 ppm, so two of them differ by up to 200 ppm.
MAX_FREQUENCY_OFFSET_PPM = 1000.0

# Clock-recovery rules this evaluator understands (see lock_sampling_phase).
TIMING_RULES = ("mm", "bb", "peak")

# Equalizer trainers: "nlms" is the benchmark label definition (as in v1);
# "ls" is the converged block least-squares solution, used for fast diagnostics.
TRAINERS = ("nlms", "ls")


@dataclass(frozen=True)
class ReceiverProfile:
    """Receiver equalizer and clock-recovery rule (V2 plan, profiles P1-P4)."""

    name: str  # short label written into results, e.g. "P1"
    ffe_pre: int  # FFE taps before the main tap (cancel pre-cursor ISI)
    ffe_post: int  # FFE taps after the main tap (cancel post-cursor ISI)
    dfe_taps: int = 0  # decision-feedback taps (0 = FFE only)
    timing: str = "mm"  # clock-recovery rule: "mm", "bb" or "peak"

    def __post_init__(self) -> None:
        # Tap counts must be non-negative integers (booleans are rejected).
        for value in (self.ffe_pre, self.ffe_post, self.dfe_taps):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError("tap counts must be non-negative integers")
        # Only the clock-recovery rules implemented below are allowed.
        if self.timing not in TIMING_RULES:
            raise ValueError(f"timing must be one of {TIMING_RULES}")


# The four pre-registered profiles. P1-P3 model an ADC receiver with a baud-rate
# (MM) clock recovery; P4 models a mixed-signal receiver with a DFE and a 2x
# oversampled bang-bang clock recovery (Liu et al.).
RECEIVER_PROFILES = {
    "P1": ReceiverProfile("P1", ffe_pre=1, ffe_post=4, dfe_taps=0, timing="mm"),
    "P2": ReceiverProfile("P2", ffe_pre=2, ffe_post=8, dfe_taps=0, timing="mm"),
    "P3": ReceiverProfile("P3", ffe_pre=3, ffe_post=12, dfe_taps=0, timing="mm"),
    "P4": ReceiverProfile("P4", ffe_pre=1, ffe_post=2, dfe_taps=4, timing="bb"),
}


@dataclass(frozen=True)
class CrosstalkImpairment:
    """Near-end (NEXT) and far-end (FEXT) crosstalk from two independent aggressors.

    Levels are rms values at the receiver input, after the AFE and before the
    CTLE, in PAM4 level units (the victim's levels are -3, -1, +1, +3). Coupling
    shapes:

    * NEXT: first-order high-pass (j f/fc) / (1 + j f/fc), corner fc = next_corner;
    * FEXT: (j f / 0.5) times the victim channel, because far-end crosstalk
      couples along the line and is attenuated like the victim.

    The aggressors are sampled phase_offset_ui after the victim's sampling
    instant, because their clocks are not synchronized with the victim's.

    frequency_offset_ppm (Stage 1b) lets the aggressors' clock run that many
    parts per million faster (positive) or slower (negative) than the
    victim's. Their sampling phase then drifts by frequency_offset_ppm * 1e-6
    UI per symbol, starting at phase_offset_ui, and passes through every
    phase. Each time it crosses a whole UI the aggressor slips by one symbol.
    0 keeps the fixed phase of Stage 1a.
    """

    next_rms: float = 0.0  # NEXT rms at the receiver input (level units)
    fext_rms: float = 0.0  # FEXT rms at the receiver input (level units)
    phase_offset_ui: float = 0.37  # aggressor sampling offset in UI, 0 <= offset < 1
    next_corner: float = 0.25  # NEXT high-pass corner in cycles/UI
    frequency_offset_ppm: float = 0.0  # aggressor clock offset in ppm (0 = fixed phase)

    def __post_init__(self) -> None:
        values = (self.next_rms, self.fext_rms, self.phase_offset_ui, self.next_corner, self.frequency_offset_ppm)
        # All parameters must be real numbers.
        if not np.isfinite(values).all():
            raise ValueError("crosstalk parameters must be finite")
        # rms levels cannot be negative, and at least one aggressor must be active.
        if self.next_rms < 0 or self.fext_rms < 0:
            raise ValueError("crosstalk rms levels must be non-negative")
        if self.next_rms == 0 and self.fext_rms == 0:
            raise ValueError("at least one crosstalk rms level must be positive")
        # The offset is a fraction of one UI.
        if not 0 <= self.phase_offset_ui < 1:
            raise ValueError("phase_offset_ui must satisfy 0 <= offset < 1")
        # The high-pass corner must be a positive frequency.
        if self.next_corner <= 0:
            raise ValueError("next_corner must be positive")
        # A clock offset beyond any real oscillator tolerance is rejected.
        if abs(self.frequency_offset_ppm) > MAX_FREQUENCY_OFFSET_PPM:
            raise ValueError(f"frequency_offset_ppm must be within +-{MAX_FREQUENCY_OFFSET_PPM:g}")


@dataclass(frozen=True)
class FractionalEcho:
    """One reflection: a copy of the channel response, scaled by rho and delayed by delay_ui.

    Two impedance discontinuities (a connector, a via, a package) send part of
    the signal back and forth once, so it arrives a second time: delay_ui
    later (the round trip between them) and scaled by rho (the product of
    their reflection coefficients, sign included). The delay can be any number
    of UI, so the echo's notches can fall anywhere in the band. V2 plan,
    section 7.1: delays of 2-30 UI and |rho| up to 0.15.
    """

    rho: float  # echo amplitude relative to the direct path
    delay_ui: float  # delay after the direct path, in UI (may be fractional)

    def __post_init__(self) -> None:
        # NaN or infinite values would make the channel meaningless.
        if not np.isfinite((self.rho, self.delay_ui)).all():
            raise ValueError("echo values must be finite")
        # A passive reflection is weaker than the direct path.
        if abs(self.rho) >= 1:
            raise ValueError("echo rho must satisfy abs(rho) < 1")
        # The echo arrives after the direct path.
        if self.delay_ui <= 0:
            raise ValueError("echo delay_ui must be positive")


@dataclass(frozen=True)
class TransmitterImpairment:
    """Transmitter settings and defects: a 3-tap FFE, level mismatch (RLM) and TX noise.

    * **FFE:** symbol slot n sends ffe_pre * a[n+1] + main * a[n] + ffe_post *
      a[n-1], where main = 1 - |ffe_pre| - |ffe_post| (tx.three_tap_tx: the
      peak swing is fixed). The side taps are normally negative (de-emphasis).
    * **RLM** (ratio of level mismatch, IEEE 802.3): the inner levels are sent
      at -rlm and +rlm instead of -1 and +1, while the outer levels stay at
      -3 and +3. With ES = rlm / 3 this is the 802.3 definition
      RLM = min(3 ES, 2 - 3 ES). The middle eye is then rlm times its
      nominal height, the way COM's RLM factor scales the worst eye.
      Planning range 0.92-1.0.
    * **TX noise:** white Gaussian noise added to every transmitted symbol
      value, snr_db below the mean power of the four transmitted levels. It
      reaches the sampler through the same pulse response as the signal (FFE
      included), as in COM (SNR_TX; planning range 29-33 dB). None means no
      TX noise.

    The receiver knows none of this: it still trains on, and slices, the
    nominal levels -3, -1, +1, +3.
    """

    ffe_pre: float = 0.0  # pre-cursor tap (multiplies the next symbol)
    ffe_post: float = 0.0  # post-cursor tap (multiplies the previous symbol)
    rlm: float = 1.0  # inner levels at -rlm and +rlm (1.0 = ideal levels)
    snr_db: float | None = None  # TX signal-to-noise ratio in dB (None = no TX noise)

    def __post_init__(self) -> None:
        # NaN or infinite values would make the transmitter meaningless.
        if not np.isfinite((self.ffe_pre, self.ffe_post, self.rlm)).all():
            raise ValueError("transmitter values must be finite")
        # The side taps must leave a positive main tap (three_tap_tx checks it).
        three_tap_tx(self.ffe_pre, self.ffe_post)
        # rlm = 1 is ideal; below 1 the inner levels move toward the middle.
        if not 0 < self.rlm <= 1:
            raise ValueError("rlm must satisfy 0 < rlm <= 1")
        # A TX SNR, if given, is a finite number of dB (a boolean is not).
        if self.snr_db is not None and (isinstance(self.snr_db, bool) or not np.isfinite(self.snr_db)):
            raise ValueError("snr_db must be None or a finite number")

    @property
    def ffe_taps(self) -> np.ndarray:
        """The FFE taps [pre, main, post], with |pre| + main + |post| = 1."""
        taps, _cursor = three_tap_tx(self.ffe_pre, self.ffe_post)
        return taps

    @property
    def has_ffe(self) -> bool:
        """True if the FFE is not the identity (a side tap is not zero)."""
        return self.ffe_pre != 0 or self.ffe_post != 0

    @property
    def levels(self) -> np.ndarray:
        """The four transmitted levels for symbols 0..3: -3, -rlm, +rlm, +3."""
        return np.array([-3.0, -self.rlm, self.rlm, 3.0])

    @property
    def noise_sigma(self) -> float:
        """Standard deviation of the TX noise per symbol, in level units (0 without TX noise)."""
        if self.snr_db is None:
            return 0.0
        # Mean power of the four equally likely transmitted levels (5.0 for ideal levels).
        power = float(np.mean(self.levels**2))
        # SNR = power / sigma**2, so sigma = sqrt(power) * 10**(-SNR/20).
        return float(np.sqrt(power) * 10 ** (-self.snr_db / 20))


@dataclass(frozen=True)
class CtleScenarioV2:
    """One channel and noise condition of the v2 benchmark.

    The fields after crosstalk are the Stage 1b terms. Their defaults switch
    them off, which gives exactly the Stage 1a scenario.
    """

    loss_db: float  # channel loss at Nyquist (0.5 cycles/UI) in dB
    skin_fraction: float  # share of that loss from the sqrt(f) skin-effect term
    sigma_in: float  # input-noise std per oversampled sample (level units), as v1 noise_sigma
    sigma_post: float  # std of white noise added after the CTLE, at the sampler (level units)
    seed: int  # root seed of every random stream of this scenario
    echo: EchoImpairment | None = None  # optional integer-UI reflection (v1 model)
    crosstalk: CrosstalkImpairment | None = None  # optional NEXT/FEXT aggressors
    reflections: tuple[FractionalEcho, ...] = ()  # Stage 1b: echoes at fractional delays
    transmitter: TransmitterImpairment | None = None  # Stage 1b: TX FFE, RLM, TX noise
    sigma_hf: float = 0.0  # Stage 1b: noise std per oversampled sample at the HF stage's output
    jitter_rms_ui: float = 0.0  # Stage 1b: random jitter of the sampling instant, rms in UI
    corner: CtleCorner | None = None  # Stage 1b: PVT corner of the CTLE and AFE (None = nominal)

    def __post_init__(self) -> None:
        values = (self.loss_db, self.skin_fraction, self.sigma_in, self.sigma_post, self.sigma_hf, self.jitter_rms_ui)
        # NaN or infinite parameters would make the simulation meaningless.
        if not np.isfinite(values).all():
            raise ValueError("scenario values must be finite")
        # Loss is attenuation, so it cannot be negative.
        if self.loss_db < 0:
            raise ValueError("loss_db must be non-negative")
        # skin_fraction is a share of the loss.
        if not 0 <= self.skin_fraction <= 1:
            raise ValueError("skin_fraction must be between 0 and 1")
        # Standard deviations cannot be negative.
        if self.sigma_in < 0 or self.sigma_post < 0 or self.sigma_hf < 0:
            raise ValueError("noise standard deviations must be non-negative")
        # Jitter is modeled to first order, which holds only for small time errors.
        if not 0 <= self.jitter_rms_ui <= MAX_JITTER_RMS_UI:
            raise ValueError(f"jitter_rms_ui must be between 0 and {MAX_JITTER_RMS_UI} UI")
        # The seed must be a non-negative integer (booleans are rejected).
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        # Optional impairments must have the right types.
        if self.echo is not None and not isinstance(self.echo, EchoImpairment):
            raise ValueError("echo must be an EchoImpairment")
        if self.crosstalk is not None and not isinstance(self.crosstalk, CrosstalkImpairment):
            raise ValueError("crosstalk must be a CrosstalkImpairment")
        # Reflections: a tuple (so the scenario stays hashable) of FractionalEcho values.
        if not isinstance(self.reflections, tuple) or not all(
            isinstance(echo, FractionalEcho) for echo in self.reflections
        ):
            raise ValueError("reflections must be a tuple of FractionalEcho")
        # Two reflection models at once would be ambiguous: use one or the other.
        if self.echo is not None and self.reflections:
            raise ValueError("use either echo (v1 integer-UI model) or reflections, not both")
        if self.transmitter is not None and not isinstance(self.transmitter, TransmitterImpairment):
            raise ValueError("transmitter must be a TransmitterImpairment")
        if self.corner is not None and not isinstance(self.corner, CtleCorner):
            raise ValueError("corner must be a CtleCorner")


@dataclass(frozen=True)
class CtleBenchmarkV2Config:
    """Numerical settings of the v2 evaluator. Changing them changes the benchmark."""

    samples_per_ui: int = 16  # oversampling of the simulated waveform
    channel_fft_size: int = 4096  # channel impulse length in samples (256 UI, as in v1)
    filter_fft_size: int = 8192  # FFT length for receiver filtering (512 UI, holds the 213-UI pulse window)
    timing_resolution: int = 64  # samples per UI used for clock recovery
    adaptation_symbols: int = 50_000  # equalizer training symbols per candidate
    measurement_symbols: int = 50_000  # eye-SNR measurement symbols per candidate
    pulse_pre: int = 4  # pre-cursor taps kept in the symbol-spaced pulse
    pulse_post: int = 200  # post-cursor taps kept (long enough for the shelf tail)
    trainer: str = "nlms"  # "nlms" (benchmark label) or "ls" (fast, converged)
    nlms_mu: float = 0.01  # NLMS step size, as in v1
    noise_taps: int = 256  # length of the input-noise shaping FIR
    noise_fft_size: int = 4096  # frequency grid for the folded noise PSD
    afe_bandwidth: float | None = DEFAULT_AFE_BANDWIDTH  # AFE -3 dB point, cycles/UI
    shelf_zero: float = DEFAULT_SHELF_ZERO  # shelf zero frequency, cycles/UI
    lead_ui: int = 8  # delay added before filtering so responses start near zero
    crosstalk_pre: int = 8  # crosstalk taps kept before the crosstalk peak

    def __post_init__(self) -> None:
        counts = (
            self.samples_per_ui,
            self.channel_fft_size,
            self.filter_fft_size,
            self.timing_resolution,
            self.adaptation_symbols,
            self.measurement_symbols,
            self.noise_taps,
            self.noise_fft_size,
        )
        # Every count must be a positive integer.
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in counts):
            raise ValueError("sample counts and tap counts must be positive integers")
        # The fine timing grid must contain the waveform grid an integer number of times.
        if self.timing_resolution % self.samples_per_ui:
            raise ValueError("timing_resolution must be a multiple of samples_per_ui")
        # FFT lengths must be even, and filtering needs room for the channel response.
        if self.channel_fft_size % 2 or self.filter_fft_size % 2 or self.noise_fft_size % 2:
            raise ValueError("FFT sizes must be even")
        if self.filter_fft_size < self.channel_fft_size:
            raise ValueError("filter_fft_size must be at least channel_fft_size")
        if self.noise_taps > self.noise_fft_size:
            raise ValueError("noise_taps must not exceed noise_fft_size")
        # Pulse and crosstalk windows cannot be negative.
        if min(self.pulse_pre, self.pulse_post, self.crosstalk_pre, self.lead_ui) < 0:
            raise ValueError("window sizes and lead_ui must be non-negative")
        # Only the implemented trainers are allowed.
        if self.trainer not in TRAINERS:
            raise ValueError(f"trainer must be one of {TRAINERS}")
        # NLMS is stable only for 0 < mu < 2.
        if not 0 < self.nlms_mu < 2:
            raise ValueError("nlms_mu must satisfy 0 < nlms_mu < 2")
        # The AFE may be switched off (None); otherwise it needs a positive bandwidth.
        if self.afe_bandwidth is not None and not (np.isfinite(self.afe_bandwidth) and self.afe_bandwidth > 0):
            raise ValueError("afe_bandwidth must be None or finite and positive")
        if not (np.isfinite(self.shelf_zero) and self.shelf_zero > 0):
            raise ValueError("shelf_zero must be finite and positive")


@dataclass(frozen=True)
class CandidateEvaluationV2:
    """Measured outcome of one candidate in one scenario."""

    candidate_id: str  # e.g. "ctle-S2-L0-M3-H4"
    per_eye_snr_db: tuple[float, float, float]  # CMIS electrical SNR of the three eyes
    minimum_eye_snr_db: float  # the selection score: worst of the three eyes
    training_mse: float  # mean squared training error (last 10% for NLMS)
    sampling_offset_ui: float  # locked sampling instant minus the pulse peak, in UI
    timing_locked: bool  # False if the clock rule found no lock point near the peak
    decision_errors: int  # symbol decision errors in the measurement window
    measured_symbols: int  # symbols in the measurement window
    valid: bool = True  # False if the measurement could not be computed
    invalid_reason: str | None = None  # why it is invalid
    ltp: HistogramLtp | None = None  # CMIS-style histogram LTP guardrail


@dataclass(frozen=True)
class CoarseToFineResultV2:
    """Result of the coarse-to-fine baseline search."""

    best: CandidateEvaluationV2  # the selected candidate
    evaluations: tuple[CandidateEvaluationV2, ...]  # every candidate measured, by ID
    coarse_evaluations: int  # how many of them were coarse-grid points


@dataclass(frozen=True)
class PreparedScenarioV2:
    """Everything a scenario shares across candidates: channel and random streams."""

    scenario: CtleScenarioV2
    channel_impulse: np.ndarray = field(repr=False)  # oversampled victim channel
    next_source: np.ndarray | None = field(repr=False)  # scaled NEXT coupling impulse
    fext_source: np.ndarray | None = field(repr=False)  # scaled FEXT coupling impulse
    adaptation_symbols: np.ndarray = field(repr=False)  # victim symbols for training
    measurement_symbols: np.ndarray = field(repr=False)  # victim symbols for measurement
    streams: dict = field(repr=False)  # noise and aggressor streams, by name
    # Transmitted level streams, by part ("adaptation", "measurement"): the nominal
    # levels, or the RLM levels plus TX noise when the scenario declares a transmitter.
    transmitted: dict = field(repr=False)


def input_noise_sigma(
    rms_after_afe: float,
    samples_per_ui: int,
    afe_bandwidth: float | None = DEFAULT_AFE_BANDWIDTH,
    n_fft: int = 4096,
) -> float:
    """Return the sigma_in that gives input noise of `rms_after_afe` after the AFE.

    The scenario's sigma_in is the std of white noise per oversampled sample,
    spread evenly over -sps/2 <= f < sps/2 cycles/UI. The AFE passes only part
    of that band. By Parseval, the noise variance after a filter is
    sigma_in**2 * mean(|H_afe(f)|**2) over that band, so

        sigma_in = rms_after_afe / sqrt(mean(|H_afe(f)|**2)).

    This lets scenarios declare noise as an rms after the receiver's bandwidth
    limit (for example in millivolts), the way it is specified and measured.
    """
    if not (np.isfinite(rms_after_afe) and rms_after_afe >= 0):
        raise ValueError("rms_after_afe must be finite and non-negative")
    if samples_per_ui < 1 or n_fft < 2 or n_fft % 2:
        raise ValueError("samples_per_ui must be positive and n_fft even")
    # Without an AFE the noise passes unfiltered, so sigma_in is the rms itself.
    if afe_bandwidth is None:
        return float(rms_after_afe)
    # FFT grid covering the whole oversampled band, in cycles/UI.
    frequencies = np.fft.fftfreq(n_fft, d=1.0 / samples_per_ui)
    # Power gain of the AFE for white noise: the mean of |H|^2 over the band.
    power_gain = np.mean(np.abs(analog_response(*afe_analog(float(afe_bandwidth)), frequencies)) ** 2)
    # Undo that gain so the noise has the requested rms after the AFE.
    return float(rms_after_afe / np.sqrt(power_gain))


def lock_sampling_phase(pulse_fine: np.ndarray, resolution: int, rule: str) -> tuple[int, bool]:
    """Return the sampling instant chosen by a clock-recovery rule, as a fine-grid index.

    pulse_fine is the victim's response to one symbol at `resolution` samples per UI.
    Rules (T = one UI):

    * "peak": sample at the largest value of the pulse (the v1 rule);
    * "mm": Mueller-Mueller baud-rate lock, where the pulse one UI before and one
      UI after the sampling instant are equal: p(t - T) = p(t + T);
    * "bb": bang-bang (edge-sampler) lock. The edge samplers sit half a UI from
      the data sampler and lock on the mean zero crossing, which for a
      -3 -> +3 transition gives p(t - T/2) = p(t + T/2).

    Only lock points within half a UI of the peak are accepted. If none exists,
    the instant with the smallest mismatch is returned and the flag is False.
    """
    if rule not in TIMING_RULES:
        raise ValueError(f"rule must be one of {TIMING_RULES}")
    # Index of the pulse maximum.
    peak = int(np.argmax(pulse_fine))
    # The peak rule needs no search.
    if rule == "peak":
        return peak, True
    # Distance between the two compared samples: one UI (MM) or half a UI (BB).
    offset = resolution if rule == "mm" else resolution // 2
    # Candidate instants: every fine-grid point within +/- half a UI of the peak.
    instants = np.arange(peak - resolution // 2, peak + resolution // 2 + 1)
    # Drop instants whose comparison samples fall outside the array.
    inside = (instants - offset >= 0) & (instants + offset < pulse_fine.size)
    instants = instants[inside]
    if instants.size == 0:
        return peak, False
    # Mismatch g(t) = p(t - offset) - p(t + offset); the lock point is where g = 0.
    mismatch = pulse_fine[instants - offset] - pulse_fine[instants + offset]
    # Positions where g changes sign between two neighboring grid points.
    crossings = np.nonzero(np.signbit(mismatch[:-1]) != np.signbit(mismatch[1:]))[0]
    if crossings.size == 0:
        # No zero crossing near the peak: report the best compromise, not locked.
        return int(instants[np.argmin(np.abs(mismatch))]), False
    # If several crossings exist, use the one closest to the peak.
    nearest = crossings[np.argmin(np.abs(instants[crossings] - peak))]
    # Of the two grid points around the crossing, keep the one with smaller |g|.
    if abs(mismatch[nearest]) <= abs(mismatch[nearest + 1]):
        return int(instants[nearest]), True
    return int(instants[nearest + 1]), True


def sample_symbol_spaced(pulse_fine: np.ndarray, instant: int, resolution: int, n_pre: int, n_post: int) -> np.ndarray:
    """Sample the fine pulse once per UI around `instant`: taps[n_pre] = pulse_fine[instant].

    Samples outside the array are zero. The returned taps hold n_pre
    pre-cursors, the main cursor, and n_post post-cursors.
    """
    # Fine-grid positions of the symbol-spaced samples, one UI apart.
    positions = instant + resolution * np.arange(-n_pre, n_post + 1)
    # Start from zeros, then copy the samples that exist.
    taps = np.zeros(positions.size)
    valid = (positions >= 0) & (positions < pulse_fine.size)
    taps[valid] = pulse_fine[positions[valid]]
    return taps


def pulse_slope(pulse_fine: np.ndarray, instant: int, resolution: int, n_pre: int, n_post: int) -> np.ndarray:
    """Time derivative of the pulse at the symbol-spaced sampling instants, in level units per UI.

    Same taps as sample_symbol_spaced (n_pre pre-cursors, the main cursor,
    n_post post-cursors), but each one is the slope of the pulse there: a
    central difference over one fine step (1/resolution UI) on each side.
    Random jitter uses it: sampling tau UI late changes a sample by about
    tau times this slope.
    """
    # The pulse one fine step after and one fine step before every sampling instant.
    later = sample_symbol_spaced(pulse_fine, instant + 1, resolution, n_pre, n_post)
    earlier = sample_symbol_spaced(pulse_fine, instant - 1, resolution, n_pre, n_post)
    # The two samples are 2 fine steps = 2/resolution UI apart.
    return (later - earlier) * (resolution / 2.0)


def ls_train(rx, ref_levels, n_pre: int, n_post: int, cursor: int, n_fb: int = 0, skip: int = 0) -> LmsResult:
    """Block least-squares FFE (+ DFE) training; the same solution as adapt.ls_ffe_dfe.

    Builds the design matrix with sliding windows instead of a Python loop.
    The DFE part uses the known training symbols (ideal feedback).
    """
    rx = np.asarray(rx, dtype=float)
    ref = np.asarray(ref_levels, dtype=float)
    # Total FFE taps and the delay between a symbol and its equalized estimate.
    n_ffe = n_pre + 1 + n_post
    delay = decision_delay(cursor, n_pre)
    # First usable output sample: the FFE window must be full, the DFE needs
    # n_fb earlier symbols, and the first `skip` symbols are dropped.
    first = max(delay, n_ffe - 1, delay + skip, n_fb + delay)
    # One past the last usable output sample.
    last = min(rx.size, ref.size + delay)
    if last - first < n_ffe + n_fb + 1:
        raise ValueError("not enough training samples")
    # windows[i] = rx[i : i + n_ffe]; row for output n is rx[n - n_ffe + 1 : n + 1]
    # reversed, so column k multiplies rx[n - k] (the adapt.py convention).
    windows = sliding_window_view(rx, n_ffe)
    design = windows[first - n_ffe + 1 : last - n_ffe + 1][:, ::-1]
    if n_fb:
        # Symbol index m = n - delay; DFE column j multiplies ref[m - 1 - j].
        past = sliding_window_view(ref, n_fb)
        feedback = past[first - delay - n_fb : last - delay - n_fb][:, ::-1]
        design = np.hstack([design, feedback])
    # Desired output: the transmitted level of symbol m.
    goal = ref[first - delay : last - delay]
    # Least-squares solution of design @ taps = goal.
    solution, *_ = np.linalg.lstsq(design, goal, rcond=None)
    # Residual per training row, kept as the "squared error" history.
    residual = goal - design @ solution
    return LmsResult(ffe=solution[:n_ffe], fb=solution[n_ffe:], squared_error=residual**2)


def run_dfe(y_ffe, fb_taps, true_symbols, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Decision-feedback equalization; exactly equal to equalizers.decision_feedback.

    y_ffe[m] is the FFE output aligned to symbol m. The DFE adds
    sum_j fb[j] * d[m - 1 - j] (d = past decided levels, zero before the start)
    and slices. Speed-up, with an identical result: first assume every past
    decision is correct (vectorized). Wherever that gives a wrong decision, the
    real DFE could propagate the error, so re-run it sample by sample from there
    until n_fb correct decisions in a row make its state equal the ideal one.
    Returns (soft samples, decided symbol indices).
    """
    y_ffe = np.asarray(y_ffe, dtype=float)
    fb = np.asarray(fb_taps, dtype=float)
    true_symbols = np.asarray(true_symbols)
    n = y_ffe.size
    n_fb = fb.size
    # Without feedback taps the DFE is just a slicer.
    if n_fb == 0:
        return y_ffe.copy(), slice_pam4(y_ffe, scale)
    # Nominal levels of the true symbols.
    true_levels = LEVELS[true_symbols].astype(float)
    # padded[i + n_fb] = true_levels[i]; the n_fb leading zeros are the empty history.
    padded = np.concatenate([np.zeros(n_fb), true_levels])
    # Ideal feedback: feedback[m] = sum_j fb[j] * true_levels[m - 1 - j].
    feedback = np.zeros(n)
    for j in range(n_fb):
        start = n_fb - 1 - j
        feedback += fb[j] * padded[start : start + n]
    # Soft samples and decisions if every past decision were correct.
    soft = y_ffe + feedback
    decided = slice_pam4(soft, scale)
    # Symbols where even ideal feedback gives a wrong decision.
    wrong = np.nonzero(decided != true_symbols)[0]
    # Everything before `resume` already matches the real DFE.
    resume = 0
    for first in wrong:
        # Skip errors already handled inside an earlier error burst.
        if first < resume:
            continue
        # History of the real DFE just before `first`: all earlier decisions were
        # correct, so it holds the true levels (zero before the start).
        history = np.zeros(n_fb)
        for j in range(n_fb):
            if first - 1 - j >= 0:
                history[j] = true_levels[first - 1 - j]
        m = first
        correct_in_a_row = 0
        # Run the real DFE until its state is back to the ideal one.
        while m < n:
            value = y_ffe[m] + fb @ history
            index = int(slice_pam4(value, scale))
            soft[m] = value
            decided[m] = index
            # Shift the history: the newest decision goes to position 0.
            history[1:] = history[:-1]
            history[0] = LEVELS[index]
            # Count consecutive correct decisions.
            correct_in_a_row = correct_in_a_row + 1 if index == true_symbols[m] else 0
            m += 1
            # After n_fb correct decisions the history equals the true levels.
            if correct_in_a_row >= n_fb:
                break
        resume = m
    return soft, decided


def drifting_crosstalk(aggressor_levels, table, n: int, offset: float) -> np.ndarray:
    """Crosstalk of one aggressor whose clock runs `offset` faster than the victim's (relative).

    table[p, i] is the aggressor's symbol-spaced pulse at tap i when its
    sampling phase is p fine steps after the starting phase; the table has
    R rows, one per fine step of one UI. After m victim symbols the phase has
    moved by offset * m UI, which is k_m = round(R * offset * m) fine steps.
    That splits into whole UI, s_m = floor(k_m / R), and the rest,
    p_m = k_m - R * s_m. Each whole UI is one aggressor symbol slip, so

        x[m] = sum_i b[m + s_m - i] * table[p_m, i],

    where b are the aggressor's levels (0 before its first symbol). With
    offset = 0 this is the fixed-phase crosstalk, x = b convolved with table[0].
    k_m changes by at most one step from one symbol to the next (R * |offset|
    is far below 1), so x is computed in runs of equal k_m, with one short
    convolution per run.
    """
    levels = np.asarray(aggressor_levels, dtype=float)
    table = np.asarray(table, dtype=float)
    if table.ndim != 2 or table.shape[0] < 1 or table.shape[1] < 1:
        raise ValueError("table must be a non-empty 2-D array (phase steps x taps)")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    resolution, width = table.shape
    # Fine steps of phase drift at every victim symbol m.
    steps = np.rint(resolution * offset * np.arange(n)).astype(np.int64)
    # Whole-UI slips and the remaining phase step (0 .. resolution-1) of every symbol.
    slips = np.floor_divide(steps, resolution)
    phases = steps - resolution * slips
    # Runs of equal drift: where a run starts and where it ends (exclusive).
    run_starts = np.concatenate([[0], np.flatnonzero(np.diff(steps)) + 1])
    run_ends = np.concatenate([run_starts[1:], [n]])
    # Zeros in front of the levels: width - 1 symbols of empty history for the
    # convolution, plus room for slips backward (a slower aggressor clock).
    front = width - 1 + max(0, -int(slips.min()))
    # Zeros behind them, in case the slips reach past the last drawn symbol.
    back = max(0, n + int(slips.max()) - levels.size)
    padded = np.concatenate([np.zeros(front), levels, np.zeros(back)])
    out = np.empty(n)
    for first, last in zip(run_starts, run_ends):
        slip = int(slips[first])
        phase = int(phases[first])
        # b[j] sits at padded[j + front]. The outputs first .. last-1 need the
        # symbols first + slip - (width - 1) .. last - 1 + slip.
        low = first + slip - (width - 1) + front
        high = last + slip + front
        # "valid" returns exactly last - first outputs: x[first .. last-1].
        out[first:last] = np.convolve(padded[low:high], table[phase], mode="valid")
    return out


class CtleV2Evaluator:
    """Evaluate v2 catalog candidates for one receiver profile.

    Usage: ``prepared = evaluator.prepare(scenario)`` once per scenario, then
    ``evaluator.evaluate(prepared, candidate)`` for each candidate. Simulated
    truth stays inside the evaluator, as in v1.
    """

    def __init__(
        self,
        profile: ReceiverProfile = RECEIVER_PROFILES["P1"],
        config: CtleBenchmarkV2Config = CtleBenchmarkV2Config(),
    ) -> None:
        self.profile = profile
        self.config = config
        # Upsampling factor from the waveform grid to the timing grid (64/16 = 4).
        self._upsample = config.timing_resolution // config.samples_per_ui
        # Signed frequencies of the filtering FFT grid, in cycles/UI.
        self._frequencies = np.fft.fftfreq(config.filter_fft_size, d=1.0 / config.samples_per_ui)

    # ------------------------------------------------------------------ scenario
    def prepare(self, scenario: CtleScenarioV2) -> PreparedScenarioV2:
        """Build the channel, the crosstalk sources and every random stream."""
        config = self.config
        # Seed entropy: the root seed, a v2 marker (2) and the scenario values, so
        # two scenarios never share streams by accident.
        entropy = (
            scenario.seed,
            2,
            round(scenario.loss_db * 1000),
            round(scenario.skin_fraction * 1000),
            round(scenario.sigma_in * 10_000),
            round(scenario.sigma_post * 10_000),
        )
        # One independent child generator per named stream. The first ten are
        # the Stage 1a streams; the Stage 1b streams are appended after them, so
        # the first ten children (and so every Stage 1a stream) stay identical.
        names = (
            "adaptation_symbols",
            "adaptation_noise_in",
            "adaptation_noise_post",
            "adaptation_next",
            "adaptation_fext",
            "measurement_symbols",
            "measurement_noise_in",
            "measurement_noise_post",
            "measurement_next",
            "measurement_fext",
            # Stage 1b: HF-stage noise, TX noise and sampling jitter.
            "adaptation_noise_hf",
            "adaptation_noise_tx",
            "adaptation_jitter",
            "measurement_noise_hf",
            "measurement_noise_tx",
            "measurement_jitter",
        )
        children = np.random.SeedSequence(entropy).spawn(len(names))
        rngs = dict(zip(names, (np.random.default_rng(child) for child in children)))
        n_adapt = config.adaptation_symbols
        n_measure = config.measurement_symbols
        # Input-noise innovations need noise_taps - 1 extra samples so the shaped
        # noise is stationary from the first symbol.
        extra = config.noise_taps - 1
        # A drifting aggressor clock sends more symbols than the victim when it
        # is faster: one more per 1/offset symbols. Draw enough of them (none
        # extra without a frequency offset, which keeps Stage 1a's streams).
        crosstalk = scenario.crosstalk
        # Relative frequency offset of the aggressor clock (1e-6 per ppm).
        offset = 0.0 if crosstalk is None else crosstalk.frequency_offset_ppm * 1e-6
        extra_adapt = extra_measure = 0
        if offset != 0:
            # One more symbol per 1/offset victim symbols (none for a slower
            # aggressor clock), plus a margin of two.
            extra_adapt = int(np.ceil(max(offset, 0.0) * n_adapt)) + 2
            extra_measure = int(np.ceil(max(offset, 0.0) * n_measure)) + 2
        streams = {
            # White input noise with std sigma_in (shaped later by each candidate).
            "adaptation_noise_in": rngs["adaptation_noise_in"].normal(0.0, scenario.sigma_in, n_adapt + extra),
            "measurement_noise_in": rngs["measurement_noise_in"].normal(0.0, scenario.sigma_in, n_measure + extra),
            # White noise after the CTLE with std sigma_post.
            "adaptation_noise_post": rngs["adaptation_noise_post"].normal(0.0, scenario.sigma_post, n_adapt),
            "measurement_noise_post": rngs["measurement_noise_post"].normal(0.0, scenario.sigma_post, n_measure),
            # Independent PAM4 symbol streams for the two aggressors.
            "adaptation_next": rngs["adaptation_next"].integers(0, 4, n_adapt + extra_adapt),
            "adaptation_fext": rngs["adaptation_fext"].integers(0, 4, n_adapt + extra_adapt),
            "measurement_next": rngs["measurement_next"].integers(0, 4, n_measure + extra_measure),
            "measurement_fext": rngs["measurement_fext"].integers(0, 4, n_measure + extra_measure),
        }
        # Stage 1b streams, drawn only when their term is on (unit normals are
        # scaled here, so a stream does not depend on its own level).
        for part, n in (("adaptation", n_adapt), ("measurement", n_measure)):
            if scenario.sigma_hf > 0:
                # White noise at the HF stage's output, std sigma_hf (shaped later by
                # each candidate); warm-up samples as for the input noise.
                streams[f"{part}_noise_hf"] = scenario.sigma_hf * rngs[f"{part}_noise_hf"].standard_normal(n + extra)
            if scenario.jitter_rms_ui > 0:
                # Sampling-time error of every symbol, in UI.
                streams[f"{part}_jitter"] = scenario.jitter_rms_ui * rngs[f"{part}_jitter"].standard_normal(n)
        # Victim symbol streams (0..3 indices; levels via symbols_to_levels).
        adaptation_symbols = rngs["adaptation_symbols"].integers(0, 4, n_adapt)
        measurement_symbols = rngs["measurement_symbols"].integers(0, 4, n_measure)

        # Transmitted level streams: what the transmitter actually sends.
        transmitted = {}
        for part, symbols in (("adaptation", adaptation_symbols), ("measurement", measurement_symbols)):
            transmitter = scenario.transmitter
            if transmitter is None:
                # Ideal transmitter: the nominal levels (exactly the Stage 1a signal).
                transmitted[part] = symbols_to_levels(symbols).astype(float)
                continue
            # Levels with the RLM inner-level ratio: -3, -rlm, +rlm, +3.
            levels = transmitter.levels[symbols]
            if transmitter.noise_sigma > 0:
                # TX noise: an independent Gaussian value added to every symbol.
                levels = levels + transmitter.noise_sigma * rngs[f"{part}_noise_tx"].standard_normal(symbols.size)
            transmitted[part] = levels

        # Victim channel: minimum-phase sqrt(f) + f loss model.
        channel = lossy_channel_impulse(
            scenario.loss_db, config.samples_per_ui, config.channel_fft_size, scenario.skin_fraction
        )
        if scenario.echo is not None:
            # Optional v1 integer-UI echo.
            channel = add_delayed_echo(channel, scenario.echo.rho, scenario.echo.delay_ui, config.samples_per_ui)
        if scenario.reflections:
            # Stage 1b echoes at fractional delays; every one must arrive inside the channel window.
            window_ui = config.channel_fft_size / config.samples_per_ui
            if max(echo.delay_ui for echo in scenario.reflections) >= window_ui:
                raise ValueError(f"reflection delays must be shorter than the {window_ui:g}-UI channel window")
            channel = add_fractional_echoes(
                channel, [(echo.rho, echo.delay_ui) for echo in scenario.reflections], config.samples_per_ui
            )
        if scenario.transmitter is not None and scenario.transmitter.has_ffe:
            # The TX FFE is part of the transmitted waveform, so it shapes the
            # channel response (and FEXT, which couples along the same line).
            channel = apply_symbol_spaced_fir(channel, scenario.transmitter.ffe_taps, config.samples_per_ui)
        # Echoes and FFE lengthen the impulse; keep the configured length (the
        # cut-off part is the far tail, which has decayed).
        channel = channel[: config.channel_fft_size]

        # Crosstalk sources, scaled to their rms at the receiver input.
        next_source = None
        fext_source = None
        if scenario.crosstalk is not None:
            crosstalk = scenario.crosstalk
            if crosstalk.next_rms > 0:
                # NEXT: a high-pass coupling, independent of the victim channel.
                next_coupling = self._next_coupling_impulse(crosstalk)
                next_source = self._crosstalk_source(next_coupling, crosstalk.next_rms)
            if crosstalk.fext_rms > 0:
                # FEXT: couples along the line, so it shares the victim channel.
                fext_coupling = self._fext_coupling_impulse(channel)
                fext_source = self._crosstalk_source(fext_coupling, crosstalk.fext_rms)

        return PreparedScenarioV2(
            scenario=scenario,
            channel_impulse=channel,
            next_source=next_source,
            fext_source=fext_source,
            adaptation_symbols=adaptation_symbols,
            measurement_symbols=measurement_symbols,
            streams=streams,
            transmitted=transmitted,
        )

    def _next_coupling_impulse(self, crosstalk: CrosstalkImpairment) -> np.ndarray:
        """Oversampled impulse of the NEXT coupling high-pass (j f/fc) / (1 + j f/fc)."""
        config = self.config
        # A unit impulse filtered by the coupling response gives the coupling impulse.
        delta = np.zeros(config.channel_fft_size)
        delta[0] = 1.0

        def coupling(frequencies):
            ratio = 1j * frequencies / crosstalk.next_corner
            return ratio / (1 + ratio)

        return filtered_impulse(delta, coupling, config.samples_per_ui, config.channel_fft_size, lead_ui=0)

    def _fext_coupling_impulse(self, channel: np.ndarray) -> np.ndarray:
        """Oversampled impulse of FEXT: the victim channel times (j f / 0.5)."""
        config = self.config

        def coupling(frequencies):
            # Derivative-like coupling, normalized to unit gain at Nyquist.
            return 1j * frequencies / 0.5

        return filtered_impulse(channel, coupling, config.samples_per_ui, config.channel_fft_size, lead_ui=0)

    def _crosstalk_source(self, coupling_impulse: np.ndarray, target_rms: float) -> np.ndarray:
        """Scale a coupling impulse so its PAM4 waveform has `target_rms` after the AFE.

        For independent PAM4 symbols with E[a^2] = 5, the waveform power at a
        random sampling phase is 5 * (1/R) * sum(p_R**2), where p_R is the
        symbol response sampled R times per UI. The CTLE is not included: the
        rms is defined at the receiver input.
        """
        config = self.config

        # Receiver-input response: the AFE only (no shelf, no CTLE).
        def afe_only(frequencies):
            if config.afe_bandwidth is None:
                return np.ones_like(frequencies, dtype=complex)
            return analog_response(*afe_analog(float(config.afe_bandwidth)), frequencies)

        fine = filtered_impulse(
            coupling_impulse,
            afe_only,
            config.samples_per_ui,
            config.filter_fft_size,
            lead_ui=config.lead_ui,
            upsample=self._upsample,
        )
        # Response to one symbol at the timing resolution.
        pulse = rectangle_pulse(fine, config.timing_resolution)
        # rms of the PAM4 aggressor waveform for this coupling impulse.
        unit_rms = np.sqrt(5.0 * np.sum(pulse**2) / config.timing_resolution)
        if unit_rms == 0:
            raise ValueError("crosstalk coupling has no energy after the AFE")
        # Scale so the rms equals the requested level.
        return coupling_impulse * (target_rms / unit_rms)

    # ----------------------------------------------------------------- candidate
    def evaluate(self, prepared: PreparedScenarioV2, candidate: CtleV2Candidate) -> CandidateEvaluationV2:
        """Train the profile's equalizer for one candidate and measure its eye SNR."""
        config = self.config
        profile = self.profile
        scenario = prepared.scenario
        resolution = config.timing_resolution

        # 1) Receiver response of this candidate (shelf, CTLE, AFE) on the FFT grid,
        #    in the scenario's PVT corner (None = nominal), computed once and
        #    reused for the signal and both aggressors.
        response = candidate_response(candidate, self._frequencies, config.afe_bandwidth, scenario.corner)

        # 2) Victim response to one symbol at the fine timing resolution.
        pulse_fine = self._symbol_response(prepared.channel_impulse, response)

        # 3) Clock recovery picks the sampling instant on the fine grid.
        instant, locked = lock_sampling_phase(pulse_fine, resolution, profile.timing)
        sampling_offset_ui = (instant - int(np.argmax(pulse_fine))) / resolution

        # 4) Symbol-spaced victim pulse at that instant; the main cursor is taps[pulse_pre].
        pulse = sample_symbol_spaced(pulse_fine, instant, resolution, config.pulse_pre, config.pulse_post)
        cursor = config.pulse_pre

        # 4b) Random jitter needs the pulse's time derivative at the same
        #     instants (level units per UI; see pulse_slope).
        slope = None
        if scenario.jitter_rms_ui > 0:
            slope = pulse_slope(pulse_fine, instant, resolution, config.pulse_pre, config.pulse_post)

        # 5) Input-noise shaping FIR of this candidate (cached per candidate and corner).
        noise_taps = noise_shaping_taps_v2(
            candidate,
            config.samples_per_ui,
            config.noise_taps,
            config.noise_fft_size,
            config.afe_bandwidth,
            scenario.corner,
        )
        # 5b) The same for noise generated at the HF stage's output: it skips the
        #     high stage (start "hf_output"), so high-stage peaking does not amplify it.
        hf_taps = None
        if scenario.sigma_hf > 0:
            hf_taps = noise_shaping_taps_v2(
                candidate,
                config.samples_per_ui,
                config.noise_taps,
                config.noise_fft_size,
                config.afe_bandwidth,
                scenario.corner,
                "hf_output",
            )

        # 6) Symbol-spaced crosstalk pulses, sampled at the victim's instant plus
        #    the aggressors' clock offset.
        crosstalk_pulses = self._crosstalk_pulses(prepared, response, instant)

        # 7) Received samples for training and for measurement (same streams for
        #    every candidate of this scenario). The training reference is the
        #    nominal levels, whatever the transmitter actually sent.
        adaptation_levels = symbols_to_levels(prepared.adaptation_symbols).astype(float)
        adaptation_rx = self._received(prepared, "adaptation", pulse, noise_taps, crosstalk_pulses, hf_taps, slope)
        measurement_rx = self._received(prepared, "measurement", pulse, noise_taps, crosstalk_pulses, hf_taps, slope)

        # 8) Symbols to skip at the start of every stream: the convolutions need
        #    that many symbols of history before they reach steady state. The
        #    crosstalk length is its last axis: a drifting aggressor has a table
        #    with one row per phase.
        n_ffe = profile.ffe_pre + 1 + profile.ffe_post
        longest_crosstalk = max((p.shape[-1] for p in crosstalk_pulses.values()), default=0)
        settle = max(pulse.size + n_ffe + profile.dfe_taps, config.noise_taps, longest_crosstalk)

        # 9) Train the FFE (and DFE) on the training stream.
        if config.trainer == "nlms":
            trained = lms_ffe_dfe(
                adaptation_rx,
                adaptation_levels,
                profile.ffe_pre,
                profile.ffe_post,
                cursor,
                n_fb=profile.dfe_taps,
                mu=config.nlms_mu,
            )
            # NLMS error after convergence: the mean of the last 10% of steps.
            tail = max(1, trained.squared_error.size // 10)
            training_mse = float(np.mean(trained.squared_error[-tail:]))
        else:
            trained = ls_train(
                adaptation_rx,
                adaptation_levels,
                profile.ffe_pre,
                profile.ffe_post,
                cursor,
                n_fb=profile.dfe_taps,
                skip=settle,
            )
            training_mse = float(np.mean(trained.squared_error))

        # 10) Slicer gain: an MMSE equalizer shrinks its output slightly, so the
        #     decision thresholds (-2, 0, +2) are scaled by the measured gain.
        scale = estimate_scale(
            adaptation_rx, adaptation_levels, trained.ffe, trained.fb, cursor, profile.ffe_pre, skip=settle
        )

        # 11) Equalize the measurement stream. y_aligned[m] estimates symbol m.
        delay = decision_delay(cursor, profile.ffe_pre)
        y_ffe = ffe_output(measurement_rx, trained.ffe)
        y_aligned = y_ffe[delay:]
        symbols = prepared.measurement_symbols[: y_aligned.size]
        soft, decided = run_dfe(y_aligned, trained.fb, symbols, scale)

        # 12) Keep the steady-state part of the measurement only.
        soft = soft[settle:]
        decided = decided[settle:]
        symbols = symbols[settle:]
        decision_errors = int(np.count_nonzero(decided != symbols))

        # 13) Eye SNR from per-level statistics (known symbols group the samples).
        return self._eye_result(
            candidate.candidate_id,
            soft,
            symbols,
            training_mse,
            sampling_offset_ui,
            locked,
            decision_errors,
        )

    def _symbol_response(self, impulse: np.ndarray, response: np.ndarray) -> np.ndarray:
        """Response to one symbol at the timing resolution, through `response`."""
        config = self.config
        # Filter on the FFT grid and interpolate to the timing resolution.
        fine = filtered_impulse(
            impulse,
            lambda _frequencies: response,
            config.samples_per_ui,
            config.filter_fft_size,
            lead_ui=config.lead_ui,
            upsample=self._upsample,
        )
        # A symbol lasts one UI: convolve with a one-UI rectangle.
        return rectangle_pulse(fine, config.timing_resolution)

    def _crosstalk_pulses(self, prepared: PreparedScenarioV2, response: np.ndarray, instant: int) -> dict:
        """Symbol-spaced crosstalk pulses after this candidate's CTLE and AFE.

        Without a clock-frequency offset, each aggressor gets one pulse (a 1-D
        array) at its fixed sampling phase. With an offset, each gets a table
        (a 2-D array) for drifting_crosstalk: row p is the same window of the
        pulse sampled p fine steps (p/64 UI) after the starting phase, for
        every p within one UI. Row 0 is the fixed-phase pulse.
        """
        config = self.config
        resolution = config.timing_resolution
        crosstalk = prepared.scenario.crosstalk
        pulses = {}
        if crosstalk is None:
            return pulses
        # The aggressors are sampled at the victim's instant plus their offset.
        aggressor_instant = instant + int(round(crosstalk.phase_offset_ui * resolution))
        for name, source in (("next", prepared.next_source), ("fext", prepared.fext_source)):
            if source is None:
                continue
            # Same receiver response as the victim: peaking amplifies crosstalk too.
            fine_pulse = self._symbol_response(source, response)
            # Sampling phase of the aggressor within one UI.
            phase = aggressor_instant % resolution
            # One sample per UI at that phase.
            samples = fine_pulse[phase::resolution]
            # Keep a window around the largest sample; the aggressor's symbols
            # are independent of the victim's, so the window's start time does
            # not matter, only its shape.
            peak = int(np.argmax(np.abs(samples)))
            start = max(peak - config.crosstalk_pre, 0)
            if crosstalk.frequency_offset_ppm == 0:
                # Fixed phase (Stage 1a): one pulse.
                pulses[name] = samples[start : peak + config.pulse_post + 1].copy()
                continue
            # Drifting phase: the same window of symbol offsets (taps) at every
            # phase step p = 0 .. resolution-1 after the starting phase.
            taps = np.arange(start, peak + config.pulse_post + 1)
            # Fine-grid position of each (phase step, tap) pair; row 0 is the fixed pulse.
            positions = phase + np.arange(resolution)[:, None] + resolution * taps[None, :]
            # Positions past the end of the fine pulse hold zero (the tail has decayed).
            table = np.zeros(positions.shape)
            inside = positions < fine_pulse.size
            table[inside] = fine_pulse[positions[inside]]
            pulses[name] = table
        return pulses

    def _received(
        self,
        prepared: PreparedScenarioV2,
        part: str,
        pulse: np.ndarray,
        noise_taps: np.ndarray,
        crosstalk_pulses: dict,
        hf_taps: np.ndarray | None = None,
        slope: np.ndarray | None = None,
    ) -> np.ndarray:
        """Symbol-spaced received samples for the "adaptation" or "measurement" stream.

        hf_taps shapes the HF-stage noise (None: no such noise); slope is the
        pulse's time derivative for random jitter (None: no jitter).
        """
        streams = prepared.streams
        # What the transmitter sent: nominal levels, or RLM levels plus TX noise.
        transmitted = prepared.transmitted[part]
        n = transmitted.size
        # Victim signal plus its ISI: transmitted levels convolved with the
        # symbol-spaced pulse (which includes the channel, any echo and TX FFE).
        received = oaconvolve(transmitted, pulse)[:n]
        # Input noise shaped by this candidate's CTLE and AFE. The first
        # noise_taps - 1 outputs use the extra innovations drawn for warm-up.
        noise_in = oaconvolve(streams[f"{part}_noise_in"], noise_taps)
        received = received + noise_in[noise_taps.size - 1 : noise_taps.size - 1 + n]
        if hf_taps is not None:
            # Noise from the HF stage's output, shaped by the later stages and the AFE.
            noise_hf = oaconvolve(streams[f"{part}_noise_hf"], hf_taps)
            received = received + noise_hf[hf_taps.size - 1 : hf_taps.size - 1 + n]
        # White noise added after the CTLE.
        received = received + streams[f"{part}_noise_post"]
        # Each crosstalk aggressor: its own symbols through its coupled pulse.
        crosstalk = prepared.scenario.crosstalk
        for name, xt_pulse in crosstalk_pulses.items():
            aggressor_levels = symbols_to_levels(streams[f"{part}_{name}"]).astype(float)
            if xt_pulse.ndim == 1:
                # Fixed phase: one convolution.
                received = received + oaconvolve(aggressor_levels, xt_pulse)[:n]
            else:
                # Drifting phase: the aggressor's clock runs at a frequency offset.
                offset = crosstalk.frequency_offset_ppm * 1e-6
                received = received + drifting_crosstalk(aggressor_levels, xt_pulse, n, offset)
        if slope is not None:
            # Random jitter, to first order: sampling tau[n] UI late changes the
            # sample by tau[n] times the signal's slope at the sampling instant.
            # (Noise and crosstalk also move with the sampling instant; that term
            # is a product of two small quantities and is neglected.)
            signal_slope = oaconvolve(transmitted, slope)[:n]
            received = received + streams[f"{part}_jitter"] * signal_slope
        return received

    def _eye_result(
        self,
        candidate_id: str,
        soft: np.ndarray,
        symbols: np.ndarray,
        training_mse: float,
        sampling_offset_ui: float,
        locked: bool,
        decision_errors: int,
    ) -> CandidateEvaluationV2:
        """Turn equalized samples into a CandidateEvaluationV2 (with validity checks)."""
        # Fields shared by valid and invalid results.
        common = dict(
            candidate_id=candidate_id,
            training_mse=training_mse,
            sampling_offset_ui=float(sampling_offset_ui),
            timing_locked=bool(locked),
            decision_errors=decision_errors,
            measured_symbols=int(symbols.size),
        )
        invalid = dict(per_eye_snr_db=(float("nan"),) * 3, minimum_eye_snr_db=float("-inf"), valid=False)
        # Non-finite samples mean the equalizer diverged.
        if not np.isfinite(soft).all():
            return CandidateEvaluationV2(**common, **invalid, invalid_reason="measurement samples are not finite")
        # Every PAM4 level needs at least two samples for a standard deviation.
        if np.any(np.bincount(symbols, minlength=4)[:4] < 2):
            return CandidateEvaluationV2(
                **common, **invalid, invalid_reason="measurement has fewer than two samples for a PAM4 level"
            )
        # CMIS-style LTP: average of the neighboring peaks over the valley.
        ltp = histogram_ltp(soft, peak_rule="average")
        # Mean and standard deviation of the samples of each transmitted level.
        means, stds = soft_level_stats(soft, symbols)
        # The four level means must be in order, or the eyes are not defined.
        if np.any(np.diff(means) <= 0):
            return CandidateEvaluationV2(
                **common, **invalid, ltp=ltp, invalid_reason="PAM4 level means are not strictly increasing"
            )
        # CMIS electrical SNR of each eye: 0.5 * gap**2 / (var_low + var_high).
        eye_snr = electrical_eye_snr_db(means, stds)
        return CandidateEvaluationV2(
            **common,
            per_eye_snr_db=tuple(float(value) for value in eye_snr),
            minimum_eye_snr_db=float(np.min(eye_snr)),
            ltp=ltp,
        )


def coarse_codes(codes) -> list[int]:
    """The coarse-grid codes of one control: the fewest evenly spaced codes that
    still let the one-step refinement reach every code.

    The refinement measures codes within one step of the coarse winner, so
    coarse codes at most three positions apart cover every code in between.
    For n sorted codes that takes k = ceil((n - 1) / 3) + 1 codes, both ends
    included, at positions i * (n - 1) // (k - 1):

    * 5 codes (0..4): {0, 2, 4}, exactly v1's grid;
    * 7 codes (-2..4, the Stage 1b stages): {-2, 1, 4};
    * 1 code (a control with one setting): that code.
    """
    codes = sorted(set(int(code) for code in codes))
    if not codes:
        raise ValueError("a control needs at least one code")
    n = len(codes)
    # A single code (or two) is its own coarse grid.
    if n <= 2:
        return codes
    # Fewest coarse codes with gaps of at most three positions.
    k = -(-(n - 1) // 3) + 1
    # Evenly spaced positions, both ends included (integer division rounds down).
    return [codes[i * (n - 1) // (k - 1)] for i in range(k)]


def coarse_to_fine_search_v2(
    evaluate: Callable[[CtleV2Candidate], CandidateEvaluationV2],
    catalog: tuple[CtleV2Candidate, ...],
) -> CoarseToFineResultV2:
    """Conventional baseline: a coarse grid, then one Chebyshev-distance-1 refinement.

    Generalizes v1's ``coarse_to_fine_search`` to any number of controls and
    codes. Each control's coarse codes come from coarse_codes: {0, 2, 4} for
    five codes, so the 125-candidate shelf-off catalog gives exactly v1's 27
    coarse points and the 625-candidate catalog gives 81; {-2, 1, 4} for the
    seven codes of a Stage 1b stage, so the 1715-candidate catalog also gives
    81. The best coarse point (highest minimum-eye SNR, ties broken by ID) is
    then refined by measuring every candidate whose codes all differ from it
    by at most one.
    """
    if not catalog:
        raise ValueError("catalog must not be empty")
    # Candidate IDs must be unique, because results are stored by ID.
    if len({candidate.candidate_id for candidate in catalog}) != len(catalog):
        raise ValueError("candidate IDs must be unique")
    n_controls = len(catalog[0].indices)
    # The codes that actually occur for each control.
    present = [sorted({candidate.indices[d] for candidate in catalog}) for d in range(n_controls)]
    # Coarse codes per control (see coarse_codes).
    grid = [coarse_codes(codes) for codes in present]
    # Coarse grid: candidates whose every code is a coarse code.
    coarse = [c for c in catalog if all(c.indices[d] in grid[d] for d in range(n_controls))]

    def score_key(result: CandidateEvaluationV2):
        # Sort key for "best": highest SNR first, then the smallest ID.
        return (-result.minimum_eye_snr_db, result.candidate_id)

    results: dict[str, CandidateEvaluationV2] = {}
    # Measure the coarse grid in stable ID order.
    for candidate in sorted(coarse, key=lambda item: item.candidate_id):
        result = evaluate(candidate)
        if result.candidate_id != candidate.candidate_id:
            raise ValueError("evaluation result candidate ID does not match input")
        results[candidate.candidate_id] = result
    valid_coarse = [result for result in results.values() if result.valid]
    if not valid_coarse:
        raise ValueError("coarse search produced no valid candidate evaluations")
    # Best coarse point.
    coarse_best = min(valid_coarse, key=score_key)
    center = next(c for c in coarse if c.candidate_id == coarse_best.candidate_id).indices
    # Refinement neighborhood: every code within one step of the coarse winner.
    fine = [
        c for c in catalog if max(abs(c.indices[d] - center[d]) for d in range(n_controls)) <= 1
    ]
    # Measure the neighbors not measured yet.
    for candidate in sorted(fine, key=lambda item: item.candidate_id):
        if candidate.candidate_id in results:
            continue
        result = evaluate(candidate)
        if result.candidate_id != candidate.candidate_id:
            raise ValueError("evaluation result candidate ID does not match input")
        results[candidate.candidate_id] = result
    # Final choice over everything measured.
    evaluations = tuple(results[key] for key in sorted(results))
    best = min((result for result in evaluations if result.valid), key=score_key)
    return CoarseToFineResultV2(best, evaluations, len(coarse))
