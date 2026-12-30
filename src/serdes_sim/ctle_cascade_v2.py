"""CTLE catalog and receiver responses for the v2 benchmark profiles.

Two profiles use this module: ml-equalizer-3stage-sim-v2 (Stage 1a, 625
candidates) and ml-equalizer-3stage-sim-v2b (Stage 1b, 1715 candidates).

What this module adds to v1 (``ctle_cascade.py``):

* A fourth CTLE control, the low-frequency **shelf**. Published three-stage
  CTLEs dedicate one stage to the long ISI tail that skin-effect loss leaves
  behind (see docs/design_doc/PAM4_SERDES_REFERENCE_NOTES.md, section 6). The
  v1 stages all sit at 0.07-0.42 cycles/UI, so none of them does that job.
* An **AFE** (analog front end) bandwidth limit: a 4th-order Bessel-Thomson
  low-pass that filters the signal, the input noise and the crosstalk.
* Analog (s-domain) responses applied on an FFT grid. v1 filtered the signal
  with bilinear digital filters but computed the noise with analog responses
  (audit item A7). Here both use the same analog transfer function.

What Stage 1b adds:

* **Extended stages:** every CTLE stage gets two stronger codes, -2 and -1,
  below code 0 (the catalog-range probe, ``ctle_v2_range_probe``, showed the
  gain). Codes 0..4 stay exactly the v1 settings, so the 625 Stage 1a
  candidates are part of the 1715-candidate catalog.
* **PVT corners** (``CtleCorner``): the silicon's zeros, poles and AFE
  bandwidth differ from the nominal values the codes name.
* **Noise generated inside the CTLE:** the response from the output of the
  high-frequency stage to the sampler (``start="hf_output"``), which shapes
  the noise sigma_HF.

Units used everywhere in this module:

* time in UI (unit intervals, one symbol period);
* frequency in cycles/UI, so the symbol-rate Nyquist frequency is 0.5;
* "samples_per_ui" (sps) is the oversampling of the simulated waveform (16).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy import signal

from .channel import minimum_phase_impulse
from .ctle import ctle_analog
from .ctle_cascade import CtleStageSetting, ThreeStageCtle, three_stage_ctle_catalog

# Version tag written into every v2 artifact so results cannot be mixed with v1.
CATALOG_VERSION_V2 = "ml-equalizer-3stage-sim-v2"

# Version tag of the Stage 1b profile: the extended 1715-candidate catalog and
# the Stage 1b scenario terms (reflections, TX, sigma_HF, jitter, PVT, ...).
CATALOG_VERSION_V2B = "ml-equalizer-3stage-sim-v2b"

# The three CTLE stages in the order of the candidate codes (the shelf comes first).
STAGE_NAMES = ("low", "mid", "high")

# Stronger codes the Stage 1b catalog adds below code 0 of every stage: -2 and -1.
EXTENDED_STAGE_CODES = 2

# Points where a signal or noise can enter the receiver chain (see candidate_response).
RESPONSE_STARTS = ("input", "hf_output")

# The five shelf settings, as attenuation at DC in dB. Setting 0 (0 dB) is "shelf
# off", which makes the 125 shelf-0 candidates identical to the v1 catalog.
SHELF_DEPTH_DB = (0.0, 1.5, 3.0, 4.5, 6.0)

# Shelf zero frequency in cycles/UI. 0.008 cycles/UI is 0.45 GHz at 56 GBd, in the
# 0.004-0.016 range where the V2 plan's probe (section 3.7) found the best zero.
DEFAULT_SHELF_ZERO = 0.008

# AFE -3 dB bandwidth in cycles/UI (0.75 = 42 GHz at 56 GBd). A planning value;
# the benchmark document records it as part of the profile.
DEFAULT_AFE_BANDWIDTH = 0.75

# Position of ctle-L2-M2-H2 (the v1 reference CTLE) in the v1 catalog order.
V1_REFERENCE_INDEX = 62


@dataclass(frozen=True)
class ShelfSetting:
    """One setting of the low-frequency shelf stage.

    Transfer function (s in rad/UI):

        H(s) = g * (1 + s/wz) / (1 + s/wp),   g = wz/wp = 10**(-depth_db/20)

    so the gain is 0 dB at high frequency and -depth_db at DC. The zero sits at
    fz and the pole at fp = fz * 10**(depth_db/20). Depth 0 is the identity.
    """

    index: int  # code 0..4, the position in SHELF_DEPTH_DB
    depth_db: float  # attenuation at DC in dB (0 = shelf off)
    fz: float  # zero frequency in cycles/UI

    def __post_init__(self) -> None:
        # Reject booleans (True would pass as 1) and codes outside 0..4.
        if isinstance(self.index, bool) or self.index not in range(len(SHELF_DEPTH_DB)):
            raise ValueError("shelf index must be in 0..4")
        # NaN or infinite values would silently break the filters.
        if not np.isfinite((self.depth_db, self.fz)).all():
            raise ValueError("shelf depth and zero must be finite")
        # A negative depth would be low-frequency gain, not a shelf.
        if self.depth_db < 0:
            raise ValueError("shelf depth must be non-negative")
        # A zero at or below 0 Hz has no physical meaning.
        if self.fz <= 0:
            raise ValueError("shelf zero must be positive")

    @property
    def fp(self) -> float:
        """Pole frequency in cycles/UI: the zero times the shelf's linear depth."""
        return self.fz * 10 ** (self.depth_db / 20)

    def analog(self, frequency_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Numerator and denominator polynomials in descending powers of s (rad/UI).

        frequency_scale moves the zero and the pole together, as a PVT corner
        does (the depth, a resistor ratio, stays the same). 1.0 is nominal.
        """
        # Shelf off: return H(s) = 1 exactly, so shelf-0 candidates equal v1.
        if self.depth_db == 0:
            return np.array([1.0]), np.array([1.0])
        # Angular frequencies of the zero and the pole. Multiplying by a scale of
        # exactly 1.0 changes no bit, so the nominal shelf is unchanged.
        wz = 2 * np.pi * self.fz * frequency_scale
        wp = 2 * np.pi * self.fp * frequency_scale
        # DC gain g = wz/wp makes the high-frequency gain g * wp/wz equal to 1.
        gain = wz / wp
        # Numerator g * (s/wz + 1), written as polynomial coefficients [1/wz, 1].
        numerator = gain * np.array([1.0 / wz, 1.0])
        # Denominator (s/wp + 1).
        denominator = np.array([1.0 / wp, 1.0])
        return numerator, denominator


@dataclass(frozen=True)
class ExtendedStageSetting(CtleStageSetting):
    """A CTLE stage setting below code 0: more peaking than any v1 setting of that stage.

    The same fields as CtleStageSetting (code, zero and two poles, in
    cycles/UI), but the code is negative: -1 is one zero step below code 0,
    -2 two steps. Because it is a subclass, the receiver response and the
    candidate IDs (for example ctle-S1-L-2-M0-H3) work without any change.
    """

    def __post_init__(self) -> None:
        # Only negative codes: codes 0..4 are the v1 settings, which stay CtleStageSetting
        # objects. (The parent check is replaced, because it rejects every negative code.)
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index >= 0:
            raise ValueError("an extended stage setting needs a negative integer code")
        # NaN or infinite frequencies would silently break the filters.
        if not np.isfinite((self.fz, self.fp1, self.fp2)).all():
            raise ValueError("CTLE frequencies must be finite")
        # The zero comes first, then the two poles: that shape gives peaking. A ladder
        # extended too far would push the zero to 0 Hz or below, which this rejects.
        if not 0 < self.fz < self.fp1 < self.fp2:
            raise ValueError("CTLE frequencies must satisfy 0 < fz < fp1 < fp2")


def v1_stage_settings() -> dict[str, tuple[CtleStageSetting, ...]]:
    """The five v1 settings of each CTLE stage, codes 0..4, keyed by "low", "mid", "high".

    Taken from the v1 catalog itself, so they can never drift from it.
    """
    catalog = three_stage_ctle_catalog()
    settings = {}
    for name in STAGE_NAMES:
        # Every distinct setting of this stage (settings are frozen, so hashable) ...
        distinct = {getattr(ctle, name) for ctle in catalog}
        # ... sorted by code: 0, 1, 2, 3, 4.
        settings[name] = tuple(sorted(distinct, key=lambda setting: setting.index))
    return settings


def extended_stage_settings(settings, extra_codes: int) -> tuple[CtleStageSetting, ...]:
    """One stage's settings with `extra_codes` stronger settings added below code 0.

    The new zeros continue the v1 ladder downward with its average step,
    (last zero - first zero) / (number of steps); the poles stay the same.
    Returned from the strongest code (-extra_codes) to the weakest one (4).
    With extra_codes = 0 the settings come back unchanged.
    """
    # Zero or more extra codes; booleans would pass as 0 or 1, so they are rejected.
    if isinstance(extra_codes, bool) or not isinstance(extra_codes, int) or extra_codes < 0:
        raise ValueError("extra_codes must be a non-negative integer")
    settings = tuple(settings)
    # The ladder must be one stage's codes 0, 1, 2, ... in order, with at least one step.
    if len(settings) < 2 or [setting.index for setting in settings] != list(range(len(settings))):
        raise ValueError("settings must be the codes 0, 1, 2, ... of one stage, in order")
    first = settings[0]
    # Average zero step of the ladder in cycles/UI (0.0075 for the v1 low stage).
    step = (settings[-1].fz - first.fz) / (len(settings) - 1)
    # Code -k sits k steps below code 0, with code 0's poles; the strongest code comes first.
    extension = tuple(
        ExtendedStageSetting(-k, first.fz - k * step, first.fp1, first.fp2) for k in range(extra_codes, 0, -1)
    )
    # The unchanged settings follow, so codes 0..4 are the exact v1 objects.
    return extension + settings


@dataclass(frozen=True)
class CtleV2Candidate:
    """One catalog entry: a shelf setting plus a v1 three-stage CTLE tuple."""

    shelf: ShelfSetting  # the new low-frequency stage
    ctle: ThreeStageCtle  # the unchanged v1 low/mid/high stages

    @property
    def candidate_id(self) -> str:
        """Stable ID such as ctle-S2-L0-M3-H4 (shelf, low, mid, high codes)."""
        c = self.ctle
        return f"ctle-S{self.shelf.index}-L{c.low.index}-M{c.mid.index}-H{c.high.index}"

    @property
    def indices(self) -> tuple[int, int, int, int]:
        """The four integer codes, used by the coarse-to-fine search."""
        c = self.ctle
        return (self.shelf.index, c.low.index, c.mid.index, c.high.index)

    @property
    def normalized_controls(self) -> tuple[float, float, float, float]:
        """Physical descriptors for models: shelf depth, then v1's (u_L, u_M, u_H).

        Each value is in [0, 1] for codes 0..4. The v1 stage descriptors are
        linear in the zero frequency, so the extended codes continue the same
        scale below 0 (-0.25 per code below code 0).
        """
        shelf_fraction = self.shelf.depth_db / SHELF_DEPTH_DB[-1]
        return (shelf_fraction, *self.ctle.normalized_controls)


def ctle_v2_catalog(
    shelf_zero: float = DEFAULT_SHELF_ZERO,
    include_shelf: bool = True,
    extra_codes: int = 0,
) -> tuple[CtleV2Candidate, ...]:
    """Return the v2 catalog: 625 candidates, 125 without the shelf, 1715 with extended stages.

    * extra_codes = 0 (default): the Stage 1a catalog, every code in 0..4,
      5**4 = 625 candidates.
    * extra_codes = EXTENDED_STAGE_CODES (2): the Stage 1b catalog, stage codes
      -2..4 and shelf codes 0..4, 5 * 7**3 = 1715 candidates.
    * include_shelf=False keeps only shelf code 0 (shelf off): 125 or 343 candidates.

    Order: shelf code first, then the low, mid and high codes, each from its
    strongest code to its weakest. With extra_codes = 0 that is the v1 catalog
    order, so the first 125 entries are the v1 catalog with the shelf off. With
    extra codes, the candidates whose stage codes are all 0 or more are the
    625-candidate catalog, in its own order.
    """
    # With include_shelf=False only depth 0 (shelf off) is used.
    depths = SHELF_DEPTH_DB if include_shelf else SHELF_DEPTH_DB[:1]
    # One ShelfSetting per depth, all sharing the same zero frequency.
    shelves = tuple(ShelfSetting(index, depth, shelf_zero) for index, depth in enumerate(depths))
    # The settings of each CTLE stage, extended below code 0 if requested.
    v1_settings = v1_stage_settings()
    low, mid, high = (extended_stage_settings(v1_settings[name], extra_codes) for name in STAGE_NAMES)
    # Every combination; the shelf changes slowest and the high stage fastest,
    # like v1's three_stage_ctle_catalog (low, then mid, then high).
    return tuple(
        CtleV2Candidate(shelf, ThreeStageCtle(low_setting, mid_setting, high_setting))
        for shelf, low_setting, mid_setting, high_setting in product(shelves, low, mid, high)
    )


def v1_reference_candidate(shelf_zero: float = DEFAULT_SHELF_ZERO) -> CtleV2Candidate:
    """The v1 reference CTLE (L2-M2-H2) with the shelf off: ctle-S0-L2-M2-H2."""
    shelf_off = ShelfSetting(0, 0.0, shelf_zero)
    return CtleV2Candidate(shelf_off, three_stage_ctle_catalog()[V1_REFERENCE_INDEX])


def center_candidate(shelf_zero: float = DEFAULT_SHELF_ZERO, extra_codes: int = 0) -> CtleV2Candidate:
    """The middle code of every control: ctle-S2-L2-M2-H2 (625 catalog) or ctle-S2-L1-M1-H1 (1715).

    With extra codes the stage codes run from -extra_codes to 4, so the middle
    stage code is (4 - extra_codes) // 2, rounded down when the ladder has an
    even number of codes.
    """
    middle_shelf = ShelfSetting(2, SHELF_DEPTH_DB[2], shelf_zero)
    # Middle position of each stage's ladder: the ladder runs from code -extra_codes to 4.
    middle_code = (4 - extra_codes) // 2
    stages = []
    for name in STAGE_NAMES:
        ladder = extended_stage_settings(v1_stage_settings()[name], extra_codes)
        # The setting whose code is the middle code.
        stages.append(next(setting for setting in ladder if setting.index == middle_code))
    return CtleV2Candidate(middle_shelf, ThreeStageCtle(*stages))


@lru_cache(maxsize=None)
def afe_analog(bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """4th-order Bessel-Thomson low-pass with its -3 dB point at `bandwidth` cycles/UI.

    Cached because every candidate in every scenario uses the same AFE.
    """
    # A zero, negative or non-finite bandwidth cannot define a low-pass filter.
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("AFE bandwidth must be finite and positive")
    # norm="mag" places the -3 dB magnitude point exactly at the given frequency;
    # the cutoff is passed as an angular frequency (rad/UI).
    return signal.bessel(4, 2 * np.pi * bandwidth, btype="low", analog=True, norm="mag")


def analog_response(numerator, denominator, frequencies) -> np.ndarray:
    """Complex response H(j*2*pi*f) of an analog filter at signed frequencies (cycles/UI).

    Negative frequencies are allowed and give the complex conjugate of the
    positive-frequency response, as needed for a real filter on a full FFT grid.
    """
    # Convert cycles/UI to rad/UI, the unit the polynomial coefficients use.
    angular = 2 * np.pi * np.asarray(frequencies, dtype=float)
    # freqs evaluates numerator(j*w) / denominator(j*w) at every angular frequency.
    _, response = signal.freqs(numerator, denominator, worN=angular)
    return response


@dataclass(frozen=True)
class CtleCorner:
    """A PVT (process, voltage, temperature) corner of the receiver's analog stages.

    The catalog codes name nominal settings; in a corner the silicon differs
    from them. Each field multiplies one kind of frequency of every candidate:

    * zero_scale: the zero of each CTLE stage, and the shelf's zero and pole
      (the shelf's depth is a resistor ratio, which tracks across corners);
    * pole_scale: the first pole fp1 of each CTLE stage;
    * parasitic_scale: the second pole fp2 of each CTLE stage, the parasitic
      output pole that limits the stage's bandwidth;
    * afe_scale: the AFE bandwidth.

    Equal zero and pole scales move a stage along the frequency axis (faster
    or slower devices). Unequal ones also change its peaking: the "peaking-Q
    change" of the V2 plan (section 7.1). All scales 1.0 is the nominal corner,
    which gives exactly the nominal responses. Planning ranges (V2 plan): zero
    and pole scales 0.88-1.12, parasitic 0.80-1.10, AFE 0.90-1.10.
    """

    zero_scale: float = 1.0  # multiplies every CTLE zero and the shelf's frequencies
    pole_scale: float = 1.0  # multiplies every first pole fp1
    parasitic_scale: float = 1.0  # multiplies every parasitic (second) pole fp2
    afe_scale: float = 1.0  # multiplies the AFE bandwidth

    def __post_init__(self) -> None:
        scales = (self.zero_scale, self.pole_scale, self.parasitic_scale, self.afe_scale)
        # NaN or infinite scales would silently break the filters.
        if not np.isfinite(scales).all():
            raise ValueError("corner scales must be finite")
        # A corner is a modest deviation from the design, not a different design.
        if min(scales) < 0.5 or max(scales) > 2.0:
            raise ValueError("corner scales must be between 0.5 and 2.0")

    def stage_frequencies(self, stage: CtleStageSetting) -> tuple[float, float, float]:
        """The zero and the two poles of one CTLE stage in this corner (cycles/UI)."""
        # Scale each frequency by its own factor. A factor of exactly 1.0 changes no bit.
        fz = stage.fz * self.zero_scale
        fp1 = stage.fp1 * self.pole_scale
        fp2 = stage.fp2 * self.parasitic_scale
        # The stage must still peak: its zero below its first pole, below its second pole.
        if not 0 < fz < fp1 < fp2:
            raise ValueError("the corner moves a CTLE zero above a pole")
        return fz, fp1, fp2


# The nominal corner: every frequency as the catalog defines it.
NOMINAL_CORNER = CtleCorner()


def candidate_response(
    candidate: CtleV2Candidate,
    frequencies,
    afe_bandwidth: float | None = DEFAULT_AFE_BANDWIDTH,
    corner: CtleCorner | None = None,
    start: str = "input",
) -> np.ndarray:
    """Response of shelf x low x mid x high CTLE x AFE at signed frequencies (cycles/UI).

    Arguments:
        afe_bandwidth: AFE -3 dB point in cycles/UI; None leaves the AFE out
            (useful to compare with v1).
        corner: PVT corner of the analog stages; None is the nominal corner.
        start: where the signal enters the chain. "input" (the receiver
            input) passes every stage. "hf_output" (the output of the
            high-frequency stage) skips the high stage: it shapes the noise
            generated inside that stage (sigma_HF).

    Signal order in the chain: high stage (the HF stage, first, as in
    published three-stage CTLEs), mid stage, low stage, shelf, AFE. The
    stages are linear, so the order changes nothing for the signal; it only
    decides which stages shape noise generated inside the chain.
    """
    if start not in RESPONSE_STARTS:
        raise ValueError(f"start must be one of {RESPONSE_STARTS}")
    frequencies = np.asarray(frequencies, dtype=float)
    # The nominal corner unless a PVT corner is given.
    corner = NOMINAL_CORNER if corner is None else corner
    # Start with the shelf stage; a corner moves its zero and pole together.
    response = analog_response(*candidate.shelf.analog(corner.zero_scale), frequencies)
    # The three v1 CTLE stages (one zero, two poles each, unity DC gain). Noise
    # injected at the HF stage's output does not pass the high stage itself.
    stages = [candidate.ctle.low, candidate.ctle.mid]
    if start == "input":
        stages.append(candidate.ctle.high)
    for stage in stages:
        # This stage's zero and poles in the corner (nominal: unchanged).
        stage_polynomials = ctle_analog(*corner.stage_frequencies(stage))
        response = response * analog_response(*stage_polynomials, frequencies)
    # Finally the AFE low-pass, unless it is switched off; a corner scales its bandwidth.
    if afe_bandwidth is not None:
        response = response * analog_response(*afe_analog(float(afe_bandwidth) * corner.afe_scale), frequencies)
    return response


def folded_noise_psd_v2(
    candidate: CtleV2Candidate,
    samples_per_ui: int,
    n_fft: int = 4096,
    afe_bandwidth: float | None = DEFAULT_AFE_BANDWIDTH,
    corner: CtleCorner | None = None,
    start: str = "input",
) -> np.ndarray:
    """Symbol-rate PSD of white noise after the shelf, CTLE and AFE.

    By default the noise enters at the receiver input. corner and start are
    passed to candidate_response: a PVT corner, and "hf_output" for noise that
    enters at the output of the high-frequency stage.

    Same formula as v1's ``cascade_folded_noise_psd``, with the shelf and AFE added:
    the input noise is white over -sps/2 <= f < sps/2 with unit variance per
    oversampled sample. Sampling once per UI folds every band f + m (m an integer)
    onto f, so the symbol-rate PSD is

        S(f) = (1/sps) * sum_m |H(f + m)|**2   for 0 <= f <= 0.5.

    Returned on np.fft.rfftfreq(n_fft, d=1), i.e. 0 .. 0.5 cycles/UI.
    """
    if samples_per_ui < 1:
        raise ValueError("samples_per_ui must be positive")
    if n_fft < 4 or n_fft % 2:
        raise ValueError("n_fft must be an even integer >= 4")
    # Output frequency grid: 0 .. 0.5 cycles/UI.
    frequencies = np.fft.rfftfreq(n_fft, d=1.0)
    # The white input noise extends to +/- half the oversampling rate.
    half_rate = samples_per_ui / 2
    # Accumulate the folded power here.
    psd = np.zeros(frequencies.size)
    # Visit every alias f + m that can land inside the input noise band.
    for image in range(-(samples_per_ui // 2 + 1), samples_per_ui // 2 + 2):
        # Frequencies of this alias band.
        shifted = frequencies + image
        # Keep only the part inside the half-open band [-sps/2, sps/2), so the
        # band edge is not counted twice.
        inside = (shifted >= -half_rate) & (shifted < half_rate)
        # Power gain of the receiver at those frequencies (in the corner, from the start point).
        response = candidate_response(candidate, shifted, afe_bandwidth, corner, start)
        # Add this alias's contribution.
        psd += np.where(inside, np.abs(response) ** 2, 0.0)
    # Divide by sps: unit variance per oversampled sample is spread over sps cycles/UI.
    return psd / samples_per_ui


# Large enough for the 1715-candidate catalog with both noise entry points
# (2 x 1715 entries) plus a PVT corner; each entry is a 2 KB array.
@lru_cache(maxsize=16384)
def noise_shaping_taps_v2(
    candidate: CtleV2Candidate,
    samples_per_ui: int,
    n_taps: int = 256,
    n_fft: int = 4096,
    afe_bandwidth: float | None = DEFAULT_AFE_BANDWIDTH,
    corner: CtleCorner | None = None,
    start: str = "input",
) -> np.ndarray:
    """Symbol-spaced FIR that turns unit white noise into the folded noise PSD.

    Filtering white noise of standard deviation sigma_in with these taps gives
    the noise a candidate sees at its sampler. The FIR is minimum-phase (energy
    at the start), and n_taps bounds how long a noise correlation it can carry.
    corner and start are as in folded_noise_psd_v2 (start="hf_output" for sigma_HF).
    Cached because each candidate's taps are reused in every scenario.
    """
    if n_taps < 1 or n_taps > n_fft:
        raise ValueError("n_taps must be between 1 and n_fft")
    # Folded power spectrum the noise must have.
    psd = folded_noise_psd_v2(candidate, samples_per_ui, n_fft, afe_bandwidth, corner, start)
    # A filter whose magnitude is sqrt(PSD) produces that spectrum from white noise.
    taps = minimum_phase_impulse(np.sqrt(psd), n_fft)[:n_taps]
    # Cached arrays are shared, so make them read-only to prevent accidental edits.
    taps.setflags(write=False)
    return taps


def filtered_impulse(
    impulse,
    response_fn,
    samples_per_ui: int,
    n_fft: int,
    lead_ui: int = 8,
    upsample: int = 1,
) -> np.ndarray:
    """Filter an oversampled impulse response in the frequency domain.

    Arguments:
        impulse: oversampled impulse response (samples_per_ui samples per UI).
        response_fn: function f -> complex response at signed frequencies (cycles/UI).
        n_fft: FFT length; must hold the whole filtered response, or its tail wraps
            around to the start.
        lead_ui: delay added to the output, in UI, so the response starts from
            near zero instead of at sample 0.
        upsample: if > 1, return the band-limited interpolation at
            samples_per_ui * upsample samples per UI.

    The samples keep summing to the DC gain (an impulse sample represents its
    time slot), so a one-UI rectangle convolution gives the response to one symbol.
    """
    impulse = np.asarray(impulse, dtype=float)
    if impulse.ndim != 1 or impulse.size == 0:
        raise ValueError("impulse must be a non-empty 1-D array")
    if n_fft < impulse.size or n_fft % 2:
        raise ValueError("n_fft must be even and at least the impulse length")
    if upsample < 1:
        raise ValueError("upsample must be a positive integer")
    # Signed FFT bin frequencies in cycles/UI (the sample spacing is 1/sps UI).
    frequencies = np.fft.fftfreq(n_fft, d=1.0 / samples_per_ui)
    # Spectrum of the zero-padded impulse, multiplied by the filter response.
    spectrum = np.fft.fft(impulse, n_fft) * response_fn(frequencies)
    # A delay of lead_ui UI is a linear phase exp(-j*2*pi*f*lead_ui).
    spectrum = spectrum * np.exp(-2j * np.pi * frequencies * lead_ui)
    # The Nyquist bin is shared by +sps/2 and -sps/2; zero it so interpolation
    # cannot create an artificial tone. The AFE leaves almost no energy there.
    spectrum[n_fft // 2] = 0.0
    if upsample > 1:
        # Band-limited interpolation: keep every existing frequency bin and add
        # empty bins for the new, higher frequencies.
        padded = np.zeros(n_fft * upsample, dtype=complex)
        half = n_fft // 2
        # Bins 0 .. half-1 are the non-negative frequencies.
        padded[:half] = spectrum[:half]
        # Bins half .. n_fft-1 are the negative frequencies; they go at the end.
        padded[-half:] = spectrum[half:]
        spectrum = padded
    # Back to time. ifft divides by the longer length, which scales the samples by
    # 1/upsample, so they still sum to the DC gain at the finer spacing.
    return np.real(np.fft.ifft(spectrum))


def rectangle_pulse(impulse, samples: int) -> np.ndarray:
    """Response to a one-UI rectangular symbol: the impulse convolved with `samples` ones.

    Equivalent to np.convolve(impulse, np.ones(samples)) but computed with a
    running sum, which is much faster for long, finely sampled responses.
    """
    impulse = np.asarray(impulse, dtype=float)
    n = impulse.size
    # cumulative[k] = impulse[0] + ... + impulse[k-1], with cumulative[0] = 0.
    cumulative = np.concatenate([[0.0], np.cumsum(impulse)])
    # Output sample m sums impulse[m - samples + 1 .. m], clipped to the array.
    m = np.arange(n + samples - 1)
    # Index one past the last term (cannot exceed n).
    upper = np.minimum(m + 1, n)
    # Index of the first term (cannot be below 0).
    lower = np.maximum(m + 1 - samples, 0)
    # A window sum is the difference of two running sums.
    return cumulative[upper] - cumulative[lower]
