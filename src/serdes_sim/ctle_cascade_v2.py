"""CTLE catalog and receiver responses for benchmark profile ml-equalizer-3stage-sim-v2.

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
from .ctle_cascade import ThreeStageCtle, three_stage_ctle_catalog

# Version tag written into every v2 artifact so results cannot be mixed with v1.
CATALOG_VERSION_V2 = "ml-equalizer-3stage-sim-v2"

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

    def analog(self) -> tuple[np.ndarray, np.ndarray]:
        """Numerator and denominator polynomials in descending powers of s (rad/UI)."""
        # Shelf off: return H(s) = 1 exactly, so shelf-0 candidates equal v1.
        if self.depth_db == 0:
            return np.array([1.0]), np.array([1.0])
        # Angular frequencies of the zero and the pole.
        wz = 2 * np.pi * self.fz
        wp = 2 * np.pi * self.fp
        # DC gain g = wz/wp makes the high-frequency gain g * wp/wz equal to 1.
        gain = wz / wp
        # Numerator g * (s/wz + 1), written as polynomial coefficients [1/wz, 1].
        numerator = gain * np.array([1.0 / wz, 1.0])
        # Denominator (s/wp + 1).
        denominator = np.array([1.0 / wp, 1.0])
        return numerator, denominator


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
        """Physical descriptors in [0, 1] for models: shelf depth, then v1's (u_L, u_M, u_H)."""
        shelf_fraction = self.shelf.depth_db / SHELF_DEPTH_DB[-1]
        return (shelf_fraction, *self.ctle.normalized_controls)


def ctle_v2_catalog(
    shelf_zero: float = DEFAULT_SHELF_ZERO,
    include_shelf: bool = True,
) -> tuple[CtleV2Candidate, ...]:
    """Return all 625 v2 candidates, or only the 125 shelf-off ones.

    Order: shelf code first, then the v1 catalog order, so the first 125 entries
    are the v1 catalog with the shelf off.
    """
    # With include_shelf=False only depth 0 (shelf off) is used: 125 candidates.
    depths = SHELF_DEPTH_DB if include_shelf else SHELF_DEPTH_DB[:1]
    # One ShelfSetting per depth, all sharing the same zero frequency.
    shelves = tuple(ShelfSetting(index, depth, shelf_zero) for index, depth in enumerate(depths))
    # Every shelf setting combined with every v1 tuple.
    return tuple(CtleV2Candidate(shelf, ctle) for shelf, ctle in product(shelves, three_stage_ctle_catalog()))


def v1_reference_candidate(shelf_zero: float = DEFAULT_SHELF_ZERO) -> CtleV2Candidate:
    """The v1 reference CTLE (L2-M2-H2) with the shelf off: ctle-S0-L2-M2-H2."""
    shelf_off = ShelfSetting(0, 0.0, shelf_zero)
    return CtleV2Candidate(shelf_off, three_stage_ctle_catalog()[V1_REFERENCE_INDEX])


def center_candidate(shelf_zero: float = DEFAULT_SHELF_ZERO) -> CtleV2Candidate:
    """The center of the 625-candidate catalog: ctle-S2-L2-M2-H2."""
    middle_shelf = ShelfSetting(2, SHELF_DEPTH_DB[2], shelf_zero)
    return CtleV2Candidate(middle_shelf, three_stage_ctle_catalog()[V1_REFERENCE_INDEX])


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


def candidate_response(
    candidate: CtleV2Candidate,
    frequencies,
    afe_bandwidth: float | None = DEFAULT_AFE_BANDWIDTH,
) -> np.ndarray:
    """Response of shelf x low x mid x high CTLE x AFE at signed frequencies (cycles/UI).

    afe_bandwidth=None leaves the AFE out (useful to compare with v1).
    """
    frequencies = np.asarray(frequencies, dtype=float)
    # Start with the shelf stage.
    response = analog_response(*candidate.shelf.analog(), frequencies)
    # Multiply in the three v1 CTLE stages (one zero, two poles each, unity DC gain).
    for stage in (candidate.ctle.low, candidate.ctle.mid, candidate.ctle.high):
        stage_polynomials = ctle_analog(stage.fz, stage.fp1, stage.fp2)
        response = response * analog_response(*stage_polynomials, frequencies)
    # Finally the AFE low-pass, unless it is switched off.
    if afe_bandwidth is not None:
        response = response * analog_response(*afe_analog(float(afe_bandwidth)), frequencies)
    return response


def folded_noise_psd_v2(
    candidate: CtleV2Candidate,
    samples_per_ui: int,
    n_fft: int = 4096,
    afe_bandwidth: float | None = DEFAULT_AFE_BANDWIDTH,
) -> np.ndarray:
    """Symbol-rate PSD of white receiver-input noise after the shelf, CTLE and AFE.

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
        # Power gain of the receiver at those frequencies.
        response = candidate_response(candidate, shifted, afe_bandwidth)
        # Add this alias's contribution.
        psd += np.where(inside, np.abs(response) ** 2, 0.0)
    # Divide by sps: unit variance per oversampled sample is spread over sps cycles/UI.
    return psd / samples_per_ui


@lru_cache(maxsize=4096)
def noise_shaping_taps_v2(
    candidate: CtleV2Candidate,
    samples_per_ui: int,
    n_taps: int = 256,
    n_fft: int = 4096,
    afe_bandwidth: float | None = DEFAULT_AFE_BANDWIDTH,
) -> np.ndarray:
    """Symbol-spaced FIR that turns unit white noise into the folded input-noise PSD.

    Filtering white noise of standard deviation sigma_in with these taps gives
    the noise a candidate sees at its sampler. The FIR is minimum-phase (energy
    at the start), and n_taps bounds how long a noise correlation it can carry.
    Cached because each candidate's taps are reused in every scenario.
    """
    if n_taps < 1 or n_taps > n_fft:
        raise ValueError("n_taps must be between 1 and n_fft")
    # Folded power spectrum the noise must have.
    psd = folded_noise_psd_v2(candidate, samples_per_ui, n_fft, afe_bandwidth)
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
