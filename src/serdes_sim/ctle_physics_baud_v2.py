"""Stage 5 ML gate: baud-rate physics, the physics selector without the A/2 record.

The Stage 2 selector (ctle_physics_v2) records the reference CTLE A twice: at
its lock, and half a UI later (A/2). Together they give A's pulse every half
UI (the T/2 pulse), which the transfer to other candidates needs: one sample
per UI cannot tell apart the frequencies that fold onto each other around
Nyquist (aliasing). A receiver with a baud-rate clock recovery may not be
able to sample half a UI off its lock. This module is the strongest physics
such a receiver has: the opponent of the Stage 5 ML headroom gate
(docs/design_doc/ML_EQUALIZER_V2_PLAN.md, section 9.2).

It records A, B and C only (``SelectorSettings(half_ui_reference=False)``).
B and C are other CTLE settings, so they see A's pulse through known
responses, H_B/H_A and H_C/H_A, which weight the folded frequencies
differently. The half-UI samples of A's pulse are therefore unknowns that
B's and C's pulses can reveal.

Steps:

1. Pulse fits, RLM, noise split, transfer, lock and figure of merit: the
   Stage 2 code, unchanged.
2. **Joint fit** (``estimate_half_samples``). x is A's T/2 pulse: its even
   samples are A's fitted pulse, its odd samples o are unknown. On B's
   explicit taps, B's fitted pulse is modeled as b = S_B(t_B) x: x filtered
   by H_B/H_A and sampled once per UI, t_B half-UI samples after A's lock
   (B locks on its own pulse). The cost

       sum_r sum_j (b_r[j] - (S_r(t_r) x)[j])**2 / v_r[j]
         + lam * (x / s)' Q (x / s)
         + sum_r ((t_r - mu_r) / sigma_r)**2

   is minimized over o (a closed form for given offsets) and over the
   offsets (a coarse-to-fine grid). v_r is the per-tap variance (fit noise
   plus model error), s is A's fitted cursor, Q and lam the pulse prior's
   precision and scale, mu and sigma the offset prior.
3. **Priors** (``build_prior``) come only from links outside the 80
   validation scenarios: 64 new continuous links (seed 9100). From each
   link's noise-free truth: the spectrum of A's cursor-normalized T/2 pulse,
   the prior's scale, the lock offsets of B and C, and the transfer's model
   error.

**A-only** is the weak baseline: the odd samples are the prior's conditional
mean given A's fit alone, so B and C serve only the noise split.

Units: time in UI; lock offsets in half-UI samples ("T/2 samples": one fine
step of the lock grid, 1/64 UI, is 1/32 of one); signals in PAM4 level
units (levels -3, -1, +1, +3).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

from . import ctle_physics_v2 as physics
from . import ctle_v2_validation_labels as labels
from .ctle_benchmark_v2 import (
    RECEIVER_PROFILES,
    CtleBenchmarkV2Config,
    CtleV2Evaluator,
    PreparedScenarioV2,
    ReceiverProfile,
    lock_sampling_phase,
    sample_symbol_spaced,
)
from .ctle_cascade_v2 import CtleV2Candidate, candidate_response

# Version of the baud-rate selector's definition (the joint fit, its priors
# and their links). Change it whenever one of them changes.
BAUD_SELECTOR_VERSION = "v2-baud-rate-selector-v1"

# How the half-UI samples are found: the joint fit (the gate's opponent), or
# from A's fit and the prior alone (the weak baseline).
METHOD_JOINT = "joint"
METHOD_A_ONLY = "a-only"
METHODS = (METHOD_JOINT, METHOD_A_ONLY)

# The prior links: new continuous scenarios, none of them a validation scenario.
PRIOR_COUNT = 64
PRIOR_SEED = 9100
PRIOR_PREFIX = "prior"
# The clock-recovery rules of the receiver profiles; each has its own priors.
PRIOR_RULES = ("mm", "bb")

# The prior spectrum is floored at this fraction of its maximum, so its
# inverse (the precision) stays finite where the pulse has no energy.
SPECTRUM_FLOOR = 1e-6

# Offset search: a coarse grid within this many prior standard deviations of
# the prior mean...
OFFSET_SPAN_SIGMAS = 4.0
# ... in steps of this many fine lock steps (4 x 1/64 UI = 1/16 UI) ...
COARSE_STEP = 4
# ... then every fine step within this many fine steps (1/16 UI) of the best coarse point.
FINE_SPAN = 4


# ------------------------------------------------------------------ priors
@dataclass(frozen=True, eq=False)
class RulePrior:
    """The baud-rate priors of one clock-recovery rule, from the prior links.

    Units: the spectrum is per real-FFT bin of the cursor-normalized T/2
    pulse; offsets are in T/2 samples; the model error is a variance per
    explicit tap, relative to A's cursor squared. (eq=False: arrays cannot
    be compared with ==.)
    """

    rule: str  # "mm" or "bb"
    spectrum: np.ndarray = field(repr=False)  # mean |FFT(x / cursor)|**2 per bin, floored (fft_size // 2 + 1 bins)
    scale: float  # lam: the maximum-likelihood scale of the prior precision
    offset_mean: tuple[float, ...]  # mean lock offset of each noise reference from A, T/2 samples
    offset_std: tuple[float, ...]  # its standard deviation (at least one fine step), T/2 samples
    model_error: tuple[float, ...]  # transfer misfit per explicit tap / cursor**2, per noise reference

    def __post_init__(self) -> None:
        # The rule must be one of the receiver profiles' rules.
        if self.rule not in PRIOR_RULES:
            raise ValueError(f"rule must be one of {PRIOR_RULES}")
        # The spectrum: a 1-D array of finite, positive values (its inverse is the precision).
        spectrum = np.asarray(self.spectrum, dtype=float)
        if spectrum.ndim != 1 or spectrum.size < 3 or not np.all(np.isfinite(spectrum)) or np.any(spectrum <= 0):
            raise ValueError("spectrum must be a 1-D array of finite, positive values")
        # The scale: a finite, positive number (bool is not a number here).
        if isinstance(self.scale, bool) or not (np.isfinite(self.scale) and self.scale > 0):
            raise ValueError("scale must be finite and positive")
        # One mean, spread and model error per noise reference.
        groups = (tuple(self.offset_mean), tuple(self.offset_std), tuple(self.model_error))
        if not groups[0] or len({len(group) for group in groups}) != 1:
            raise ValueError("offset_mean, offset_std and model_error need one value per noise reference")
        for group in groups:
            if any(isinstance(value, bool) or not np.isfinite(value) for value in group):
                raise ValueError("offset and model-error values must be finite numbers")
        # Spreads divide the offset penalty, so they must be positive; a variance cannot be negative.
        if any(value <= 0 for value in groups[1]):
            raise ValueError("offset_std must be positive")
        if any(value < 0 for value in groups[2]):
            raise ValueError("model_error must be non-negative")
        # Store plain floats and tuples, and a read-only spectrum.
        spectrum = spectrum.copy()
        spectrum.setflags(write=False)
        object.__setattr__(self, "spectrum", spectrum)
        object.__setattr__(self, "scale", float(self.scale))
        object.__setattr__(self, "offset_mean", tuple(float(value) for value in groups[0]))
        object.__setattr__(self, "offset_std", tuple(float(value) for value in groups[1]))
        object.__setattr__(self, "model_error", tuple(float(value) for value in groups[2]))


@dataclass(frozen=True, eq=False)
class BaudRatePrior:
    """The priors of every clock rule, with the references and links they come from."""

    reference_ids: tuple[str, ...]  # A, then the noise references, as in the selector settings
    fft_size: int  # FFT length of the spectra (the selector's transfer_fft_size), T/2 samples
    rules: dict  # rule -> RulePrior
    link_ids: tuple[str, ...]  # IDs of the links the priors come from

    def __post_init__(self) -> None:
        # A and at least one noise reference.
        if len(tuple(self.reference_ids)) < 2:
            raise ValueError("reference_ids must hold A and at least one noise reference")
        # The FFT length: an even integer, as the selector's.
        if isinstance(self.fft_size, bool) or not isinstance(self.fft_size, (int, np.integer)) or self.fft_size < 4 or self.fft_size % 2:
            raise ValueError("fft_size must be an even integer of at least 4")
        # Every rule's prior: of that rule, with one bin per real-FFT bin and one value per noise reference.
        if not self.rules:
            raise ValueError("rules must hold at least one clock rule's prior")
        for rule, prior in self.rules.items():
            if not isinstance(prior, RulePrior) or prior.rule != rule:
                raise ValueError(f"rules[{rule!r}] must be the RulePrior of rule {rule!r}")
            if prior.spectrum.size != self.fft_size // 2 + 1:
                raise ValueError("every spectrum needs fft_size // 2 + 1 bins")
            if len(prior.offset_mean) != len(tuple(self.reference_ids)) - 1:
                raise ValueError("every rule's prior needs one offset per noise reference")
        # Tuples and a plain dict, so the prior pickles and prints simply.
        object.__setattr__(self, "reference_ids", tuple(self.reference_ids))
        object.__setattr__(self, "fft_size", int(self.fft_size))
        object.__setattr__(self, "rules", dict(self.rules))
        object.__setattr__(self, "link_ids", tuple(self.link_ids))

    def rule(self, rule: str) -> RulePrior:
        """The prior of one clock rule (a clear error if the prior has none for it)."""
        if rule not in self.rules:
            raise ValueError(f"the prior has no clock rule {rule!r} (it has {', '.join(self.rules)})")
        return self.rules[rule]

    def summary(self) -> dict[str, object]:
        """The prior in a few numbers, for manifests and reports (offsets also in UI)."""
        rules = {}
        for rule, prior in self.rules.items():
            rules[rule] = {
                "scale": prior.scale,
                # One T/2 sample is half a UI.
                "offset_mean_ui": [value / 2 for value in prior.offset_mean],
                "offset_std_ui": [value / 2 for value in prior.offset_std],
                "model_error": list(prior.model_error),
            }
        return {
            "selector_version": BAUD_SELECTOR_VERSION,
            "reference_ids": list(self.reference_ids),
            "fft_size": self.fft_size,
            "links": len(self.link_ids),
            "rules": rules,
        }

    def to_json(self) -> dict[str, object]:
        """Everything in the prior, spectra included, for prior.json."""
        content = self.summary()
        content["link_ids"] = list(self.link_ids)
        # The offsets in T/2 samples and the full spectra, as the selector uses them.
        for rule, prior in self.rules.items():
            content["rules"][rule]["offset_mean_t2"] = list(prior.offset_mean)
            content["rules"][rule]["offset_std_t2"] = list(prior.offset_std)
            content["rules"][rule]["spectrum"] = [float(value) for value in prior.spectrum]
        return content


def prior_links(config: CtleBenchmarkV2Config, count: int = PRIOR_COUNT, seed: int = PRIOR_SEED) -> tuple:
    """The prior links: new continuous scenarios (another seed), renamed 'prior-01', 'prior-02', ...

    The Stage 2 continuous generator draws them, from the same ranges as the
    validation family but with other values and seeds (seed + 1 .. seed +
    count). The new IDs keep them apart from the validation scenarios.
    """
    items = labels.label_scenarios(config, ("continuous",), count, seed)
    return tuple(replace(item, scenario_id=f"{PRIOR_PREFIX}-{k + 1:02d}") for k, item in enumerate(items))


# ------------------------------------------------------------- building blocks
def fine_step(resolution: int) -> float:
    """One step of the lock grid (1/resolution UI), in T/2 samples: 2 / resolution."""
    return 2.0 / resolution


def explicit_taps(config: CtleBenchmarkV2Config, settings: physics.SelectorSettings) -> int:
    """Free taps of a pulse fit, from cursor -pulse_pre to cursor +explicit_post_ui (45).

    The joint fit uses B's and C's pulses on these taps only: the later taps
    are a smooth exponential fit, which carries no aliasing information.
    """
    return config.pulse_pre + 1 + settings.explicit_post_ui


def noise_reference_items(settings: physics.SelectorSettings, resolution: int) -> tuple[physics.ReferenceSetting, ...]:
    """The noise references of the acquisition plan (B, C, ...), in their order."""
    return tuple(
        item
        for item in physics.reference_settings(settings, resolution)
        if item.name not in (physics.SETTING_A, physics.SETTING_A_HALF)
    )


def pulse_precision(spectrum: np.ndarray, fft_size: int, window: int) -> np.ndarray:
    """Precision matrix of the pulse prior on the first `window` T/2 samples.

    The prior is a stationary Gaussian with the given spectrum, periodic over
    fft_size samples. Its precision is circulant, with first column
    irfft(1 / spectrum). Restricted to the window, it is the precision of the
    window's samples given that every sample outside the window is zero,
    which holds for a pulse.
    """
    # First column of the circulant precision.
    column = np.fft.irfft(1.0 / np.asarray(spectrum, dtype=float), fft_size)
    # Element (i, j) is column[(i - j) mod fft_size]; the column is even, so the matrix is symmetric.
    index = np.subtract.outer(np.arange(window), np.arange(window)) % fft_size
    return column[index]


def transfer_matrix(ratio: np.ndarray, offset: float, rows: int, window: int, fft_size: int) -> np.ndarray:
    """Matrix S with (S @ x)[j] = the T/2 pulse x filtered by `ratio`, read at T/2 position 2j + offset.

    Arguments:
        ratio: the response H_r / H_A on the real-FFT grid of fft_size T/2 samples.
        offset: the reading position's shift, in T/2 samples (fractional).
        rows: the number of UI taps read (j = 0 .. rows - 1).
        window: the number of T/2 samples of x.

    x has its cursor at T/2 position 2 * pulse_pre, so row j = pulse_pre is
    the filtered pulse `offset` T/2 samples after x's cursor: that is B's
    cursor when offset is B's lock minus A's. The filter's impulse response,
    read `offset` later, is g[n] = irfft(ratio * exp(2j pi k offset / N))[n],
    with the Nyquist bin zeroed as in transfer_spectra; then
    S[j, m] = g[(2j - m) mod N] (a circular convolution).
    """
    bins = np.arange(ratio.size)
    # The response delayed by the offset: a phase ramp over the bins (a new array; ratio is not changed).
    shifted = ratio * np.exp(2j * np.pi * bins * offset / fft_size)
    # The Nyquist bin of a T/2 sequence is shared by + and - frequencies; zero it, as transfer_spectra does.
    shifted[-1] = 0.0
    response = np.fft.irfft(shifted, fft_size)
    # Element (j, m): the response at T/2 distance 2j - m, wrapped around the FFT window.
    index = (2 * np.arange(rows)[:, None] - np.arange(window)[None, :]) % fft_size
    return response[index]


def half_spaced_pulse(phase_pulse: np.ndarray, half_samples: np.ndarray) -> np.ndarray:
    """A's T/2 pulse: the UI samples at even positions, the half-UI samples (half a UI later) at odd ones."""
    pulse = np.empty(2 * phase_pulse.size)
    pulse[0::2] = phase_pulse
    pulse[1::2] = half_samples
    return pulse


def fit_noise_variance(fit: physics.PulseFit, levels: np.ndarray) -> float:
    """Noise variance of one fitted pulse tap: residual variance / (recorded samples x mean level power).

    For a known, nearly white pattern the least-squares tap errors are about
    uncorrelated, with this variance (level units squared).
    """
    return float(fit.residual_lags[0] / (fit.observations * np.mean(np.asarray(levels, dtype=float) ** 2)))


# ------------------------------------------------------------------- truth
@dataclass(frozen=True, eq=False)
class ReferenceTruth:
    """A scenario's true reference pulses for one clock rule (the simulator's noise-free truth)."""

    half_spaced: np.ndarray = field(repr=False)  # A's T/2 pulse at A's lock, cursor at 2 * pulse_pre (level units)
    pulses: dict = field(repr=False)  # noise reference name (B, C) -> its UI pulse at its own lock
    offsets: dict  # noise reference name -> its lock minus A's lock, T/2 samples


def true_fine_pulse(evaluator: CtleV2Evaluator, prepared: PreparedScenarioV2, candidate: CtleV2Candidate) -> np.ndarray:
    """The evaluator's pulse of one CTLE at the fine timing resolution, in the scenario's PVT corner."""
    config = evaluator.config
    # The true receiver response (the acquisition and the oracle use the same one).
    response = candidate_response(candidate, evaluator._frequencies, config.afe_bandwidth, prepared.scenario.corner)
    return evaluator._symbol_response(prepared.channel_impulse, response)


def reference_truth(
    evaluator: CtleV2Evaluator,
    prepared: PreparedScenarioV2,
    candidates: dict[str, CtleV2Candidate],
    settings: physics.SelectorSettings,
    rule: str,
) -> ReferenceTruth:
    """The true T/2 pulse of A and the true UI pulses and lock offsets of the noise references.

    Each setting locks on its own true pulse with `rule`, exactly as in
    simulate_acquisition, so these are the quantities the records measure.
    """
    config = evaluator.config
    resolution = config.timing_resolution
    pre, post = config.pulse_pre, config.pulse_post
    # A's pulse, its lock, and its samples at the lock and half a UI later.
    fine_a = true_fine_pulse(evaluator, prepared, candidates[settings.reference_id])
    instant_a, _ = lock_sampling_phase(fine_a, resolution, rule)
    half_spaced = half_spaced_pulse(
        sample_symbol_spaced(fine_a, instant_a, resolution, pre, post),
        sample_symbol_spaced(fine_a, instant_a + resolution // 2, resolution, pre, post),
    )
    pulses = {}
    offsets = {}
    for item in noise_reference_items(settings, resolution):
        # The noise reference's own pulse and lock.
        fine = true_fine_pulse(evaluator, prepared, candidates[item.candidate_id])
        instant, _ = lock_sampling_phase(fine, resolution, rule)
        pulses[item.name] = sample_symbol_spaced(fine, instant, resolution, pre, post)
        # Lock minus A's lock: fine steps times 2 / resolution T/2 samples per step.
        offsets[item.name] = (instant - instant_a) * fine_step(resolution)
    return ReferenceTruth(half_spaced=half_spaced, pulses=pulses, offsets=offsets)


def reference_ratios(
    candidates: dict[str, CtleV2Candidate], settings: physics.SelectorSettings, resolution: int
) -> dict[str, np.ndarray]:
    """H_r / H_A of every noise reference on the T/2 grid, by setting name.

    The same arithmetic as the catalog model's transfer ratios (nominal
    design, AFE left out because it cancels), so the values are identical.
    """
    frequencies = physics.transfer_frequencies(settings.transfer_fft_size)
    reference = candidate_response(candidates[settings.reference_id], frequencies, None)
    return {
        item.name: candidate_response(candidates[item.candidate_id], frequencies, None) / reference
        for item in noise_reference_items(settings, resolution)
    }


def half_sample_error(half_samples: np.ndarray, truth: ReferenceTruth, config: CtleBenchmarkV2Config) -> float:
    """Squared error of the half-UI samples against the truth, over A's true cursor squared."""
    true_half = truth.half_spaced[1::2]
    cursor = truth.half_spaced[2 * config.pulse_pre]
    return float(np.sum((np.asarray(half_samples) - true_half) ** 2) / cursor**2)


# ----------------------------------------------------------- prior builder
def build_prior(
    config: CtleBenchmarkV2Config,
    candidates: dict[str, CtleV2Candidate],
    settings: physics.SelectorSettings,
    links: Sequence,
    rules: Sequence[str] = PRIOR_RULES,
) -> BaudRatePrior:
    """The baud-rate priors from the noise-free truth of the prior links.

    links are scenario items with .scenario and .scenario_id (prior_links);
    they must never be validation scenarios. Per clock rule:

    * spectrum: the mean of |FFT(x / cursor)|**2 of A's true T/2 pulse x,
      floored at SPECTRUM_FLOOR of its maximum;
    * scale lam: maximum likelihood for the half-UI samples o given the UI
      samples a: under the prior, o | a is Gaussian with mean
      o_hat = -Q_oo^-1 Q_oe a and precision lam Q_oo, so the expected value of
      (o - o_hat)' Q_oo (o - o_hat) is (number of o) / lam;
    * offsets: mean and standard deviation of the true lock offsets of each
      noise reference from A (the spread at least one fine step);
    * model error: the mean squared misfit per explicit tap of the true noise
      reference pulse against the transferred true T/2 pulse of A at the true
      offset, over A's cursor squared.
    """
    links = tuple(links)
    if not links:
        raise ValueError("the prior needs at least one link")
    if settings.half_ui_reference:
        raise ValueError("the baud-rate prior is for settings without the A/2 record (half_ui_reference=False)")
    # The evaluator only prepares the links and lends its pulse helpers; its profile does not matter.
    evaluator = CtleV2Evaluator(RECEIVER_PROFILES["P1"], config)
    resolution = config.timing_resolution
    fft_size = settings.transfer_fft_size
    n_taps = physics.pulse_taps(config)
    window = 2 * n_taps
    cursor = 2 * config.pulse_pre
    rows = explicit_taps(config, settings)
    references = noise_reference_items(settings, resolution)
    ratios = reference_ratios(candidates, settings, resolution)
    if fft_size < window:
        raise ValueError("transfer_fft_size must hold the T/2 pulse (2 x pulse taps)")

    # 1) The truth of every link and rule.
    truths = {rule: [] for rule in rules}
    for item in links:
        prepared = evaluator.prepare(item.scenario)
        for rule in rules:
            truths[rule].append(reference_truth(evaluator, prepared, candidates, settings, rule))

    # Positions of the UI samples (even) and half-UI samples (odd) in a T/2 pulse.
    even = np.arange(0, window, 2)
    odd = even + 1
    priors = {}
    for rule in rules:
        # 2) The spectrum of the cursor-normalized T/2 pulses.
        normalized = [truth.half_spaced / truth.half_spaced[cursor] for truth in truths[rule]]
        spectrum = np.mean([np.abs(np.fft.rfft(pulse, fft_size)) ** 2 for pulse in normalized], axis=0)
        spectrum = np.maximum(spectrum, SPECTRUM_FLOOR * np.max(spectrum))
        # 3) The scale: how far the true half-UI samples are from the prior's interpolation of the UI samples.
        precision = pulse_precision(spectrum, fft_size, window)
        q_oo = precision[np.ix_(odd, odd)]
        q_oe = precision[np.ix_(odd, even)]
        forms = []
        for pulse in normalized:
            # o - o_hat, with o_hat = -Q_oo^-1 Q_oe a.
            residual = pulse[odd] + np.linalg.solve(q_oo, q_oe @ pulse[even])
            forms.append(float(residual @ q_oo @ residual))
        scale = odd.size / float(np.mean(forms))
        # 4) Offsets and model error of every noise reference.
        means, spreads, errors = [], [], []
        for item in references:
            values = np.array([truth.offsets[item.name] for truth in truths[rule]])
            means.append(float(np.mean(values)))
            # The sample standard deviation (none from one link), never below one fine step.
            spread = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            spreads.append(max(spread, fine_step(resolution)))
            misfits = []
            for truth in truths[rule]:
                matrix = transfer_matrix(ratios[item.name], truth.offsets[item.name], rows, window, fft_size)
                misfit = truth.pulses[item.name][:rows] - matrix @ truth.half_spaced
                misfits.append(float(misfit @ misfit) / (rows * truth.half_spaced[cursor] ** 2))
            errors.append(float(np.mean(misfits)))
        priors[rule] = RulePrior(rule, spectrum, scale, tuple(means), tuple(spreads), tuple(errors))
    return BaudRatePrior(
        reference_ids=(settings.reference_id, *settings.noise_reference_ids),
        fft_size=fft_size,
        rules=priors,
        link_ids=tuple(item.scenario_id for item in links),
    )


# ---------------------------------------------------------------- joint fit
@dataclass(frozen=True, eq=False)
class HalfUiEstimate:
    """The half-UI samples of A's pulse found by one method, with the joint fit's offsets."""

    method: str  # METHOD_JOINT or METHOD_A_ONLY
    half_samples: np.ndarray = field(repr=False)  # A's pulse half a UI after each of its UI taps (level units)
    offsets: dict  # noise reference name -> fitted lock offset from A, T/2 samples (joint only)
    cost: float  # the cost at the fitted offsets (joint); NaN for A-only
    evaluations: int  # offset pairs evaluated by the search (joint); 0 for A-only


def estimate_half_samples(
    fits: dict[str, physics.PulseFit],
    levels: np.ndarray,
    model: physics.CatalogModel,
    settings: physics.SelectorSettings,
    config: CtleBenchmarkV2Config,
    prior: BaudRatePrior,
    rule: str,
    method: str = METHOD_JOINT,
) -> HalfUiEstimate:
    """A's half-UI samples from the pulse fits of A and the noise references.

    fits maps a setting name (A, B, C) to its pulse fit; levels are the four
    transmitted levels (RLM levels) used in the fits. See the module
    docstring for the cost; the offsets are searched on the lock grid, first
    coarsely within OFFSET_SPAN_SIGMAS of the prior mean, then finely around
    the best coarse point.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    rule_prior = prior.rule(rule)
    fit_a = fits[physics.SETTING_A]
    phase_pulse = fit_a.pulse
    window = 2 * phase_pulse.size
    # A's fitted cursor: the scale of the pulse, so the prior applies to its normalized shape.
    scale = float(phase_pulse[config.pulse_pre])
    if not scale > 0:
        raise ValueError("A's fitted cursor must be positive")
    # The prior's precision on the T/2 window, split into half-UI (odd) and UI (even) positions.
    precision = pulse_precision(rule_prior.spectrum, prior.fft_size, window)
    even = np.arange(0, window, 2)
    odd = even + 1
    q_oo = precision[np.ix_(odd, odd)]
    q_oe = precision[np.ix_(odd, even)]

    if method == METHOD_A_ONLY:
        # The prior's conditional mean of o given a: minimizes (x/s)' Q (x/s) over o (s cancels).
        half = -np.linalg.solve(q_oo, q_oe @ phase_pulse)
        return HalfUiEstimate(method, half, {}, float("nan"), 0)

    # The prior terms of the cost for the unnormalized pulse x (the lam / s**2 weight).
    weight = rule_prior.scale / scale**2
    prior_matrix = weight * q_oo
    prior_vector = -weight * (q_oe @ phase_pulse)
    rows = explicit_taps(config, settings)
    step = fine_step(config.timing_resolution)
    references = noise_reference_items(settings, config.timing_resolution)
    # A's own fit noise reaches every data equation through the transfer of its UI samples.
    noise_a = fit_noise_variance(fit_a, levels)
    cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]] = {}

    def terms(position: int, steps: int) -> tuple[np.ndarray, np.ndarray, float]:
        """One noise reference's cost terms at an offset of `steps` fine steps: (matrix, vector, constant).

        With d = b - S_even a and per-tap variance v, the reference adds
        S_odd' V^-1 S_odd to the normal matrix, S_odd' V^-1 d to its right-hand
        side, and d' V^-1 d plus the offset penalty to the constant.
        """
        key = (position, steps)
        if key not in cache:
            item = references[position]
            fit = fits[item.name]
            # H_r / H_A of this reference: its row in the catalog model.
            ratio = model.transfer_ratios[model.noise_reference_indices[position]]
            matrix = transfer_matrix(ratio, steps * step, rows, window, prior.fft_size)
            s_even = matrix[:, even]
            s_odd = matrix[:, odd]
            # What the known UI samples of A do not explain.
            data = fit.pulse[:rows] - s_even @ phase_pulse
            # Per-tap variance: this fit's noise, A's noise through the transfer, and the model error.
            variance = (
                fit_noise_variance(fit, levels)
                + noise_a * np.sum(s_even**2, axis=1)
                + rule_prior.model_error[position] * scale**2
            )
            # A tap without any variance would get an infinite weight.
            if not np.all(variance > 0):
                raise ValueError("a data tap has zero variance: the fits have no noise and the prior no model error")
            weighted = s_odd / variance[:, None]
            # The offset prior: ((t - mu) / sigma)**2.
            penalty = ((steps * step - rule_prior.offset_mean[position]) / rule_prior.offset_std[position]) ** 2
            cache[key] = (s_odd.T @ weighted, weighted.T @ data, float(data @ (data / variance)) + penalty)
        return cache[key]

    def solve(offset_steps: tuple[int, ...]) -> tuple[float, np.ndarray]:
        """The cost (up to a constant) and the best half-UI samples for one tuple of offsets."""
        normal = prior_matrix.copy()
        right = prior_vector.copy()
        constant = 0.0
        for position, steps in enumerate(offset_steps):
            matrix, vector, value = terms(position, steps)
            normal += matrix
            right += vector
            constant += value
        # The minimizer of a quadratic cost: normal @ o = right; its cost is constant - right' o.
        half = np.linalg.solve(normal, right)
        return constant - float(right @ half), half

    # Coarse grid: around each prior mean (on the lock grid), within OFFSET_SPAN_SIGMAS spreads.
    coarse_axes = []
    for position in range(len(references)):
        center = int(round(rule_prior.offset_mean[position] / step))
        reach = max(1, int(np.ceil(OFFSET_SPAN_SIGMAS * rule_prior.offset_std[position] / (COARSE_STEP * step))))
        coarse_axes.append([center + COARSE_STEP * k for k in range(-reach, reach + 1)])
    coarse = list(itertools.product(*coarse_axes))
    # The first tuple with the lowest cost (min keeps the first one on a tie).
    best = min(coarse, key=lambda offsets: solve(offsets)[0])
    # Fine grid: every lock step within FINE_SPAN steps of the best coarse tuple.
    fine = list(itertools.product(*[[k + j for j in range(-FINE_SPAN, FINE_SPAN + 1)] for k in best]))
    best = min(fine, key=lambda offsets: solve(offsets)[0])
    cost, half = solve(best)
    offsets = {item.name: int(steps) * step for item, steps in zip(references, best)}
    return HalfUiEstimate(method, half, offsets, cost, len(coarse) + len(fine))


# ---------------------------------------------------------------- selector
@dataclass(frozen=True, eq=False)
class BaudRatePrediction:
    """The baud-rate selector's prediction, and the half-UI samples it used."""

    prediction: physics.SelectorPrediction  # the same fields as the Stage 2 selector's
    estimate: HalfUiEstimate  # how A's T/2 pulse was completed


def run_baud_rate_selector(
    acquisition: physics.ReferenceAcquisition,
    model: physics.CatalogModel,
    profile: ReceiverProfile,
    config: CtleBenchmarkV2Config,
    settings: physics.SelectorSettings,
    prior: BaudRatePrior,
    method: str = METHOD_JOINT,
) -> BaudRatePrediction:
    """Predict every candidate's eye SNR from an A, B, C acquisition (no A/2) and choose the best.

    The steps are those of ctle_physics_v2.run_selector, except that A's
    T/2 pulse is completed by estimate_half_samples instead of the A/2 fit.
    """
    if settings.half_ui_reference:
        raise ValueError("baud-rate physics needs settings without the A/2 record (half_ui_reference=False)")
    cursor = config.pulse_pre
    resolution = config.timing_resolution
    # The acquisition, the settings, the model and the prior must use the same reference CTLEs, in order.
    expected = (settings.reference_id, *settings.noise_reference_ids)
    used = tuple(item.candidate_id for item in acquisition.settings)
    model_ids = (model.candidate_ids[model.reference_index], *(model.candidate_ids[row] for row in model.noise_reference_indices))
    if not used == expected == model_ids:
        raise ValueError("the acquisition, the settings and the catalog model use different reference CTLEs")
    if prior.reference_ids != expected or prior.fft_size != settings.transfer_fft_size:
        raise ValueError("the prior was built for other reference CTLEs or another transfer FFT size")
    # 1) Level mismatch from the records (all at phase 0), then the levels sent.
    rlm = physics.estimate_rlm(acquisition, config, settings)
    levels = physics.rlm_levels(rlm)
    sent = levels[acquisition.symbols]
    # 2) Pulse fit of every setting with those levels.
    fits = {
        item.name: physics.fit_pulse(acquisition.samples[item.name], acquisition.rows[item.name], sent, config, settings)
        for item in acquisition.settings
    }
    # 3) A's half-UI samples, then A's T/2 pulse and its spectrum (zero-padded).
    estimate = estimate_half_samples(fits, levels, model, settings, config, prior, profile.timing, method)
    half_spaced = half_spaced_pulse(fits[physics.SETTING_A].pulse, estimate.half_samples)
    if settings.transfer_fft_size < half_spaced.size:
        raise ValueError("transfer_fft_size must hold the T/2 pulse (2 x pulse taps)")
    reference = np.fft.rfft(half_spaced, settings.transfer_fft_size)
    # 4) Moved to every candidate; each candidate's lock, and its pulse there.
    spectra = physics.transfer_spectra(reference, model)
    instants, sampling_offsets, locked = physics.lock_candidates(spectra, profile.timing, resolution)
    pulses = physics.sample_spectra(spectra, instants, cursor, physics.pulse_taps(config))
    # 5) Noise split on A and the noise references, by catalog row.
    rows_by_name = {physics.SETTING_A: model.reference_index}
    for item, row in zip(acquisition.settings[1:], model.noise_reference_indices):
        rows_by_name[item.name] = row
    split = physics.split_noise({rows_by_name[name]: fits[name] for name in rows_by_name}, model, settings)
    # 6) Figure of merit of every candidate.
    predicted = physics.predicted_eye_snr_db(
        pulses, physics.candidate_noise_lags(split, model), levels, split.variance("tx"), profile, cursor
    )
    # Self-check: each noise reference's own fit against its transferred pulse.
    misfit = {}
    for item, row in zip(acquisition.settings[1:], model.noise_reference_indices):
        fitted = fits[item.name].pulse
        misfit[item.name] = float(np.sum((fitted - pulses[row]) ** 2) / fitted[cursor] ** 2)
    prediction = physics.SelectorPrediction(
        candidate_ids=model.candidate_ids,
        predicted_db=predicted,
        chosen_index=int(np.argmax(predicted)),
        rlm=rlm,
        noise=split,
        sampling_offset_ui=sampling_offsets,
        timing_locked=locked,
        transfer_misfit=misfit,
        acquisition_symbols=acquisition.acquisition_symbols,
    )
    return BaudRatePrediction(prediction=prediction, estimate=estimate)
