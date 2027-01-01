# Changelog

## Unreleased

**ML equalizer V2, Stage 1a: benchmark profile `ml-equalizer-3stage-sim-v2`** (the V1 benchmark, its code and its Phase 2–5 data stay unchanged)
- `ctle_cascade_v2`: 625-candidate catalog (a low-frequency shelf stage, 0–6 dB, in front of the unchanged V1 stages; shelf code 0 is exactly V1), a 4th-order Bessel–Thomson AFE, and analog responses applied on an FFT grid for both signal and noise.
- `ctle_benchmark_v2`: receiver profiles P1–P4 (three FFE lengths and an FFE + 4-tap DFE), Mueller–Müller and bang-bang clock-recovery proxies at 1/64 UI, NEXT/FEXT crosstalk that passes through the victim's CTLE, noise added after the CTLE, a 200-UI pulse window, CMIS-style LTP, an exact fast DFE, a least-squares trainer, and an N-control coarse-to-fine search.
- `ctle_v2_diagnostic`: the Stage 1a command; measures every profile over a declared 24-scenario grid with 125 and 625 candidates and reports oracle headroom, best-constant regret, near ties, coarse-to-fine regret, shelf benefit and the Stage 1 gate.
- `ctle_v2_analysis`: analysis of a finished diagnostic run, without new measurements. It reports eye SNR levels, the gate without links that fail with any CTLE, factor breakdowns, lookup policies with leave-one-out regret, the shelf fixed at one code, catalog-edge effects, the score landscape and measurement health, and optionally compares two runs of the same grid candidate by candidate (for example NLMS against LS). It writes `analysis.md` and `analysis.json`.
- `ctle_v2_range_probe`: the catalog-range probe. It adds stronger codes below code 0 to every V1 stage (each zero ladder continued with its average step, same poles; codes 0–4 unchanged), measures the 1,715-candidate catalog for P1 and P4 on the Stage 1a grid, and reports the range gain over the 625-candidate catalog against a pre-registered 0.2 dB decision rule. An optional check confirms that the 625 shared candidates reproduce a Stage 1a run. Its output directory can also be read by `ctle_v2_analysis`, whose catalog-position table now shows each control's own code range.
- `eye.histogram_ltp`: new `peak_rule="average"` for the CMIS LTP definition; the default `"minimum"` keeps V1 results unchanged.

**ML equalizer V2, Stage 1b: benchmark profile `ml-equalizer-3stage-sim-v2b`** (every new term defaults to off, which reproduces Stage 1a bit for bit)
- `ctle_cascade_v2`: the 1,715-candidate catalog (`ctle_v2_catalog(extra_codes=2)`: every stage at codes −2..4, codes 0–4 unchanged; center `ctle-S2-L1-M1-H1`), with the extended stage settings moved here from the range probe; PVT corners (`CtleCorner`: zero, pole, parasitic-pole and AFE scales); and a second noise entry point at the HF stage's output (`start="hf_output"`), with the HF stage first in the chain.
- `ctle_benchmark_v2`: reflections at fractional delays (`FractionalEcho`), a transmitter with 3-tap FFE, RLM and TX noise (`TransmitterImpairment`), σ_HF, random jitter to first order (`pulse_slope`), a drifting aggressor clock (`CrosstalkImpairment.frequency_offset_ppm`, `drifting_crosstalk`) and the PVT corner as scenario fields; six new random streams appended after the Stage 1a ones; and a coarse grid for any number of codes (`coarse_codes`: {0, 2, 4} for five codes, {−2, 1, 4} for seven).
- `channel.add_fractional_echoes` and `tx.apply_symbol_spaced_fir`: the channel helpers behind the reflections and the TX FFE.
- `ctle_v2b_diagnostic`: the Stage 1b command. It measures all 1,715 candidates for P1–P4 in 72 scenarios (the 24 Stage 1a scenarios, their extended versions and 24 one-term stress variants), reports the Stage 1a metrics per family and catalog (125, 625, 1,715), the range and shelf benefits, paired changes against the base scenarios and the Stage 1b gate, and checks the base family against a Stage 1a run (`--check-against`).
- `ctle_v2_range_probe`: uses the catalog code now in `ctle_cascade_v2`; its results are unchanged.
- `ctle_v2b_analysis`: analysis of a finished Stage 1b run, with no new measurements: the gate recomputed, pass or fail at the 11 dB floor, timing shifts of the best candidates, the regret of a stale choice, catalog edges, the score surface, fixed-setting baselines (leave-one-out constant and loss table, settings chosen on the base family), coarse-to-fine against the V2 plan's quality bar, and extended-minus-base changes. It merges the folders of a run split by profile and writes `analysis.md` and `analysis.json`.
- `examples/ml_results_figure.py`: draws the README's Stage 1b results figure (`docs/figures/ml_stage1b_results.png`) from a finished run, through `ctle_v2b_analysis`: the gate's headroom per profile and catalog, and the mean regret of four ways of choosing the CTLE against the V2 target. Tested in `tests/test_ml_results_figure.py`.
- `ctle_v2b_diagnostic`: corrected description of the `refl-echo` stress variant (the echo is inside the FFE span of P2 and P3). Text only: it appears in the manifest and the report, never in a seed or a score.

**ML equalizer V2, Stage 2: physics selector `v2-physics-selector-v1`** (no benchmark change: the Stage 1b profile and its labels stay as they are)
- `ctle_physics_v2`: the physics selector. A simulated reference acquisition (PRBS13 at four settings, A, A/2, B and C, in four interleaved rounds of 100 settle plus 1,000 recorded symbols: 17,600 symbols, with its own random streams), a least-squares pulse fit with an exponential tail, an RLM estimate, the T/2 pulse of A moved to every candidate by the nominal response ratio, each candidate's lock by the evaluator's rule, a non-negative noise split over five sources, and a closed-form figure of merit (Wiener FFE, ideal-feedback DFE). Also the oracle (the same figure of merit on the true pulses and noise) and an operation count.
- `ctle_v2_validation_labels`: Stage 2 validation labels with the Stage 1b benchmark, in the Stage 1b file layout: 32 `continuous` scenarios (Latin hypercube over nine factors) and 24 `stress-drift` scenarios (the Stage 1b stress variants with drifting aggressors).
- `ctle_v2_selector`: the Stage 2 diagnostic and gate. It rebuilds every labeled scenario and checks it against its manifest, runs the four-setting and three-setting designs and the oracle, and reports regret, top-5 regret, rank correlation, bias, lock error, noise-split conditioning and RLM error, next to the reference CTLE, coarse-to-fine (replayed on the labels) and a leave-one-out loss table. The gate: mean regret at most 0.1 dB per profile on the `extended`, `continuous` and `stress-drift` families, with no invalid choice.
- `examples/ml_results_figure.py`: `--selector <selector run>` adds the physics selector as the last row of the right panel (its `extended`-family regret, on the same scenarios as the Stage 1b rows); the right panel is now titled "Ways to choose the CTLE", and the figure moved to `docs/figures/ml_results.png`.
- `ctle_v2_checkpoint`: checkpoints for long runs. `ctle_v2_validation_labels` and `ctle_v2_selector` keep each finished task in `<output>.checkpoint/` and continue a stopped run with `--resume`; a checkpoint of other settings or versions is refused, and a resumed run writes the same files as an uninterrupted one.

**Stage 2 results (2026-12-31)**
- The gate passed for every profile: the four-setting design's mean regret on the 80 validation scenarios is P1 0.024, P2 0.037, P3 0.035 and P4 0.060 dB, with no invalid choice. Coarse-to-fine, replayed on the labels: 0.050, 0.012, 0.004 and 0.124 dB, from about 11 million symbols against 17,600.
- The oracle's mean regret is below 0.003 dB; the remaining error comes from the noise split. Without setting C the regret grows 1.4–2×.
- The labels run (224 tasks, 225 minutes) and the selector run (128 scenarios, 40 minutes) finished without a stop, with the recipe now in the commands document.

**ML equalizer V2, Stage 3: fast evaluator `v2-fast-evaluator-v1`** (no benchmark change: the labels stay the full evaluator with LS)
- `ML_EQUALIZER_V2_PLAN.md` §9.1: the Stage 3 pre-registration, committed before any Stage 3 run: the gate (added regret of the fast choice over a full-evaluator choice with its own streams, mean at most 0.05 dB per profile on the 80 validation scenarios, for choosing among the physics top 5 and for the live coarse-to-fine search), the fast-check study (K = 1, 2, 3, 5 and a variance-weighted combined choice), the trainer (LS on 2,000 symbols for every profile; NLMS for P4 as a sensitivity only), the symbol accounting, the README wording, and the roadmap change (the Stage 5 ML gate on baud-rate physics runs before Stage 4).
- `ctle_fast_v2`: the fast evaluator. It is the Stage 1b evaluator with a 256-symbol settle, 2,000 LS training symbols and 8,000 measured symbols, and a new seed for every measurement (drifting aggressors start at a random phase). It charges 10,261–10,263 symbols per try (settle, FFE delay, training, measurement) and runs the coarse-to-fine search with one independent fast measurement per candidate.
- `ctle_v2_fast_diagnostic`: the Stage 3 diagnostic and gate. Per profile, scenario and draw (4 draws), it measures the physics top 5 fast and on a full repeat, runs the search live with fast measurements and on the full repeat, and adds NLMS for P4. It reports the added regret with 95% intervals over scenarios, flips, the winner's optimism, consistency on the 81 coarse points, the fast-check study with weights set on 24 calibration scenarios outside the 80, and the symbols of every method. `--check-selector` compares the physics top 1 with the Stage 2 run; `--resume` continues a stopped run.

**Stage 3 results (2027-01-01)**
- The gate failed and is recorded as pre-registered; the fast evaluator is not changed. Added regret, P1–P4: choosing among the physics top 5, 0.025–0.029 dB (passed); the live coarse-to-fine search, 0.059–0.081 dB (failed). No choice was invalid, and the physics top 1 matched the Stage 2 run in 320 of 320 cases.
- Mean regret over the 80 scenarios: physics top 1 0.024–0.060 dB from 17,600 symbols; fast search 0.084–0.189 dB from 1.14–1.18 million; long search (full repeat) 0.005–0.130 dB from 10.7–11.4 million. Physics uses about 65× fewer symbols than the fast search (about 41× with one fast check).
- Fast checks do not improve the physics choice (for P1–P3 they make it slightly worse; the combined rule gains 0.006–0.008 dB for P4 only), so K = 1 is recommended. One fast try has 0.12–0.14 dB of error near the best candidates (0.20–0.28 dB in `stress-drift`), against the planned 0.085 dB. NLMS for P4 reads 1.7 dB low and chooses worse than LS (0.093 against 0.060 dB); LS stays.
- The run (416 tasks) took 67 minutes with 6 workers, against an estimate of 2.5 hours.
- `ctle_v2_fast_diagnostic`: the report's fast-check verdict now names its rule ("measured rule, the pre-registered verdict") and states the combined rule's result next to it (`combined_helps` in `summary.json`). Text only: no number changes.

**ML equalizer V2, Stage 5 ML gate: baud-rate physics `v2-baud-rate-selector-v1`** (no benchmark change: the labels stay as they are)
- `docs/design_doc/ML_EQUALIZER_V2_PLAN.md` §9.2: the gate, frozen before any Stage 5 run (2027-01-01). Opponent: baud-rate physics (A, B and C; no A/2) with a joint fit of A's half-UI samples from B's and C's pulses, priors from 64 new links outside the 80, 17,592 symbols (13,200 also reported), the 0.1 dB limit per profile, and the decision for each outcome.
- `ctle_physics_v2`: `SelectorSettings.half_ui_reference`. The default (`True`) is the Stage 2 selector, bit for bit; `False` drops the A/2 record (13,200 symbols at the default lengths), and `run_selector` then refuses to run.
- `ctle_physics_baud_v2`: baud-rate physics. A joint, regularized least-squares fit of A's half-UI samples from B's and C's pulses through the known responses H_B/H_A and H_C/H_A, with the two lock offsets searched on the lock grid under a narrow prior; the A-only baseline (the prior's conditional mean); the priors from the noise-free truth of 64 links outside the 80 (spectrum, scale, offsets and model error per clock rule); and the selector, which reuses every other Stage 2 step.
- `ctle_v2_ml_gate`: the Stage 5 ML gate (`v2-stage5-ml-gate-v1`). It runs the four designs (`baud-rate`, `baud-rate-13200`, `a-only`, `four-setting`) on the 80 validation scenarios against the stored labels and reports the gate per profile, p95, each family, 95% intervals, the paired gap to `four-setting`, top-5 regret and, from the truth, the errors of the fitted offsets and of the half-UI samples. `--check-selector` compares `four-setting` with the Stage 2 run; `--resume` continues a stopped run.
- `ctle_v2_baud_rate_probe` (`v2-baud-rate-probe-v1`): the gate's designs on new continuous links (seed 7300), scored against the oracle, with no labels. It refuses links whose seeds belong to the validation, calibration or prior links; `--scales` adds longer records for the later P4 step. It rewrites a rough probe by the user on the production code.

**Stage 5 results (2027-01-01)**
- The probe (24 new links, seed 7300, scored against the oracle, 21 minutes): `baud-rate` mean regret 0.025–0.052 dB, 0.002–0.022 dB above `four-setting` with every interval including 0. The frozen settings were not changed.
- The gate closed every profile, so ML stops: `baud-rate` mean regret P1 0.028, P2 0.047, P3 0.048 and P4 0.083 dB on the 80 validation scenarios (limit 0.1 dB), with no invalid choice. The paired gap to `four-setting` (what A/2 is worth) is 0.004–0.023 dB; `a-only` loses 0.106–0.381 dB; `baud-rate-13200` 0.031–0.081 dB. `four-setting` matched the Stage 2 run in 320 of 320 choices.
- The joint fit's half-UI error (median) is 1.0e-3 (MM) and 1.7e-3 (BB) of A's cursor squared, against 1.7e-2 and 1.1e-2 for `a-only`; its mean lock-offset errors are 0.005–0.015 UI, within one lock step.
- The run (80 tasks) took 67 minutes with 6 workers.

**Documentation (Stage 5)**
- `ML_EQUALIZER_BENCHMARK_3STAGE_V2.md`: the Stage 5 baud-rate physics, its priors, the designs, the gate, the diagnostic and the probe; Stage 5 commands in `ML_EQUALIZER_COMMANDS.md`.
- The Stage 5 result in the plan (§9.2), the benchmark document (run time and result), the commands document, the proposal, the algorithm note (new section 8.6), `docs/RESULTS.md` and the README. The claim that physics cannot see aliasing without A/2 is corrected, with a dated note, in the plan (§1, §5.2, §5.5), the algorithm note (§6.4), the proposal and the results page.

**README rework (2027-01-01)** (no benchmark code or result changes)
- `README.md`: rewritten in plain words and cut to about 1,000 words, under a new title, "SerDes Equalizer Lab: pick the best PAM4 CTLE setting without a search": the question, a three-sentence answer, one figure, three practical results, "Try it", the tutorials, links, limits and license.
- `docs/RESULTS.md` (new): the words, the four receivers, the test links and every stage's result, moved from the README.
- `docs/PACKAGE_GUIDE.md` (new): the DSP library, every module (the V2 modules included), the examples, validation and limits, the project layout, the video and history, moved from the README.
- `examples/selection_cost_figure.py` (new): the README's figure, `docs/figures/selection_cost.png`. It plots the symbols used before the choice (log axis) against the mean eye SNR lost for the physics selector, the fast search and the long search, as the mean and range over P1–P4. It reads the Stage 3 run's `summary.json` only and refuses a quick run. Tested in `tests/test_selection_cost_figure.py`.
- `examples/pick_ctle.py` (new): one new continuous link (seed 8001, outside every validation, calibration, prior and probe link). It prints the physics pick, the true best of all 1,715 settings and the fixed reference setting. Worker processes build the selector's table in pieces (each row depends only on its own setting, so the table is the same) and measure every setting. Tested in `tests/test_pick_ctle.py` on a 54-setting subset, without comparing numbers between machines.
- `examples/ml_results_figure.py`: its figure now belongs to `docs/RESULTS.md` (text only).
- `CITATION.cff` (new).
- Removed the root `serdes_model_sim.ipynb`, the uncleaned original. `legacy/serdes_model_sim.ipynb` is the cleaned archive that `docs/PROVENANCE.md` describes; the original stays in the git history.
- `ML_EQUALIZER_COMMANDS.md`: the example and the README figure's command. `CLAUDE.md`: the README rules.

**Documentation (Stage 3)**
- `ML_EQUALIZER_BENCHMARK_3STAGE_V2.md`: the Stage 3 fast evaluator, its symbol accounting and the diagnostic; Stage 3 commands in `ML_EQUALIZER_COMMANDS.md` (the long-run recipe, with `--resume`).
- The Stage 3 result in the benchmark document, the plan (§9.1), the commands document, the proposal, the algorithm note (new section 8.5) and the README (a Stage 3 section; "600 times" now refers to the long search, and the headline compares physics with the measured fast search: about 65× fewer symbols before the choice, about 41× with one fast check).
- README, `ML_EQUALIZER_PROPOSAL.md`, `ML_EQUALIZER_ALGORITHM_AND_MODEL.md` and `CLAUDE.md`: "600 times fewer symbols" is now stated against the long, 100,000-symbol search (Stage 3 measures the fast one); the roadmap runs the Stage 5 ML gate right after Stage 3, before Stage 4; Stage 3 status.

**Documentation (Stage 2)**
- `ML_EQUALIZER_BENCHMARK_3STAGE_V2.md`: the Stage 2 selector, its design choices, the validation labels, the diagnostic and its cost; Stage 2 commands in `ML_EQUALIZER_COMMANDS.md`.
- `ML_EQUALIZER_COMMANDS.md`: a "Long runs" section with the recipe that worked (keep the PC awake, a foreground run in its own window with `python -u`, `--workers 6` and `Tee-Object`, `--resume` after a stop, how to tell a stall) and what went wrong before it; measured run times; the stage table with the Stage 2 results.
- README: the Stage 2 results (the headline, the figure's physics row, a Stage 2 section with the 80-scenario table, the findings and the limits), the updated plan and the new modules.
- `ML_EQUALIZER_ALGORITHM_AND_MODEL.md` (now tracked): the algorithm as built (the four-setting interleaved acquisition, the seven selector steps, the cost), the roadmap and the Stage 2 results (section 8.4). `ML_EQUALIZER_PROPOSAL.md` (revision 3) and `ML_EQUALIZER_BENCHMARK_3STAGE_V2.md`: Stage 2 status and result.

**Documentation (Stage 1b)**
- `ML_EQUALIZER_BENCHMARK_3STAGE_V2.md`: the Stage 1b profile and diagnostic; Stage 1b commands in `ML_EQUALIZER_COMMANDS.md`.
- `ML_EQUALIZER_BENCHMARK_3STAGE_V2.md`: the Stage 1b analysis, and the corrected `refl-echo` description.
- `ML_EQUALIZER_COMMANDS.md`: rewritten for clarity: a stage map with diagrams, one section per stage, and the result of each run.
- `ML_EQUALIZER_PROPOSAL.md`: revision 2, rewritten for V2 (hypotheses, rules, receiver model, the V1 result and its lessons, the V2 approach, baselines, data, roadmap and status, pass bar), with Mermaid diagrams.
- `README.md`: leads with the ML track (new title, the Stage 1b results figure, the selector, results so far and the bar to beat); the DSP library and tutorials follow. The `pyproject.toml` description matches.
- `README.md`: rewritten in simple English for newcomers: the problem in one minute (with diagrams), a glossary, the four receivers P1–P4, the test links, how to read the figure, the V2 plan and its target.

**Documentation**
- `ML_EQUALIZER_V2_PLAN.md` (revision 3), `ML_EQUALIZER_V1_AUDIT.md`, `PAM4_SERDES_REFERENCE_NOTES.md` and the V2 benchmark definition `ML_EQUALIZER_BENCHMARK_3STAGE_V2.md`; Stage 1a and catalog-range probe commands in `ML_EQUALIZER_COMMANDS.md`.
- Line-by-line inline comments in every module of `src/serdes_sim/`. Only comments were added: the code and docstrings are unchanged (each file's syntax tree is identical to the previous version).

## 0.2.0

**New modules (behavior migrated from the original `serdes_model_sim.ipynb`; package implementations are separate)**
- `slicer`: decision-directed `adaptive_slicer` (threshold rules `midpoint`, `equal_q`, `legacy`), `windowed_thresholds`, block level estimators (`estimate_levels_top_bins` as in the original, robust `estimate_levels_peaks` and `estimate_levels_kmeans`), `soft_slice`, `fine_tune_levels`, `slicer_snr_db`.
- `hybrid`: `lms_mlse_hybrid`, an FFE followed by a Viterbi detector with explicit decision-delay alignment, out-of-sample scoring, and response modes `estimate`, `cascade`, `target` and the original's mismatched `channel`; `use_ffe=False` gives the maximum-likelihood receiver on the raw samples.

**Verification**
- The slicer ports reproduce the original notebook code (decisions identical, thresholds to machine precision) on random inputs; a small golden file generated by running the original code pins this in the tests.

**Findings about the original code**
- The original hybrid experiment never measured anything: no decision-delay alignment, results scored against the same-index symbol, symbol error rate about 0.75 (chance) for every stage.
- The original threshold correction `(s1 - s0)**2 / (2 * (m1 - m0))` is non-negative whichever level is noisier and negligible; the equal-Q rule is the principled version.
- The "four tallest histogram bins" level estimator found the right levels in only 3 to 16 of 20 trials at every noise level tested; smoothed peaks and k-means succeeded in 20 of 20.

**Documentation**
- Notebook 7 (`07_adaptive_slicer_and_lms_mlse_hybrid`); guide, validation, provenance and README updated.
- Legacy notebooks archived with saved outputs cleared. Reed-Solomon code is no longer vendored there; the legacy experiment imports the published `reedsolo` package.
- RF PA/DPD material moved to a separate legacy notebook, outside the wireline tutorial set.
- Provenance and third-party notices now identify copied/adapted serdespy code. IEEE-derived committed outputs and golden measurements were removed; tutorials and the overview use the synthetic channel.

## 0.1.0

**New modules**
- `pda`: peak-distortion analysis (worst-case eye, ISI summary, exhaustive reference).
- `mlse`: PAM4 Viterbi detector and response estimation.
- `ctle_tuning`: noise-aware CTLE search using the FFE's MMSE with colored, aliased noise; `ctle.folded_noise_psd` and `ctle.noise_shaping_taps` supply the matching noise model.
- `fec`: Reed-Solomon codec (Berlekamp-Massey, Chien, Forney), KP4 study model, failure-probability formula, per-codeword error counting from simulated links.
- `touchstone`, `datasets`: Touchstone reader/writer, differential S21, impulse response from a measured channel, optional IEEE 802.3ck example channel (not shipped; `scripts/fetch_ieee_channel.py`).
- `fixed_point`: coefficient quantizer; `LinkConfig(tap_bits=..., tap_full_scale=...)`.
- `plotting`: eye (density), pulse, and BER plots with confidence bars.

**Extended**
- `adapt`: least-squares training (`ls_ffe_dfe`), partial-response `target` training.
- `link`: receiver options FFE / DFE / MLSE, `adaptation="ls"`, colored noise, tap quantization, `received_samples`.
- `eye`: oversampled eye traces and helpers. `channel`: `isi_ratio_vs_phase`, `ui_pulse_response(phase=...)`.
- `metrics`: `error_run_lengths`.

**Fixed**
- `ui_pulse_response(normalize=False)` returned amplitudes divided by the oversampling factor.
- `ber_confidence_interval` returned a lower bound above the estimate for very large bit counts (scipy `beta.ppf` problem); now a root finder on `betainc`.
- `symbol_error_probability_from_ber` documentation claimed the independent-error assumption was optimistic; for the simulated receivers it is pessimistic (see notebook 5).

**Removed**
- The untested scikit-rf `load_touchstone_differential_s21` (replaced by `touchstone`).

**Documentation and tooling**
- Seven executable tutorial notebooks, `docs/VALIDATION.md`, `docs/MODEL_AND_LIMITS.md`, overview figure, `scripts/mutation_check.py`.

## 0.0.2 and earlier

See the repository history (refactor skeleton with ten modules, three notebooks, CI).
