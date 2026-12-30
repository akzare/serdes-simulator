# ML Equalizer Research Commands

This document records reproducible commands used to run the ML-assisted
equalization research workflow. Add later phase commands here as the workflow
grows.

## Environment setup

Run all commands from the repository root. Use one Python environment
consistently; Windows Python and WSL Python environments are separate.

In Windows PowerShell, create a virtual environment once, activate it in each
new terminal, and install the project, test, and ML dependencies:

```powershell
python -m venv .venv
# If activation is blocked, allow scripts only for this PowerShell process.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ml]"
```

If using an existing virtual environment, activate its `Scripts\Activate.ps1`
instead of creating `.venv`. After activation, `python` should resolve to that
environment.

In WSL, create and activate a Linux virtual environment instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,ml]"
```

Do not activate a Windows virtual environment from WSL or use `python.exe`
there.

## Checks

Show Phase 3 command options:

```powershell
python -m serdes_sim.ctle_ranker --help
python -m serdes_sim.ctle_test_eval --help
```

Run the focused Phase 2/3 regression tests:

```powershell
python -m pytest tests/test_ctle_ranker.py tests/test_ctle_test_eval.py tests/test_ctle_dataset.py tests/test_ctle_benchmark.py -q
```

Run the full project test suite before opening the PR:

```powershell
python -m pytest -q
```

This is what the GitHub Actions workflow (`.github/workflows/tests.yml`) runs
for every pull request that changes `src/`, `tests/`, `docs/` or the project
files: it installs `".[dev,notebooks,ml]"` and runs `python -m pytest -q` on
Ubuntu with Python 3.10 and 3.12. To match it locally, install the same
extras first:

```powershell
python -m pip install -e ".[dev,notebooks,ml]"
python -m pytest -q
```

If a Python 3.10 interpreter is installed (`py -0` lists them), check that
version too, in an environment outside the repository:

```powershell
py -3.10 -m venv $env:USERPROFILE\.venvs\serdes-py310
& $env:USERPROFILE\.venvs\serdes-py310\Scripts\python.exe -m pip install -e ".[dev,notebooks,ml]"
& $env:USERPROFILE\.venvs\serdes-py310\Scripts\python.exe -m pytest -q
```

After pushing, the result is on the pull request's **Checks** tab. The PR is
ready to merge when both `test (3.10)` and `test (3.12)` pass.

Check staged changes before committing:

```powershell
git diff --cached --check
git diff --cached --stat
git status
```

## Phase 2: Generate CTLE candidate labels

Run after activating the project environment and installing dependencies.
Before starting, confirm the output directory does not already exist:

```powershell
Test-Path .\data\ml_equalizer\phase2-v1
```

If it returns `False`, generate labels with:

```powershell
python -m serdes_sim.ctle_dataset --output data\ml_equalizer\phase2-v1
```

In WSL, check the path and run the generator with the WSL environment:

```bash
if [ -e data/ml_equalizer/phase2-v1 ]; then
  echo "Output already exists; select a new output path."
else
  python3 -m serdes_sim.ctle_dataset --output data/ml_equalizer/phase2-v1
fi
```

The output path must be absent; the generator refuses to overwrite it.

The generator evaluates the frozen 45 training and 18 validation scenarios
against the 125-candidate CTLE catalog. It runs the conventional coarse-to-fine
search first, reuses those measurements, then evaluates the remaining
candidates. It writes:

- `candidate_labels.csv`: candidate-conditioned CTLE features, minimum-eye
  SNR targets, and diagnostic outcomes.
- `scenario_baselines.csv`: exhaustive catalog optima, coarse-to-fine results,
  optimality gaps, and modeled evaluation budgets.
- `manifest.json`: split policy, feature/target schema, evaluator settings,
  software versions, scenario details, and reproducibility metadata.

Only the train and validation scenarios are labeled; the held-out test families
are recorded in the manifest but no test rows are generated. The output
directory must not already exist. The generator writes the output files after
processing all scenarios, so an interruption before completion may require
rerunning the command. See
[`ML_EQUALIZER_BENCHMARK_3STAGE_V1.md`](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md)
for the dataset schema and benchmark details.

## Phase 3: Train and compare candidate rankers

Run after Phase 2 data generation. If the active environment was installed
without the optional ML extra, add it:

```powershell
python -m pip install -e ".[ml]"
python -m serdes_sim.ctle_ranker `
  --dataset data\ml_equalizer\phase2-v1 `
  --output data\ml_equalizer\phase3-v1
```

In WSL, use the WSL Python and path syntax:

```bash
python3 -m pip install -e ".[ml]"
python3 -m serdes_sim.ctle_ranker \
  --dataset data/ml_equalizer/phase2-v1 \
  --output data/ml_equalizer/phase3-v1
```

The command trains Ridge linear, Extra Trees, and a `(16, 16)` MLP scorer on
training scenarios, compares validation prediction error and top-1/top-5
ranking regret, and selects a model by validation top-5 policy regret with
deterministic tie-breaks. Its frozen policy evaluates the predicted top five
and uses coarse-to-fine when any input is outside the training feature min/max
envelope or all measured shortlist candidates are invalid. No held-out test
labels or outcomes are loaded or generated.

The output directory must not already exist. Check it before running:

```powershell
Test-Path .\data\ml_equalizer\phase3-v1
```

If it returns `False`, run the training command above. It writes a selected
model refit on train plus validation, validation predictions,
model-comparison metrics, and the frozen selection policy. The three
train-only comparison models are not persisted. It does not define an SNR
acceptance threshold or LTP guardrail; neither is specified in the benchmark
yet. Preserve the report and policy before any separate held-out test
evaluation.

## Phase 3: Final held-out evaluation

Only after reviewing and freezing `model_selection.json`, evaluate the frozen
model on the held-out scenarios. This command reads the Phase 2 manifest for
the evaluator configuration, verifies the selected model hash, and generates
test outcomes separately; it does not change the model or selection policy.

In Windows PowerShell:

```powershell
Test-Path .\data\ml_equalizer\phase3-test-v1
python -m serdes_sim.ctle_test_eval `
  --phase2 data\ml_equalizer\phase2-v1 `
  --phase3 data\ml_equalizer\phase3-v1 `
  --output data\ml_equalizer\phase3-test-v1
```

In WSL:

```bash
if [ -e data/ml_equalizer/phase3-test-v1 ]; then
  echo "Output already exists; select a new output path."
else
  python3 -m serdes_sim.ctle_test_eval \
    --phase2 data/ml_equalizer/phase2-v1 \
    --phase3 data/ml_equalizer/phase3-v1 \
    --output data/ml_equalizer/phase3-test-v1
fi
```

This performs exhaustive catalog measurements on the 18 frozen test
scenarios after policy selection, then reports ranking regret, prediction
error, LTP diagnostics, fallback behavior, and modeled candidate-evaluation
budgets. This requires up to 2,250 full candidate evaluations and prints
per-scenario progress. It writes held-out outcomes to a separate directory;
never merge these rows into Phase 2 training data. There is no fixed SNR
acceptance or LTP guardrail threshold, so threshold-dependent Top-K
success/recall is not reported.

To also run the selected-policy and coarse-to-fine candidates through the
independent PRBS31 BERT-style check, add `--verify-ber`:

```powershell
python -m serdes_sim.ctle_test_eval `
  --phase2 data\ml_equalizer\phase2-v1 `
  --phase3 data\ml_equalizer\phase3-v1 `
  --output data\ml_equalizer\phase3-test-v1 `
  --verify-ber
```

This adds selected-candidate verification runtime and is reported separately
from acquisition cost. The output directory must not already exist.

## Phase 4: Generalization evaluation

Phase 4 evaluates the unchanged, frozen Phase 3 model and policy on a new
versioned scenario set. The Phase 4 families use loss levels of 10, 14, 18,
and 22 dB with skin fractions 0.35 and 0.65. The 14 and 18 dB levels
interpolate within the Phase 2 train/validation loss range; 10 and 22 dB are
outside that range. These loss/skin pairs do not occur in the Phase 2
train/validation families. Each family is evaluated at three noise levels and
three seeds, for 72 scenarios and up to 9,000 exhaustive candidate outcomes.

The Phase 4 set is frozen in code and has its own `phase4-v1` identifier.
It does not change the Phase 3 test set or the existing
`phase3-test-v1` outputs. It is an offline evaluation only: do not use these
results to select or tune the Phase 3 model or policy. The report records the
test-set version, families, recommendation diversity, regrets, fallback
rate, candidate evaluation cost, and optional BER results.

Run this only after confirming the Phase 3 model and policy are frozen. The
output directory must not already exist:

```powershell
Test-Path .\data\ml_equalizer\phase4-test-v1
python -m serdes_sim.ctle_test_eval `
  --phase2 data\ml_equalizer\phase2-v1 `
  --phase3 data\ml_equalizer\phase3-v1 `
  --test-set phase4-v1 `
  --output data\ml_equalizer\phase4-test-v1 `
  --verify-ber
```

The optional BER checks are included here so the Phase 4 report compares the
selected ML-policy and coarse-to-fine candidates. The report distinguishes BER
verification work from acquisition candidate-evaluation cost. Outputs are
written separately from Phase 3:

- `test_report.json`: test-set fingerprint/description, recommendation
  diversity, regret, fallback and evaluation-cost aggregates, and BER summary.
- `test_scenario_metrics.csv`: per-scenario recommendations and metrics.
- `test_candidate_outcomes.csv`: exhaustive candidate scores and targets.
- `test_prbs_ber.csv`: per-policy PRBS31 checks (when `--verify-ber` is used).

## Phase 5: Expanded training and fresh holdout

Phase 5 creates a new `phase5-v1` training dataset and model without using
Phase 4 test outcomes. The dataset regenerates the existing Phase 2
train/validation scenarios, adds training families at 10, 14, 18, and 22 dB
with skin fraction 0.50, and adds validation families at 11, 15, 19, and 21
dB with skin fraction 0.50. This produces 81 training scenarios, 54
validation scenarios, and 16,875 labeled candidate rows. Phase 4 test
families are excluded from Phase 5 development.

The new frozen `phase5-v1` holdout has 72 scenarios at 8, 11, 21, and 24 dB,
with skin fractions 0.35 and 0.65. The 11 and 21 dB families interpolate
within the Phase 5 training loss range; 8 and 24 dB are out of range. These
families are distinct from Phase 2 development, Phase 4 holdout, and Phase 5
development. No Phase 5 test labels are generated during training.

Generate a fresh Phase 5 dataset. The output path must not already exist:

```powershell
Test-Path .\data\ml_equalizer\phase5-data-v1
python -m serdes_sim.ctle_dataset `
  --dataset-version phase5-v1 `
  --output data\ml_equalizer\phase5-data-v1
```

Train and freeze the Phase 5 model using its training and validation split.
This does not read Phase 4 results:

```powershell
Test-Path .\data\ml_equalizer\phase5-v1
python -m serdes_sim.ctle_ranker `
  --model-version phase5-v1 `
  --dataset data\ml_equalizer\phase5-data-v1 `
  --output data\ml_equalizer\phase5-v1
```

Only after reviewing and freezing `model_selection.json`, evaluate the Phase
5 model on its fresh holdout. This performs exhaustive candidate measurement
and, with `--verify-ber`, PRBS31 checks. The new output path must not already
exist:

```powershell
Test-Path .\data\ml_equalizer\phase5-test-v1
python -m serdes_sim.ctle_test_eval `
  --phase2 data\ml_equalizer\phase5-data-v1 `
  --phase3 data\ml_equalizer\phase5-v1 `
  --test-set phase5-v1 `
  --output data\ml_equalizer\phase5-test-v1 `
  --verify-ber
```

Keep the Phase 4 and Phase 5 holdouts separate from training. The evaluator
checks the model, dataset, and holdout versions match, and refuses to run the
Phase 5 holdout with a Phase 3 model.

## V2 Stage 1a: does the CTLE choice matter?

This stage uses the new benchmark profile `ml-equalizer-3stage-sim-v2`
([definition](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md)). It trains no ML model
and reads no Phase 2–5 output. For every receiver profile (P1–P4) and each of
24 declared scenarios, it measures all 625 CTLE candidates. The 125 shelf-off
candidates are the V1 catalog, so V1 and V2 catalogs are compared on the same
measurements. Every output directory below must not exist yet; the command
refuses to overwrite one.

### Step 1: check the code

```powershell
python -m pytest tests/test_ctle_cascade_v2.py tests/test_ctle_benchmark_v2.py tests/test_ctle_v2_diagnostic.py tests/test_ctle_v2_analysis.py tests/test_eye.py -q
python -m serdes_sim.ctle_v2_diagnostic --help
python -m serdes_sim.ctle_v2_analysis --help
```

### Step 2: quick run (about 1 minute)

Two scenarios and 4,000-symbol streams. It only checks that the command runs
end to end; do not analyze its numbers.

```powershell
Test-Path .\data\ml_equalizer\v2-stage1a-diagnostic-quick
python -m serdes_sim.ctle_v2_diagnostic --quick
```

### Step 3: main run (about 10–15 minutes on 8 cores)

All four profiles, 24 scenarios and 625 candidates: 60,000 candidate
evaluations with 50,000 training and 50,000 measurement symbols each, using
the converged least-squares equalizer. That is about 50 CPU-minutes; the
command uses all CPU cores but one by default (`--workers` changes this).

```powershell
Test-Path .\data\ml_equalizer\v2-stage1a-diagnostic
python -m serdes_sim.ctle_v2_diagnostic --output data\ml_equalizer\v2-stage1a-diagnostic
```

It prints one line per profile and scenario, then the gate result per
profile. Results are written only at the end, so an interrupted run must be
started again (into a new or deleted output directory).

### Step 4 (optional): NLMS check for P1 and P3 (about 40 minutes on 8 cores)

The same grid with the adaptive NLMS trainer (the V1 label definition), for
the two profiles where NLMS converges. Run it after Step 3.

```powershell
Test-Path .\data\ml_equalizer\v2-stage1a-diagnostic-nlms
python -m serdes_sim.ctle_v2_diagnostic --trainer nlms --profiles P1,P3 --output data\ml_equalizer\v2-stage1a-diagnostic-nlms
```

### Step 5: analyze the runs (a few seconds)

`ctle_v2_analysis` reads a finished run (`candidate_scores.csv` and
`manifest.json`) and measures nothing again. It adds the checks that
`report.md` does not have: eye SNR levels, the gate without links that fail
with any CTLE, the factors that drive headroom and shelf benefit, lookup
policies with leave-one-out regret, the shelf fixed at one code, catalog-edge
effects, the score landscape and measurement health. With `--compare` it also
compares a second run of the same grid candidate by candidate (here NLMS
against LS).

```powershell
python -m serdes_sim.ctle_v2_analysis data\ml_equalizer\v2-stage1a-diagnostic --compare data\ml_equalizer\v2-stage1a-diagnostic-nlms
```

Without the NLMS run, leave out `--compare` and its path. The command writes
`analysis.md` (tables) and `analysis.json` (every number, plus one record per
profile and scenario) into the run directory; `--output DIR` writes them
elsewhere. Running it again replaces only these two files.
`--operational-floor-db` (default 11) sets the eye SNR below which a scenario
counts as a link that fails with any CTLE.

### In WSL

```bash
python3 -m pytest tests/test_ctle_cascade_v2.py tests/test_ctle_benchmark_v2.py tests/test_ctle_v2_diagnostic.py tests/test_ctle_v2_analysis.py tests/test_eye.py -q
python3 -m serdes_sim.ctle_v2_diagnostic --quick
if [ -e data/ml_equalizer/v2-stage1a-diagnostic ]; then
  echo "Output already exists; select a new output path."
else
  python3 -m serdes_sim.ctle_v2_diagnostic --output data/ml_equalizer/v2-stage1a-diagnostic
fi
python3 -m serdes_sim.ctle_v2_diagnostic --trainer nlms --profiles P1,P3 \
  --output data/ml_equalizer/v2-stage1a-diagnostic-nlms
python3 -m serdes_sim.ctle_v2_analysis data/ml_equalizer/v2-stage1a-diagnostic \
  --compare data/ml_equalizer/v2-stage1a-diagnostic-nlms
```

### Outputs

Each run writes five files:

- `report.md`: the Stage 1 gate and the main tables. Read this first.
- `summary.json`: statistics per profile and catalog, means per loss level,
  shelf statistics and the gate.
- `scenario_summary.csv`: one row per profile, scenario and catalog: oracle,
  reference and center scores, headroom, best-constant regret, near ties,
  coarse-to-fine regret and evaluation count, shelf benefit, failures.
- `candidate_scores.csv`: one row per profile, scenario and candidate (60,000
  rows in the main run).
- `manifest.json`: versions, evaluator settings, profiles and every
  scenario's declared and derived values.

The gate passes if at least one profile has a mean oracle headroom over
`ctle-S0-L2-M2-H2` of at least 0.5 dB with the 625-candidate catalog. When
Steps 3 and 4 are done, keep the output directories unchanged; they are the
input for the Stage 1a analysis. Step 5 adds `analysis.md` and
`analysis.json` next to these files and changes nothing else.

## V2 Stage 1a follow-up: catalog-range probe

In the Stage 1a run the best candidate mostly sits at the strong-peaking edge
of the low stage (code 0, the lowest zero), and for P1 and P4 the score drops
by 0.2–0.33 dB one code inward from that edge. This probe asks whether more
peaking than the catalog offers would help. Every stage (low, mid, high) gets
two stronger codes, −1 and −2, below code 0: the stage's zero ladder continues
downward with its average step, with the same poles. Codes 0–4 stay the v1
settings and the shelf keeps its five codes. That gives 5 × 7 × 7 × 7 = 1,715
candidates, measured for P1 and P4 on the 24 Stage 1a scenarios with the
Stage 1a settings (least squares, 50,000 training and 50,000 measurement
symbols).

The range gain of a scenario is the best of the 1,715 candidates minus the
best of the 625. The decision rule is fixed before the run: if the mean range
gain with both extra codes is at least 0.2 dB for P1 or P4, Stage 1b widens
the stages and keeps codes 0–4 identical to v1; otherwise the catalog stays
and the limit is recorded. Run it after the Stage 1a main run (Step 3 above).

### Step 1: check the code

```powershell
python -m pytest tests/test_ctle_v2_range_probe.py tests/test_ctle_v2_analysis.py -q
python -m serdes_sim.ctle_v2_range_probe --help
```

### Step 2: quick run (about 1 minute)

Two scenarios and 4,000-symbol streams. It only checks that the command runs
end to end; do not use its numbers.

```powershell
Test-Path .\data\ml_equalizer\v2-catalog-range-probe-quick
python -m serdes_sim.ctle_v2_range_probe --quick
```

### Step 3: main run (about 15–20 minutes on 8 cores)

2 profiles × 24 scenarios × 1,715 candidates: 82,320 candidate evaluations,
about 70 CPU-minutes. `--check-against` compares the 625 candidates the probe
shares with the Stage 1a run. Their scores must be equal, which shows that
the probe measured exactly what Stage 1a measured.

```powershell
Test-Path .\data\ml_equalizer\v2-catalog-range-probe
python -m serdes_sim.ctle_v2_range_probe `
  --output data\ml_equalizer\v2-catalog-range-probe `
  --check-against data\ml_equalizer\v2-stage1a-diagnostic
```

It prints one line per profile and scenario (the best candidate and its gain
over the 625 catalog), then the mean range gain per profile, the decision and
the result of the consistency check. Results are written only at the end, so
an interrupted run must be started again (into a new or deleted output
directory).

### Step 4 (optional): full analysis of the probe run (a few seconds)

`ctle_v2_analysis` reads a probe run like a Stage 1a run. Its section 6 then
shows the codes of the best candidates over −2..4 and the new catalog edges.

```powershell
python -m serdes_sim.ctle_v2_analysis data\ml_equalizer\v2-catalog-range-probe
```

Do not add `--compare` with the Stage 1a run: it needs the same catalog in
both runs. The probe's `--check-against` does that comparison instead.

### In WSL

```bash
python3 -m pytest tests/test_ctle_v2_range_probe.py tests/test_ctle_v2_analysis.py -q
python3 -m serdes_sim.ctle_v2_range_probe --quick
if [ -e data/ml_equalizer/v2-catalog-range-probe ]; then
  echo "Output already exists; select a new output path."
else
  python3 -m serdes_sim.ctle_v2_range_probe --output data/ml_equalizer/v2-catalog-range-probe \
    --check-against data/ml_equalizer/v2-stage1a-diagnostic
fi
python3 -m serdes_sim.ctle_v2_analysis data/ml_equalizer/v2-catalog-range-probe
```

### Outputs

The probe writes four files:

- `report.md`: the decision, the range gain per profile with one and two
  extra codes, the gain when only one stage is extended, the gain per loss
  level, the codes of the best candidates and the new edges, links near the
  11 dB floor, and the consistency check. Read this first.
- `probe_summary.json`: every number in the report, plus one record per
  profile and scenario.
- `candidate_scores.csv`: one row per profile, scenario and candidate (82,320
  rows), with the Stage 1a columns.
- `manifest.json`: the Stage 1a manifest fields plus a `probe` section with
  the zeros and poles of every code, the threshold and the decision rule.

Keep the output directory unchanged after the run; it is the input for the
analysis. Step 4 adds `analysis.md` and `analysis.json` next to these files
and changes nothing else.

## V2 Stage 1b: does the CTLE choice still matter on the extended profile?

This stage uses benchmark profile `ml-equalizer-3stage-sim-v2b`
([definition](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md#stage-1b-profile-ml-equalizer-3stage-sim-v2b)):
the Stage 1a model plus reflections at fractional delays, TX FFE, RLM and TX
noise, σ_HF, a drifting aggressor clock, random jitter and PVT corners, and
the 1,715-candidate catalog (every stage at codes −2..4). It trains no ML
model. For every receiver profile (P1–P4) it measures all 1,715 candidates in
72 scenarios, in three families:

| Family | Scenarios | Content |
|---|---|---|
| `base` | 24 | The Stage 1a scenarios, every new term off |
| `extended` | 24 | The same scenarios with TX noise, RLM, σ_HF, jitter and (with crosstalk) clock drift at planning values; the gate uses this family |
| `stress` | 24 | One new term at a time, at a stronger value, on two base scenarios |

The gate (fixed before the run): Stage 1b passes if at least one profile has
a mean oracle headroom over `ctle-S0-L2-M2-H2` of at least 0.5 dB with the
1,715-candidate catalog in the `extended` family. Run it after the Stage 1a
main run, whose output it uses for a consistency check. Every output
directory below must not exist yet; the command refuses to overwrite one.

### Step 1: check the code

```powershell
python -m pytest tests/test_ctle_cascade_v2.py tests/test_ctle_benchmark_v2.py tests/test_ctle_stage1b_model.py tests/test_ctle_v2b_diagnostic.py tests/test_ctle_v2_diagnostic.py tests/test_ctle_v2_range_probe.py -q
python -m serdes_sim.ctle_v2b_diagnostic --help
```

### Step 2: quick run (about 3–5 minutes)

Three scenarios (a base scenario, its extended version and one stress
variant) and 4,000-symbol streams, all four profiles. It only checks that the
command runs end to end; do not analyze its numbers.

```powershell
Test-Path .\data\ml_equalizer\v2-stage1b-diagnostic-quick
python -m serdes_sim.ctle_v2b_diagnostic --quick
```

### Step 3: main run (about 2–3 hours on 8 cores)

4 profiles × 72 scenarios × 1,715 candidates: 493,920 candidate evaluations
with 50,000 training and 50,000 measurement symbols each, using the converged
least-squares equalizer. That is about 7 CPU-hours; the command uses all CPU
cores but one by default (`--workers` changes this). `--check-against`
compares the base family's 625 Stage 1a candidates with the Stage 1a run:
their scores must be equal, which shows that the new terms are really off in
the base family.

```powershell
Test-Path .\data\ml_equalizer\v2-stage1b-diagnostic
python -m serdes_sim.ctle_v2b_diagnostic `
  --output data\ml_equalizer\v2-stage1b-diagnostic `
  --check-against data\ml_equalizer\v2-stage1a-diagnostic
```

It prints one line per profile and scenario (the best candidate and the
elapsed time), then the gate result per profile and the result of the
consistency check. Results are written only at the end, so an interrupted run
must be started again (into a new or deleted output directory).

To split the work into two shorter runs (about 1–1.5 hours each), run two
profiles at a time into two directories. Each run has its own gate result per
profile; Stage 1b passes if any profile passes.

```powershell
python -m serdes_sim.ctle_v2b_diagnostic --profiles P1,P2 `
  --output data\ml_equalizer\v2-stage1b-diagnostic-p1p2 `
  --check-against data\ml_equalizer\v2-stage1a-diagnostic
python -m serdes_sim.ctle_v2b_diagnostic --profiles P3,P4 `
  --output data\ml_equalizer\v2-stage1b-diagnostic-p3p4 `
  --check-against data\ml_equalizer\v2-stage1a-diagnostic
```

### Step 4: analysis

`report.md` holds the gate and the main tables. The Stage 1a analysis tool
(`ctle_v2_analysis`) expects one scenario grid, so do not run it on this
output; a deeper analysis of the run is done on request.

### In WSL

```bash
python3 -m pytest tests/test_ctle_cascade_v2.py tests/test_ctle_benchmark_v2.py tests/test_ctle_stage1b_model.py \
  tests/test_ctle_v2b_diagnostic.py tests/test_ctle_v2_diagnostic.py tests/test_ctle_v2_range_probe.py -q
python3 -m serdes_sim.ctle_v2b_diagnostic --quick
if [ -e data/ml_equalizer/v2-stage1b-diagnostic ]; then
  echo "Output already exists; select a new output path."
else
  python3 -m serdes_sim.ctle_v2b_diagnostic --output data/ml_equalizer/v2-stage1b-diagnostic \
    --check-against data/ml_equalizer/v2-stage1a-diagnostic
fi
```

The split alternative in WSL:

```bash
python3 -m serdes_sim.ctle_v2b_diagnostic --profiles P1,P2 \
  --output data/ml_equalizer/v2-stage1b-diagnostic-p1p2 \
  --check-against data/ml_equalizer/v2-stage1a-diagnostic
python3 -m serdes_sim.ctle_v2b_diagnostic --profiles P3,P4 \
  --output data/ml_equalizer/v2-stage1b-diagnostic-p3p4 \
  --check-against data/ml_equalizer/v2-stage1a-diagnostic
```

### Outputs

Each run writes five files:

- `report.md`: the gate, the consistency check with Stage 1a, problem
  relevance per family and catalog, range and shelf benefit, the extended
  family against its base scenarios, the effect of every stress variant, and
  means per loss level. Read this first.
- `summary.json`: every number in the report.
- `scenario_summary.csv`: one row per profile, scenario and catalog (125, 625
  and 1,715 candidates): oracle, reference and center scores, headroom,
  best-constant regret, near ties, coarse-to-fine regret and evaluations,
  shelf and range benefit, failures.
- `candidate_scores.csv`: one row per profile, scenario and candidate (493,920
  rows in the main run, about 110 MB), with the Stage 1a columns plus
  `family` and `in_625_catalog`.
- `manifest.json`: versions, evaluator settings, profiles, every scenario's
  definition (family, base scenario and Stage 1b terms) and the zeros and
  poles of every stage code.

Keep the output directory unchanged after the run; it is the input for the
analysis.
