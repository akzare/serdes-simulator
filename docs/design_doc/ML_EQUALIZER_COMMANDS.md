# ML equalizer: run commands

Every command that collects or analyzes ML-equalizer data, one section per
stage. Run them from the repository root.

## Before you start

| Shell | Python | Paths | Continue a long command on the next line |
|---|---|---|---|
| Windows PowerShell | `python` | `data\ml_equalizer\...` | end the line with `` ` `` |
| WSL (Linux) | `python3` | `data/ml_equalizer/...` | end the line with `\` |

Rules for every data command:

- **New output folder.** A command stops at once if its output folder already
  exists. Choose a new name, or delete the old folder first.
- **Results come at the end.** Files are written when the run finishes. An
  interrupted run must be started again, except the Stage 2 tools, which can
  resume (`--resume`, see [Long runs](#long-runs)).
- **Runs of an hour or more:** read [Long runs](#long-runs) first.
- **Quick runs** (`--quick`) only show that a command works. Do not analyze
  their numbers.
- **Analysis tools** (`ctle_v2_analysis`, `ctle_v2b_analysis`) measure
  nothing. They add `analysis.md` and `analysis.json` to the run folder (or to
  `--output`) and change nothing else.
- **The README figure** (`examples/ml_results_figure.py`) measures nothing
  either. It writes one PNG to `docs/figures/` (or to `--output`) and replaces
  the old one.

## Stage map

V1 is finished and frozen. V2 follows the
[V2 plan](ML_EQUALIZER_V2_PLAN.md): physics first, ML only if a gate passes.

```mermaid
flowchart LR
    subgraph V1["V1: finished and frozen"]
        D2["Phase 2: labels<br/>phase2-v1"] --> R3["Phase 3: rankers<br/>phase3-v1"]
        R3 --> T3["Phase 3: test<br/>phase3-test-v1"]
        R3 --> T4["Phase 4: test<br/>phase4-test-v1"]
        D5["Phase 5: labels<br/>phase5-data-v1"] --> R5["Phase 5: model<br/>phase5-v1"] --> T5["Phase 5: test<br/>phase5-test-v1"]
    end
```

```mermaid
flowchart LR
    S1A["Stage 1a diagnostic<br/>v2-stage1a-diagnostic"] --> A1["Stage 1a analysis<br/>analysis.md"]
    NL["Stage 1a, NLMS<br/>v2-stage1a-diagnostic-nlms"] -->|compare| A1
    S1A -->|check against| RP["Range probe<br/>v2-catalog-range-probe"]
    RP -->|chose the catalog| S1B["Stage 1b diagnostic<br/>v2-stage1b-diagnostic"]
    S1A -->|check against| S1B
    S1B --> A2["Stage 1b analysis<br/>analysis.md"]
    S1B --> F2["README figure<br/>docs/figures"]
    S1B -->|labels| SEL["Stage 2 selector<br/>v2-stage2-selector"]
    L2["Stage 2 labels<br/>v2-stage2-labels"] -->|labels| SEL
```

All folders are under `data/ml_equalizer/`.

| Stage | Command | Question | Time | Result |
|---|---|---|---|---|
| 1a | `ctle_v2_diagnostic` | Does the CTLE choice matter? | 10–15 min | Gate passed, all profiles (2026-12-29) |
| Probe | `ctle_v2_range_probe` | Do the stages need more peaking? | 15–20 min | Widen to codes −2..4 (2026-12-29) |
| 1b | `ctle_v2b_diagnostic` | Does it still matter with the new impairments? | 2–3 h | Gate passed, all profiles (2026-12-30) |
| 2 | `ctle_v2_validation_labels` | Labels for two more scenario families | about 4 h | Not run yet |
| 2 | `ctle_v2_selector` | Can physics pick the CTLE from a 17,600-symbol acquisition? | About 1 h | Not run yet |

Times are for an 8-core machine.

## 1. Set up the environment

Once per machine:

```powershell
python -m venv .venv
# Only if activation is blocked: allow scripts for this PowerShell window.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ml]"
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,ml]"
```

- Activate the environment in every new terminal (`Activate.ps1` or
  `source .venv/bin/activate`).
- Windows and WSL need separate environments. Never activate a Windows
  environment in WSL. If both use the same folder, give one another name, for
  example `.venv-wsl`.
- The install is editable (`-e`), so code changes need no reinstall.

### Long runs

Runs of an hour or more (Stage 1b, the Stage 2 labels and selector) lost a
night's work on 2026-12-30 and 2026-12-31. Follow these rules:

| Rule | Why |
|---|---|
| Run long jobs in **WSL** with `nohup` | On Windows, the run stalled twice: once after the PC woke from sleep (all workers busy, no task finished for hours) and once near the end (idle workers while tasks were left). WSL process pools are more robust, and `nohup` ignores a Ctrl+C in the terminal |
| **Keep the PC awake** (plugged in, lid open, the script below running) | Sleep and standby freeze the run; WSL sleeps with Windows too |
| Use `python3 -u` | Writes every progress line to the log at once, so a stall is easy to see |
| Do not start it with PowerShell `Start-Process -NoNewWindow` | It shares the console: a Ctrl+C there (for example, to stop `Get-Content -Wait`) also stops the run |
| Use `--resume` after a stop (Stage 2 tools) | Each finished task is kept in `<output>.checkpoint/`; the same command with `--resume` measures only the missing tasks. Use the same command and environment: other settings or versions are refused |

Keep Windows awake while the run lasts. Run this in its own PowerShell
window and leave the window open; closing it ends the request. It changes no
settings.

```powershell
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$k = Add-Type -MemberDefinition $sig -Name Awake -Namespace Win -PassThru
# 0x80000003 = keep the system and the display awake until this window closes
$k::SetThreadExecutionState([uint32]"0x80000003") | Out-Null
while ($true) { Start-Sleep 60; $k::SetThreadExecutionState([uint32]"0x80000003") | Out-Null }
```

**Is it still progressing?** One task of the Stage 2 labels takes about
7 minutes per worker on a 4-core laptop, so a new log line should appear
about every minute with 6–7 workers. If none appears for 20 minutes, check the
workers:

```bash
top -u "$USER"            # WSL: are the python3 workers using CPU?
tail -n 3 ~/stage2-labels.log
```

If the workers are idle or no line comes, stop the run (`kill <PID of the
main python3 process>`, or Ctrl+C in a foreground run) and repeat the same
command with `--resume`.

## 2. Tests

The full suite takes about 7 minutes:

```powershell
python -m pytest -q
```

GitHub runs the same suite for every pull request
(`.github/workflows/tests.yml`), on Python 3.10 and 3.12, with the extras
`dev,notebooks,ml`. A PR is ready when `test (3.10)` and `test (3.12)` pass.
To match it locally:

```powershell
python -m pip install -e ".[dev,notebooks,ml]"
python -m pytest -q
```

To check Python 3.10 on Windows (`py -0` lists the installed versions):

```powershell
py -3.10 -m venv $env:USERPROFILE\.venvs\serdes-py310
& $env:USERPROFILE\.venvs\serdes-py310\Scripts\python.exe -m pip install -e ".[dev,notebooks,ml]"
& $env:USERPROFILE\.venvs\serdes-py310\Scripts\python.exe -m pytest -q
```

Before a commit:

```powershell
git diff --cached --check
git diff --cached --stat
git status
```

Each stage below starts with its own short test command.

## 3. V1 phases (finished)

V1 data and models are frozen. Run these only to reproduce them. The V1
benchmark is defined in
[`ML_EQUALIZER_BENCHMARK_3STAGE_V1.md`](ML_EQUALIZER_BENCHMARK_3STAGE_V1.md).

Focused tests:

```powershell
python -m pytest tests/test_ctle_ranker.py tests/test_ctle_test_eval.py tests/test_ctle_dataset.py tests/test_ctle_benchmark.py -q
```

### Phase 2: label the candidates

Measures all 125 CTLE candidates in 45 training and 18 validation scenarios
(coarse-to-fine first, then the rest). No test rows are made.

```powershell
python -m serdes_sim.ctle_dataset --output data\ml_equalizer\phase2-v1
```

```bash
python3 -m serdes_sim.ctle_dataset --output data/ml_equalizer/phase2-v1
```

Writes `candidate_labels.csv` (features and SNR targets),
`scenario_baselines.csv` (oracle and coarse-to-fine per scenario) and
`manifest.json`.

### Phase 3: train and choose a ranker

Trains Ridge, Extra Trees and a (16, 16) MLP, and keeps the one with the
lowest validation top-5 regret. The frozen policy measures the predicted top
5. It falls back to coarse-to-fine when an input is outside the training range
or every shortlisted candidate is invalid.

```powershell
python -m serdes_sim.ctle_ranker `
  --dataset data\ml_equalizer\phase2-v1 `
  --output data\ml_equalizer\phase3-v1
```

```bash
python3 -m serdes_sim.ctle_ranker \
  --dataset data/ml_equalizer/phase2-v1 \
  --output data/ml_equalizer/phase3-v1
```

Writes the chosen model (refit on training plus validation), validation
predictions, model comparison metrics and `model_selection.json` (the frozen
policy).

### Phase 3: held-out test

Run only after `model_selection.json` is reviewed and frozen. It measures all
candidates in the 18 test scenarios (up to 2,250 evaluations). Never merge its
rows into training data.

```powershell
python -m serdes_sim.ctle_test_eval `
  --phase2 data\ml_equalizer\phase2-v1 `
  --phase3 data\ml_equalizer\phase3-v1 `
  --output data\ml_equalizer\phase3-test-v1
```

```bash
python3 -m serdes_sim.ctle_test_eval \
  --phase2 data/ml_equalizer/phase2-v1 \
  --phase3 data/ml_equalizer/phase3-v1 \
  --output data/ml_equalizer/phase3-test-v1
```

Add `--verify-ber` to also check the chosen candidates with a PRBS31 BER run.
That time is reported apart from the acquisition cost.

### Phase 4: generalization test

The frozen Phase 3 model on 72 new scenarios: loss 10, 14, 18 and 22 dB × skin
share 0.35 and 0.65 × 3 noise levels × 3 seeds. The 14 and 18 dB losses lie
inside the training range; 10 and 22 dB lie outside it. Evaluation only:
never tune on it.

```powershell
python -m serdes_sim.ctle_test_eval `
  --phase2 data\ml_equalizer\phase2-v1 `
  --phase3 data\ml_equalizer\phase3-v1 `
  --test-set phase4-v1 `
  --output data\ml_equalizer\phase4-test-v1 `
  --verify-ber
```

```bash
python3 -m serdes_sim.ctle_test_eval \
  --phase2 data/ml_equalizer/phase2-v1 \
  --phase3 data/ml_equalizer/phase3-v1 \
  --test-set phase4-v1 \
  --output data/ml_equalizer/phase4-test-v1 \
  --verify-ber
```

| File | Content |
|---|---|
| `test_report.json` | Test-set description, recommendation diversity, regret, fallback, evaluation cost, BER summary |
| `test_scenario_metrics.csv` | Recommendation and metrics per scenario |
| `test_candidate_outcomes.csv` | Every candidate's score per scenario |
| `test_prbs_ber.csv` | PRBS31 checks per policy (with `--verify-ber`) |

### Phase 5: more training data and a fresh holdout

| Set | Scenarios |
|---|---|
| Training | The Phase 2 training scenarios plus 10, 14, 18 and 22 dB at skin share 0.50: 81 scenarios |
| Validation | Phase 2 validation plus 11, 15, 19 and 21 dB at skin share 0.50: 54 scenarios (16,875 labeled rows in all) |
| Holdout | 8, 11, 21 and 24 dB at skin share 0.35 and 0.65: 72 scenarios, kept apart from all earlier sets |

Three commands: labels, model, then the holdout (only after the model is frozen):

```powershell
python -m serdes_sim.ctle_dataset --dataset-version phase5-v1 --output data\ml_equalizer\phase5-data-v1
python -m serdes_sim.ctle_ranker --model-version phase5-v1 `
  --dataset data\ml_equalizer\phase5-data-v1 --output data\ml_equalizer\phase5-v1
python -m serdes_sim.ctle_test_eval `
  --phase2 data\ml_equalizer\phase5-data-v1 `
  --phase3 data\ml_equalizer\phase5-v1 `
  --test-set phase5-v1 `
  --output data\ml_equalizer\phase5-test-v1 `
  --verify-ber
```

```bash
python3 -m serdes_sim.ctle_dataset --dataset-version phase5-v1 --output data/ml_equalizer/phase5-data-v1
python3 -m serdes_sim.ctle_ranker --model-version phase5-v1 \
  --dataset data/ml_equalizer/phase5-data-v1 --output data/ml_equalizer/phase5-v1
python3 -m serdes_sim.ctle_test_eval \
  --phase2 data/ml_equalizer/phase5-data-v1 \
  --phase3 data/ml_equalizer/phase5-v1 \
  --test-set phase5-v1 \
  --output data/ml_equalizer/phase5-test-v1 \
  --verify-ber
```

The test command checks that model, dataset and holdout versions match. It
refuses the Phase 5 holdout with a Phase 3 model.

## 4. V2 Stage 1a: does the CTLE choice matter?

| Item | Value |
|---|---|
| Benchmark | `ml-equalizer-3stage-sim-v2` ([definition](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md)) |
| Measures | Profiles P1–P4 × 24 scenarios × 625 candidates (the 125 with the shelf off are the V1 catalog) |
| Gate | Mean headroom over `ctle-S0-L2-M2-H2` of at least 0.5 dB, 625 candidates, for at least one profile |
| Result (2026-12-29) | Passed for all four profiles: P1 2.98, P2 1.67, P3 1.08, P4 2.41 dB |

**Step 1: check the code.**

```powershell
python -m pytest tests/test_ctle_cascade_v2.py tests/test_ctle_benchmark_v2.py tests/test_ctle_v2_diagnostic.py tests/test_ctle_v2_analysis.py tests/test_eye.py -q
python -m serdes_sim.ctle_v2_diagnostic --help
```

```bash
python3 -m pytest tests/test_ctle_cascade_v2.py tests/test_ctle_benchmark_v2.py tests/test_ctle_v2_diagnostic.py tests/test_ctle_v2_analysis.py tests/test_eye.py -q
python3 -m serdes_sim.ctle_v2_diagnostic --help
```

**Step 2: quick run (about 1 minute).** Two scenarios, 4,000-symbol streams.

```powershell
python -m serdes_sim.ctle_v2_diagnostic --quick
```

```bash
python3 -m serdes_sim.ctle_v2_diagnostic --quick
```

**Step 3: main run (10–15 minutes).** 60,000 candidate evaluations, each with
50,000 training and 50,000 measurement symbols and the least-squares
equalizer. It uses all CPU cores but one (`--workers N` changes that).

```powershell
python -m serdes_sim.ctle_v2_diagnostic --output data\ml_equalizer\v2-stage1a-diagnostic
```

```bash
python3 -m serdes_sim.ctle_v2_diagnostic --output data/ml_equalizer/v2-stage1a-diagnostic
```

**Step 4 (optional): NLMS run for P1 and P3 (about 40 minutes).** The same
grid with the adaptive NLMS trainer, V1's label definition.

```powershell
python -m serdes_sim.ctle_v2_diagnostic --trainer nlms --profiles P1,P3 --output data\ml_equalizer\v2-stage1a-diagnostic-nlms
```

```bash
python3 -m serdes_sim.ctle_v2_diagnostic --trainer nlms --profiles P1,P3 --output data/ml_equalizer/v2-stage1a-diagnostic-nlms
```

**Step 5: analysis (seconds).** Leave out `--compare` and its path if you
skipped Step 4.

```powershell
python -m serdes_sim.ctle_v2_analysis data\ml_equalizer\v2-stage1a-diagnostic --compare data\ml_equalizer\v2-stage1a-diagnostic-nlms
```

```bash
python3 -m serdes_sim.ctle_v2_analysis data/ml_equalizer/v2-stage1a-diagnostic \
  --compare data/ml_equalizer/v2-stage1a-diagnostic-nlms
```

The analysis covers eye SNR levels, the gate without links that fail with any
CTLE, what drives the headroom, lookup tables with leave-one-out regret, the
shelf, catalog edges, the score landscape and measurement health. With
`--compare` it also compares the two runs candidate by candidate.
`--operational-floor-db` (default 11) sets the eye SNR a link needs to pass.

| File | Content |
|---|---|
| `report.md` | The gate and the main tables. Read this first |
| `summary.json` | Statistics per profile and catalog, means per loss, the gate |
| `scenario_summary.csv` | One row per profile, scenario and catalog: oracle, reference, headroom, best constant, near ties, coarse-to-fine, shelf benefit |
| `candidate_scores.csv` | One row per profile, scenario and candidate (60,000 rows) |
| `manifest.json` | Versions, evaluator settings, profiles, every scenario |
| `analysis.md`, `analysis.json` | Added by Step 5 |

## 5. V2 range probe: do the stages need more peaking?

| Item | Value |
|---|---|
| Why | In Stage 1a the best candidate often sat at the strongest-peaking code (0) of a stage |
| Measures | P1 and P4 × the 24 Stage 1a scenarios × 1,715 candidates: every stage gets codes −1 and −2 below code 0 (codes 0–4 unchanged) |
| Rule (fixed before the run) | Widen the stages if the mean gain over the 625 catalog is at least 0.2 dB for P1 or P4 |
| Result (2026-12-29) | Widen: P1 0.35 dB, P4 0.10 dB, mostly at 28 dB loss. Stage 1b uses codes −2..4 |

Run it after the Stage 1a main run.

**Step 1: check the code.**

```powershell
python -m pytest tests/test_ctle_v2_range_probe.py tests/test_ctle_v2_analysis.py -q
python -m serdes_sim.ctle_v2_range_probe --help
```

```bash
python3 -m pytest tests/test_ctle_v2_range_probe.py tests/test_ctle_v2_analysis.py -q
python3 -m serdes_sim.ctle_v2_range_probe --help
```

**Step 2: quick run (about 1 minute).**

```powershell
python -m serdes_sim.ctle_v2_range_probe --quick
```

```bash
python3 -m serdes_sim.ctle_v2_range_probe --quick
```

**Step 3: main run (15–20 minutes).** 82,320 evaluations. `--check-against`
checks that the 625 candidates shared with Stage 1a score exactly as there.

```powershell
python -m serdes_sim.ctle_v2_range_probe `
  --output data\ml_equalizer\v2-catalog-range-probe `
  --check-against data\ml_equalizer\v2-stage1a-diagnostic
```

```bash
python3 -m serdes_sim.ctle_v2_range_probe \
  --output data/ml_equalizer/v2-catalog-range-probe \
  --check-against data/ml_equalizer/v2-stage1a-diagnostic
```

**Step 4 (optional): analysis (seconds).** The Stage 1a analysis reads the
probe like a Stage 1a run. Do not add `--compare`: the catalogs differ.

```powershell
python -m serdes_sim.ctle_v2_analysis data\ml_equalizer\v2-catalog-range-probe
```

```bash
python3 -m serdes_sim.ctle_v2_analysis data/ml_equalizer/v2-catalog-range-probe
```

| File | Content |
|---|---|
| `report.md` | The decision, the gain per profile, per extended stage and per loss, the new edges, the consistency check. Read this first |
| `probe_summary.json` | Every number in the report, plus one record per profile and scenario |
| `candidate_scores.csv` | One row per profile, scenario and candidate (82,320 rows) |
| `manifest.json` | Stage 1a fields plus the zeros and poles of every code and the decision rule |

## 6. V2 Stage 1b: does the choice still matter with the new impairments?

| Item | Value |
|---|---|
| Benchmark | `ml-equalizer-3stage-sim-v2b` ([definition](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md#stage-1b-profile-ml-equalizer-3stage-sim-v2b)) |
| New terms | Fractional reflections, TX FFE, RLM, TX noise, σ_HF, aggressor clock drift, random jitter, PVT corners |
| Measures | P1–P4 × 72 scenarios × 1,715 candidates (every stage at codes −2..4): 493,920 evaluations |
| Gate | Mean headroom over `ctle-S0-L2-M2-H2` of at least 0.5 dB, 1,715 candidates, `extended` family, for at least one profile |
| Result (2026-12-30) | Passed for all four profiles: P1 2.74, P2 1.41, P3 0.94, P4 1.93 dB. The base family reproduced Stage 1a exactly |

The 72 scenarios form three families:

| Family | Scenarios | Content |
|---|---|---|
| `base` | 24 | The Stage 1a scenarios, every new term off |
| `extended` | 24 | The same with TX noise, RLM, σ_HF, jitter and (with crosstalk) clock drift at planning values. The gate uses this family |
| `stress` | 24 | One new term at a time, at a stronger value, on two base scenarios (12 and 28 dB loss) |

Run it after the Stage 1a main run.

**Step 1: check the code.**

```powershell
python -m pytest tests/test_ctle_cascade_v2.py tests/test_ctle_benchmark_v2.py tests/test_ctle_stage1b_model.py tests/test_ctle_v2b_diagnostic.py tests/test_ctle_v2b_analysis.py tests/test_ml_results_figure.py tests/test_ctle_v2_diagnostic.py tests/test_ctle_v2_range_probe.py -q
python -m serdes_sim.ctle_v2b_diagnostic --help
python -m serdes_sim.ctle_v2b_analysis --help
```

```bash
python3 -m pytest tests/test_ctle_cascade_v2.py tests/test_ctle_benchmark_v2.py tests/test_ctle_stage1b_model.py \
  tests/test_ctle_v2b_diagnostic.py tests/test_ctle_v2b_analysis.py tests/test_ml_results_figure.py \
  tests/test_ctle_v2_diagnostic.py tests/test_ctle_v2_range_probe.py -q
python3 -m serdes_sim.ctle_v2b_diagnostic --help
python3 -m serdes_sim.ctle_v2b_analysis --help
```

**Step 2: quick run (3–5 minutes).** Three scenarios (a base scenario, its
extended version and one stress variant), 4,000-symbol streams.

```powershell
python -m serdes_sim.ctle_v2b_diagnostic --quick
```

```bash
python3 -m serdes_sim.ctle_v2b_diagnostic --quick
```

**Step 3: main run (2–3 hours).** About 7 CPU-hours. `--check-against`
checks that the base family's 625 Stage 1a candidates score exactly as in the
Stage 1a run, which shows that the new terms are really off there.

```powershell
python -m serdes_sim.ctle_v2b_diagnostic `
  --output data\ml_equalizer\v2-stage1b-diagnostic `
  --check-against data\ml_equalizer\v2-stage1a-diagnostic
```

```bash
python3 -m serdes_sim.ctle_v2b_diagnostic \
  --output data/ml_equalizer/v2-stage1b-diagnostic \
  --check-against data/ml_equalizer/v2-stage1a-diagnostic
```

In WSL, `nohup` keeps the run alive if the terminal closes; `tail -f` shows
its progress (Ctrl+C stops only the view):

```bash
nohup python3 -m serdes_sim.ctle_v2b_diagnostic \
  --output data/ml_equalizer/v2-stage1b-diagnostic \
  --check-against data/ml_equalizer/v2-stage1a-diagnostic > ~/stage1b.log 2>&1 &
tail -f ~/stage1b.log
```

To split the work into two runs of 1–1.5 hours each, give each run two
profiles and its own folder. Stage 1b passes if any profile passes.

```powershell
python -m serdes_sim.ctle_v2b_diagnostic --profiles P1,P2 `
  --output data\ml_equalizer\v2-stage1b-diagnostic-p1p2 `
  --check-against data\ml_equalizer\v2-stage1a-diagnostic
python -m serdes_sim.ctle_v2b_diagnostic --profiles P3,P4 `
  --output data\ml_equalizer\v2-stage1b-diagnostic-p3p4 `
  --check-against data\ml_equalizer\v2-stage1a-diagnostic
```

```bash
python3 -m serdes_sim.ctle_v2b_diagnostic --profiles P1,P2 \
  --output data/ml_equalizer/v2-stage1b-diagnostic-p1p2 \
  --check-against data/ml_equalizer/v2-stage1a-diagnostic
python3 -m serdes_sim.ctle_v2b_diagnostic --profiles P3,P4 \
  --output data/ml_equalizer/v2-stage1b-diagnostic-p3p4 \
  --check-against data/ml_equalizer/v2-stage1a-diagnostic
```

**Step 4: analysis (about 10 seconds).**

```powershell
python -m serdes_sim.ctle_v2b_analysis data\ml_equalizer\v2-stage1b-diagnostic
```

```bash
python3 -m serdes_sim.ctle_v2b_analysis data/ml_equalizer/v2-stage1b-diagnostic
```

For a split run, give both folders; they are analyzed as one run:

```powershell
python -m serdes_sim.ctle_v2b_analysis data\ml_equalizer\v2-stage1b-diagnostic-p1p2 data\ml_equalizer\v2-stage1b-diagnostic-p3p4 --output data\ml_equalizer\v2-stage1b-analysis
```

```bash
python3 -m serdes_sim.ctle_v2b_analysis data/ml_equalizer/v2-stage1b-diagnostic-p1p2 \
  data/ml_equalizer/v2-stage1b-diagnostic-p3p4 --output data/ml_equalizer/v2-stage1b-analysis
```

`--operational-floor-db` (default 11) sets the eye SNR a link needs to pass.
The analysis has nine sections:

| Section | Question |
|---|---|
| 1. Gate recap | The gate's headroom, recomputed (over both folders of a split run) |
| 2. Pass or fail | How often does the CTLE choice decide whether a link reaches 11 dB? |
| 3. Timing shifts | How often does the best candidate sample far from the pulse peak (a sign that it exploits a fixed crosstalk phase)? |
| 4. Stale choice | What is lost by keeping the CTLE picked before a new impairment appeared? |
| 5. Catalog edges | How often is the best code at a catalog edge, and what does that edge code add? |
| 6. Score surface | How many candidates are almost as good as the best one? |
| 7. Fixed settings | Regret of one fixed CTLE, and of a lookup table by loss |
| 8. Coarse-to-fine | Does the search meet the plan's quality bar (mean ≤ 0.05 dB, p95 ≤ 0.2 dB)? |
| 9. Extended minus base | What the planning-value terms change, by loss and by crosstalk |

| File | Content |
|---|---|
| `report.md` | The gate, the consistency check with Stage 1a and the main tables. Read this first |
| `summary.json` | Every number in the report |
| `scenario_summary.csv` | One row per profile, scenario and catalog (125, 625, 1,715) |
| `candidate_scores.csv` | One row per profile, scenario and candidate (493,920 rows, about 110 MB), with `family` and `in_625_catalog` |
| `manifest.json` | Versions, settings, profiles, every scenario's definition, the zeros and poles of every code |
| `analysis.md`, `analysis.json` | Added by Step 4 |

Keep each output folder unchanged after its run: it is the input of the
analysis and of later checks.

**Step 5 (optional): README figure (about 10 seconds).** Draws
`docs/figures/ml_stage1b_results.png`, the figure at the top of the README.
It runs the Step 4 analysis again in memory and refuses a `--quick` run. It
needs matplotlib; install it once with `python -m pip install -e ".[demo]"`.

```powershell
python examples\ml_results_figure.py data\ml_equalizer\v2-stage1b-diagnostic
```

```bash
python3 examples/ml_results_figure.py data/ml_equalizer/v2-stage1b-diagnostic
```

For a split run, give both folders, as in Step 4. `--output` writes the PNG
somewhere else.

## 7. V2 Stage 2: can physics pick the CTLE?

The physics selector records a known pattern at four reference CTLE settings
(17,600 symbols), fits the pulse and the noise, and predicts the eye SNR of
all 1,715 candidates. It is scored against labels: the full evaluator's score
of every candidate. The model is in the
[benchmark definition](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md#stage-2-physics-selector-v2-physics-selector-v1).

| Item | Value |
|---|---|
| Selector | `v2-physics-selector-v1` (four settings: A, A/2, B, C) |
| New labels | 32 `continuous` scenarios (Latin hypercube) and 24 `stress-drift` scenarios (the stress variants with drifting aggressors): 384,160 evaluations |
| Gate | For every profile, the four-setting design's mean regret is at most 0.1 dB over the `extended`, `continuous` and `stress-drift` families, and no choice has an invalid label |
| Regret | The best label minus the label of the chosen candidate, in dB |

Two commands: first the new labels, then the selector diagnostic, which reads
them together with the Stage 1b run.

**Step 1: check the code.**

```powershell
python -m pytest tests/test_ctle_physics_v2.py tests/test_ctle_v2_validation_labels.py tests/test_ctle_v2_selector.py -q
python -m serdes_sim.ctle_v2_validation_labels --help
python -m serdes_sim.ctle_v2_selector --help
```

```bash
python3 -m pytest tests/test_ctle_physics_v2.py tests/test_ctle_v2_validation_labels.py tests/test_ctle_v2_selector.py -q
python3 -m serdes_sim.ctle_v2_validation_labels --help
python3 -m serdes_sim.ctle_v2_selector --help
```

**Step 2: quick label run (3–5 minutes).** Two continuous scenarios and one
stress-drift scenario, 4,000-symbol streams. It writes
`data/ml_equalizer/v2-stage2-labels-quick`.

```powershell
python -m serdes_sim.ctle_v2_validation_labels --quick
```

```bash
python3 -m serdes_sim.ctle_v2_validation_labels --quick
```

**Step 3: main label run (about 4 hours).** 224 tasks (4 profiles × 56
scenarios). On a 4-core, 8-thread laptop with 7 workers, 214 tasks took
227 minutes (about 7 minutes per task and worker).
Read [Long runs](#long-runs) first: run it in WSL, with the PC kept awake.

```bash
nohup python3 -u -m serdes_sim.ctle_v2_validation_labels --workers 6 \
  --output data/ml_equalizer/v2-stage2-labels > ~/stage2-labels.log 2>&1 &
tail -f ~/stage2-labels.log
```

If it stops, repeat the same command with `--resume`. The finished tasks
are kept in `data/ml_equalizer/v2-stage2-labels.checkpoint/` (deleted at the
end):

```bash
nohup python3 -u -m serdes_sim.ctle_v2_validation_labels --workers 6 --resume \
  --output data/ml_equalizer/v2-stage2-labels >> ~/stage2-labels.log 2>&1 &
```

In PowerShell (foreground; keep the window open and do not press Ctrl+C):

```powershell
python -u -m serdes_sim.ctle_v2_validation_labels --workers 6 --output data\ml_equalizer\v2-stage2-labels
```

**Step 4: quick selector run (about 5 minutes).** The first scenario of each
family, profiles P1 and P4. Each worker first builds the catalog's noise
model (about a minute, once).

```powershell
python -m serdes_sim.ctle_v2_selector --quick `
  --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels-quick
```

```bash
python3 -m serdes_sim.ctle_v2_selector --quick \
  --labels data/ml_equalizer/v2-stage1b-diagnostic data/ml_equalizer/v2-stage2-labels-quick
```

**Step 5: main selector run (about 1 hour).** All 128 scenarios of both label
runs, all four profiles, both designs, with the oracle (about 2–4 CPU-hours,
most of it the oracle). `--output` is required. The [Long runs](#long-runs)
rules apply; after a stop, repeat the command with `--resume`.

```powershell
python -u -m serdes_sim.ctle_v2_selector `
  --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels `
  --output data\ml_equalizer\v2-stage2-selector
```

```bash
nohup python3 -u -m serdes_sim.ctle_v2_selector \
  --labels data/ml_equalizer/v2-stage1b-diagnostic data/ml_equalizer/v2-stage2-labels \
  --output data/ml_equalizer/v2-stage2-selector > ~/stage2-selector.log 2>&1 &
tail -f ~/stage2-selector.log
```

Options:

| Option | Effect |
|---|---|
| `--no-oracle` | Skips the oracle (the figure of merit on the true pulses and noise). Takes minutes instead of an hour, but the report then has no model-error column |
| `--profiles P1,P4` | Only these profiles (every label run must have them) |
| `--workers N` | Worker processes (default: CPU count minus one) |
| `--resume` | Continue a stopped run of the same command from `<output>.checkpoint/` (both Stage 2 tools) |

Outputs of Step 5:

| File | Content |
|---|---|
| `report.md` | The gate, then regret, baselines and model diagnostics per profile. Read this first |
| `summary.json` | Every number in the report |
| `predictions.csv` | One row per profile, scenario and design (128 × 4 × 2 = 1,024 rows): choice, regret, top-5 regret, rank correlation, bias, lock error, noise split, RLM, oracle and baselines |
| `manifest.json` | Versions, label runs, design settings, acquisition lengths, operation counts |

The `base` and `stress` families have aggressors at a fixed phase, so their
regret is reported but is not part of the gate (see the benchmark
definition).
