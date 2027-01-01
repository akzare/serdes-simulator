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
  interrupted run must be started again, except the Stage 2, 3 and 5
  tools, which can resume (`--resume`, see [Long runs](#long-runs)).
- **Runs of an hour or more:** read [Long runs](#long-runs) first.
- **Quick runs** (`--quick`) only show that a command works. Do not analyze
  their numbers.
- **Analysis tools** (`ctle_v2_analysis`, `ctle_v2b_analysis`) measure
  nothing. They add `analysis.md` and `analysis.json` to the run folder (or to
  `--output`) and change nothing else.
- **The figure scripts** measure nothing either: `examples/selection_cost_figure.py`
  draws the README's figure (section 8) and `examples/ml_results_figure.py` the
  figure in `docs/RESULTS.md` (sections 6 and 7). Each writes one PNG to
  `docs/figures/` (or to `--output`) and replaces the old one.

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
    S1B --> F2["Results figure<br/>ml_results.png"]
    S1B -->|labels| SEL["Stage 2 selector<br/>v2-stage2-selector"]
    L2["Stage 2 labels<br/>v2-stage2-labels"] -->|labels| SEL
    SEL -->|physics row| F2
    S1B -->|labels| FAST["Stage 3 fast diagnostic<br/>v2-stage3-fast"]
    L2 -->|labels| FAST
    SEL -->|check against| FAST
    FAST --> F3["README figure<br/>selection_cost.png"]
    PROBE["Stage 5 probe<br/>v2-baud-rate-probe"] -.->|first| GATE
    S1B -->|labels| GATE["Stage 5 ML gate<br/>v2-stage5-ml-gate"]
    L2 -->|labels| GATE
    SEL -->|check against| GATE
```

All folders are under `data/ml_equalizer/`.

| Stage | Command | Question | Time | Result |
|---|---|---|---|---|
| 1a | `ctle_v2_diagnostic` | Does the CTLE choice matter? | 10–15 min | Gate passed, all profiles (2026-12-29) |
| Probe | `ctle_v2_range_probe` | Do the stages need more peaking? | 15–20 min | Widen to codes −2..4 (2026-12-29) |
| 1b | `ctle_v2b_diagnostic` | Does it still matter with the new impairments? | 2–3 h | Gate passed, all profiles (2026-12-30) |
| 2 | `ctle_v2_validation_labels` | Labels for two more scenario families | 3.7 h | Done; no invalid measurement (2026-12-31) |
| 2 | `ctle_v2_selector` | Can physics pick the CTLE from a 17,600-symbol acquisition? | 40 min | Gate passed, all profiles: mean regret 0.024–0.060 dB (2026-12-31) |
| 3 | `ctle_v2_fast_diagnostic` | Does a short measurement (about 10,000 symbols) choose as well as the full evaluator? | 67 min | Gate failed: top 5 passed (0.025–0.029 dB), the fast search did not (0.059–0.081 dB) (2027-01-01) |
| 5 | `ctle_v2_baud_rate_probe` | On new links: does physics without A/2 choose as well? | 21 min | `baud-rate` 0.025–0.052 dB against the oracle; no change to the frozen settings (2027-01-01) |
| 5 | `ctle_v2_ml_gate` | Is there room for ML? Physics without A/2 against the labels | 67 min | Every profile closed: mean regret 0.028–0.083 dB, so ML stops (2027-01-01) |

Times: Stages 1a and 1b on an 8-core machine; Stages 2 and 3 on a 4-core,
8-thread laptop with 6 workers.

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

Runs of an hour or more: the Stage 1b diagnostic, the Stage 2 labels and
selector, the Stage 3 fast diagnostic and the Stage 5 ML gate.

**The recipe that works.** On 2026-12-31 the Stage 2 labels (224 tasks,
225 minutes) and the selector (128 scenarios, 40 minutes) both finished
without a stop or any data loss, on a 4-core, 8-thread laptop, like this:

| Step | What to do | Why |
|---|---|---|
| 1 | Plug in the laptop and keep the lid open | Sleep and standby freeze a run, in Windows and in WSL |
| 2 | Start the keep-awake script (below) in its own PowerShell window | Windows does not sleep while that window is open. It changes no settings |
| 3 | In a second window, activate the venv and start the run in the foreground: `python -u ... --workers 6 \| Tee-Object` | `-u` writes every progress line at once. 6 workers were as fast as 7 on this laptop. `Tee-Object` keeps a copy of the log |
| 4 | Leave that window alone; watch the log from a third window | A Ctrl+C in the run's window stops the run |
| 5 | If the run stops or stalls, start the same command again with `--resume` | The Stage 2, 3 and 5 tools keep every finished task in `<output>.checkpoint/` |

```mermaid
flowchart TD
    A["Keep-awake script running<br/>(window 1)"] --> B["Start the run, foreground<br/>python -u ... | Tee-Object (window 2)"]
    B --> C{"A new log line<br/>in 20 minutes?"}
    C -- yes --> D{"Finished?"}
    D -- no --> C
    D -- yes --> E["Outputs written,<br/>checkpoint deleted"]
    C -- no --> F["Stop it: Ctrl+C<br/>in window 2"]
    F --> G["Same command with --resume<br/>and Tee-Object -Append"]
    G --> C
```

The keep-awake script (window 1). Closing the window ends it:

```powershell
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$k = Add-Type -MemberDefinition $sig -Name Awake -Namespace Win -PassThru
# 0x80000003 = keep the system and the display awake until this window closes
$k::SetThreadExecutionState([uint32]"0x80000003") | Out-Null
while ($true) { Start-Sleep 60; $k::SetThreadExecutionState([uint32]"0x80000003") | Out-Null }
```

The run (window 2), with the Stage 2 labels as the example:

```powershell
python -u -m serdes_sim.ctle_v2_validation_labels --workers 6 --output data\ml_equalizer\v2-stage2-labels | Tee-Object -FilePath "$HOME\stage2-labels.log"
```

Watching it (window 3; Ctrl+C here stops only the watching):

```powershell
Get-Content "$HOME\stage2-labels.log" -Wait
```

After a stop, the same command with `--resume`, appending to the log:

```powershell
python -u -m serdes_sim.ctle_v2_validation_labels --workers 6 --resume --output data\ml_equalizer\v2-stage2-labels | Tee-Object -FilePath "$HOME\stage2-labels.log" -Append
```

In WSL the same run can go to the background with `nohup` (keep Windows
awake all the same):

```bash
nohup python3 -u -m serdes_sim.ctle_v2_validation_labels --workers 6 \
  --output data/ml_equalizer/v2-stage2-labels > ~/stage2-labels.log 2>&1 &
tail -f ~/stage2-labels.log
```

**Is it still progressing?** With 6 workers, a label task takes about
6 minutes per worker, so a new line comes every 1–2 minutes; the selector
writes a line about every 20 seconds, the Stage 3 diagnostic about every
30 seconds (with gaps of a few minutes at hard P4 scenarios). If no line comes for 20 minutes, look
at the workers twice, 10 seconds apart:

```powershell
Get-Process python | Select-Object Id, CPU
```

Workers whose CPU time grows while no line comes, or idle workers while tasks
remain, mean a stall: stop the run and resume it.

**What went wrong before (2026-12-30 and 31).** Two label runs were lost
before this recipe:

| What happened | Cause | Rule now |
|---|---|---|
| After the laptop woke from sleep, no task finished for hours | Sleep and standby; the workers came back far slower | Keep the PC awake (steps 1 and 2) |
| Stuck at 214 of 224 tasks, then stopped | Idle workers while tasks were left; then a Ctrl+C reached the run through a shared console (`Start-Process -NoNewWindow`) | A foreground run in its own window (steps 3 and 4); never `Start-Process -NoNewWindow` |
| Almost 4 hours lost each time | The outputs were written only at the end | Checkpoints and `--resume` (step 5) |

Bash syntax (`nohup`, `&`, `tail`) does not work in PowerShell: it fails at
once with a parser error.

## 2. Tests

The full suite takes 8–10 minutes:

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

**The README's example** (about 75 seconds on the 4-core laptop, with
every CPU; it writes nothing). It simulates one new link (seed 8001, outside every test, prior
and probe link), lets the physics selector pick, and measures all 1,715
settings to find the true best. `--receiver P1..P4` and `--seed` choose
another receiver or link; its test is `tests/test_pick_ctle.py`.

```powershell
python examples\pick_ctle.py
```

```bash
python3 examples/pick_ctle.py
```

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

**Step 5 (optional): results figure (about 10 seconds).** Draws
`docs/figures/ml_results.png`, the figure in `docs/RESULTS.md`. It runs
the Step 4 analysis again in memory and refuses a `--quick` run. It needs
matplotlib; install it once with `python -m pip install -e ".[demo]"`. Once
the Stage 2 selector has run, add its row with `--selector` (section 7,
Step 6).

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
scenarios). On a 4-core, 8-thread laptop with 6 workers it took 225 minutes.
Follow [Long runs](#long-runs): keep the PC awake and run it in its own
window.

```powershell
python -u -m serdes_sim.ctle_v2_validation_labels --workers 6 --output data\ml_equalizer\v2-stage2-labels | Tee-Object -FilePath "$HOME\stage2-labels.log"
```

```bash
nohup python3 -u -m serdes_sim.ctle_v2_validation_labels --workers 6 \
  --output data/ml_equalizer/v2-stage2-labels > ~/stage2-labels.log 2>&1 &
tail -f ~/stage2-labels.log
```

If it stops, start the same command again with `--resume` (and
`Tee-Object -Append`, or `>>` in WSL). The finished tasks are kept in
`data/ml_equalizer/v2-stage2-labels.checkpoint/`, which is deleted at the end.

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

**Step 5: main selector run (about 40 minutes).** All 128 scenarios of both
label runs, all four profiles, both designs, with the oracle. On the laptop
with 6 workers it took 40 minutes. `--output` is required. The
[Long runs](#long-runs) rules apply; after a stop, start the same command
again with `--resume`.

```powershell
python -u -m serdes_sim.ctle_v2_selector --workers 6 --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels --output data\ml_equalizer\v2-stage2-selector | Tee-Object -FilePath "$HOME\stage2-selector.log"
```

```bash
nohup python3 -u -m serdes_sim.ctle_v2_selector --workers 6 \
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

**Step 6 (optional): results figure with the physics row (about 10 seconds).**
Redraws `docs/figures/ml_results.png` with the physics selector as the last
row of the right panel (its `extended`-family regret, on the same links as
the Stage 1b rows). It refuses a `--quick` or unfinished selector run.

```powershell
python examples\ml_results_figure.py data\ml_equalizer\v2-stage1b-diagnostic --selector data\ml_equalizer\v2-stage2-selector
```

```bash
python3 examples/ml_results_figure.py data/ml_equalizer/v2-stage1b-diagnostic --selector data/ml_equalizer/v2-stage2-selector
```

## 8. V2 Stage 3: does a short measurement choose as well?

A receiver measures one CTLE setting at a time, briefly, with new noise each
time. The fast evaluator does the same: 256 symbols to settle, 2,000 to train
the equalizer (least squares), 8,000 to measure, and new random streams for
every measurement. Stage 3 checks that its choices are as good as those of
the full evaluator (100,000 symbols per try). Everything below was fixed in
[plan §9.1](ML_EQUALIZER_V2_PLAN.md#91-stage-3-pre-registration-frozen-2026-12-31-before-any-stage-3-run)
before any run. The model is in the
[benchmark definition](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md#stage-3-fast-evaluator-v2-fast-evaluator-v1).

| Item | Value |
|---|---|
| Fast evaluator | `v2-fast-evaluator-v1`: 10,261 symbols per try for P1 and P4, 10,262 for P2, 10,263 for P3 (settle, FFE delay, training, measurement) |
| Tasks | `top5`: choose among the physics selector's top 5. `search`: the complete coarse-to-fine search, run live with fast measurements |
| Added regret | The fast choice's regret minus that of a full-evaluator choice made on its own new streams (the "full repeat"), same task |
| Gate | For every profile and both tasks, mean added regret at most 0.05 dB over the 80 validation scenarios, with no invalid choice |
| Draws | 4 per scenario; 95% intervals over scenarios |
| Reported, not gated | Physics top 1 against 1, 2, 3 or 5 fast checks, and a combined choice; NLMS for P4; consistency on the 81 coarse points; symbols per method |

One command. It reads the Stage 1b run and the Stage 2 labels, re-runs the
Stage 2 physics selector (it is deterministic; `--check-selector` confirms its
choices against the Stage 2 run) and measures.

**Step 1: check the code.**

```powershell
python -m pytest tests/test_ctle_fast_v2.py tests/test_ctle_v2_fast_diagnostic.py -q
python -m serdes_sim.ctle_v2_fast_diagnostic --help
```

```bash
python3 -m pytest tests/test_ctle_fast_v2.py tests/test_ctle_v2_fast_diagnostic.py -q
python3 -m serdes_sim.ctle_v2_fast_diagnostic --help
```

**Step 2: quick run (about 3 minutes).** The first scenario of each family,
profiles P1 and P4, 1 draw, 2 calibration scenarios: 10 tasks. It writes
`data/ml_equalizer/v2-stage3-fast-quick`. Each worker first builds the
catalog's noise model (about 2 minutes, once).

```powershell
python -m serdes_sim.ctle_v2_fast_diagnostic --quick --workers 2 `
  --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels `
  --check-selector data\ml_equalizer\v2-stage2-selector
```

```bash
python3 -m serdes_sim.ctle_v2_fast_diagnostic --quick --workers 2 \
  --labels data/ml_equalizer/v2-stage1b-diagnostic data/ml_equalizer/v2-stage2-labels \
  --check-selector data/ml_equalizer/v2-stage2-selector
```

**Step 3: main run (67 minutes on the laptop; it had been estimated at 2.5 hours).** 416 tasks: 320 validation
tasks (4 profiles × 80 scenarios, 4 draws each) and 96 short calibration
tasks (4 profiles × 24 scenarios). Follow [Long runs](#long-runs): keep the
PC awake and run it in its own window. `--output` is required.

```powershell
python -u -m serdes_sim.ctle_v2_fast_diagnostic --workers 6 --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels --check-selector data\ml_equalizer\v2-stage2-selector --output data\ml_equalizer\v2-stage3-fast | Tee-Object -FilePath "$HOME\stage3-fast.log"
```

```bash
nohup python3 -u -m serdes_sim.ctle_v2_fast_diagnostic --workers 6 \
  --labels data/ml_equalizer/v2-stage1b-diagnostic data/ml_equalizer/v2-stage2-labels \
  --check-selector data/ml_equalizer/v2-stage2-selector \
  --output data/ml_equalizer/v2-stage3-fast > ~/stage3-fast.log 2>&1 &
tail -f ~/stage3-fast.log
```

After a stop, the same command with `--resume`, appending to the log:

```powershell
python -u -m serdes_sim.ctle_v2_fast_diagnostic --workers 6 --resume --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels --check-selector data\ml_equalizer\v2-stage2-selector --output data\ml_equalizer\v2-stage3-fast | Tee-Object -FilePath "$HOME\stage3-fast.log" -Append
```

The finished tasks are kept in `data/ml_equalizer/v2-stage3-fast.checkpoint/`,
which is deleted at the end.

**Reading the log.** One line per task, for example
`[37/416] P4 cont-05: added regret top5 0.012, search 0.000 dB (21.4 min)`:
that scenario's mean added regret over its 4 draws, for both gated tasks.
In the main run the first line came after 2.6 minutes (the noise model,
then the first tasks). After that, a line came every 9 seconds on average
and at most 48 seconds apart. No line for 20 minutes is a stall (see
[Long runs](#long-runs)). The 96 calibration tasks come last and took the
final 2 minutes.

Options:

| Option | Effect |
|---|---|
| `--profiles P1,P4` | Only these profiles (every label run must have them) |
| `--check-selector <folder>` | Check that the physics top 1 equals the Stage 2 selector run's choice (read at the start; the result is in the report's notes) |
| `--workers N` | Worker processes (default: CPU count minus one) |
| `--resume` | Continue a stopped run of the same command from `<output>.checkpoint/` |

Outputs:

| File | Content |
|---|---|
| `report.md` | The gate, then both choices per task, consistency, the fast-check study, calibration, symbols and notes. Read this first |
| `summary.json` | Every number in the report, plus the worker time per task |
| `choices.csv` | One row per profile, scenario, draw and task: fast, full-repeat and label choices, regrets, flips, the winner's optimism, tries and symbols |
| `checks.csv` | One row per profile, scenario, draw, number of checks and rule |
| `calibration.csv` | The 24 calibration scenarios: prediction, label and fast score of each top-5 candidate |
| `measurements.csv` | Every fast, full-repeat and NLMS measurement, next to its label |
| `manifest.json` | Versions, label runs, fast and label settings, symbol counts, calibration scenarios |

Quick-run numbers are not for analysis: one draw of three scenarios.

**README figure (optional, about 5 seconds).** Draws
`docs/figures/selection_cost.png`, the figure at the top of the README:
the symbols each way of choosing uses before it chooses, against its mean
regret, as the mean and range over P1–P4. It reads the run's
`summary.json` only and refuses a `--quick` run or another tool's folder.
It needs matplotlib (`python -m pip install -e ".[demo]"`).

```powershell
python examples\selection_cost_figure.py data\ml_equalizer\v2-stage3-fast
```

```bash
python3 examples/selection_cost_figure.py data/ml_equalizer/v2-stage3-fast
```

## 9. V2 Stage 5 ML gate: is there room for ML?

The Stage 2 selector records A twice: at its lock and half a UI later (A/2).
A receiver that samples once per UI has no A/2. This gate asks whether
physics without A/2 still chooses well. If it does for every profile, there
is no room for ML, and the ML track stops. Everything below was fixed in
[plan §9.2](ML_EQUALIZER_V2_PLAN.md#92-stage-5-ml-gate-pre-registration-frozen-2027-01-01-before-any-stage-5-run)
before any run. The model is in the
[benchmark definition](ML_EQUALIZER_BENCHMARK_3STAGE_V2.md#stage-5-ml-gate-baud-rate-physics-v2-baud-rate-selector-v1).

| Item | Value |
|---|---|
| Opponent | `baud-rate`: records A, B and C only (17,592 symbols); a joint fit completes A's pulse between the UI samples |
| Priors | From 64 new links outside the 80 (seed 9100), built at the start of every run |
| Gate | Per profile, over the 80 validation scenarios: ML stays open if the `baud-rate` mean regret is at least 0.1 dB, or if one of its choices is invalid |
| Also reported | `baud-rate-13200` (13,200 symbols), `a-only` (weak baseline), `four-setting` (Stage 2, with A/2); p95, each family, the gap to `four-setting`, the estimate errors |
| Result (2027-01-01) | Every profile closed: P1 0.028, P2 0.047, P3 0.048, P4 0.083 dB, no invalid choice; `four-setting` matched Stage 2 in 320 of 320. Stop ML |

| Result | Next step |
|---|---|
| Every profile closed | Stop ML: skip Stage 4's training set, go to the fallback (Stage 6) and the fresh holdout (Stage 7), and correct the claim that physics cannot see aliasing without A/2 |
| A profile open | Name it and the causes, estimate the Stage 4 label time, and stop before making any data |

**Step 1: check the code (a few minutes).**

```powershell
python -m pytest tests/test_ctle_physics_v2.py tests/test_ctle_physics_baud_v2.py tests/test_ctle_v2_ml_gate.py tests/test_ctle_v2_baud_rate_probe.py -q
python -m serdes_sim.ctle_v2_ml_gate --help
```

```bash
python3 -m pytest tests/test_ctle_physics_v2.py tests/test_ctle_physics_baud_v2.py tests/test_ctle_v2_ml_gate.py tests/test_ctle_v2_baud_rate_probe.py -q
python3 -m serdes_sim.ctle_v2_ml_gate --help
```

**Step 2: the probe on 24 new links (20–40 minutes, estimate).** The plan
allows it before the gate: it uses no validation scenario and no label. It
scores the same four designs against the oracle. Its quick run (2 links,
P1 and P4) checks the command and writes
`data/ml_equalizer/v2-baud-rate-probe-quick`:

```powershell
python -m serdes_sim.ctle_v2_baud_rate_probe --quick --workers 2
python -u -m serdes_sim.ctle_v2_baud_rate_probe --workers 6 --output data\ml_equalizer\v2-baud-rate-probe | Tee-Object -FilePath "$HOME\baud-rate-probe.log"
```

```bash
python3 -m serdes_sim.ctle_v2_baud_rate_probe --quick --workers 2
nohup python3 -u -m serdes_sim.ctle_v2_baud_rate_probe --workers 6 \
  --output data/ml_equalizer/v2-baud-rate-probe > ~/baud-rate-probe.log 2>&1 &
tail -f ~/baud-rate-probe.log
```

Leave out `--scales` for now: longer records are the later P4 step, which
gets its own pre-registration after this gate. If the probe leads to a
change of the frozen settings, the change is added to plan §9.2, dated,
before Step 4.

**Step 3: quick gate run (about 5 minutes).** The first scenario of each
family, profiles P1 and P4, and a prior from 4 links. It writes
`data/ml_equalizer/v2-stage5-ml-gate-quick`. Each worker first builds the
catalog's noise model (about 2 minutes, once). Its `summary.json` has the
time per scenario (`task_seconds`), which gives the estimate for Step 4.

```powershell
python -m serdes_sim.ctle_v2_ml_gate --quick --workers 2 `
  --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels `
  --check-selector data\ml_equalizer\v2-stage2-selector
```

```bash
python3 -m serdes_sim.ctle_v2_ml_gate --quick --workers 2 \
  --labels data/ml_equalizer/v2-stage1b-diagnostic data/ml_equalizer/v2-stage2-labels \
  --check-selector data/ml_equalizer/v2-stage2-selector
```

**Step 4: the gate (40–80 minutes, estimate).** 80 tasks: one per validation
scenario, each with all four profiles and all four designs. Follow
[Long runs](#long-runs): keep the PC awake and run it in its own window.
`--output` is required.

```powershell
python -u -m serdes_sim.ctle_v2_ml_gate --workers 6 --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels --check-selector data\ml_equalizer\v2-stage2-selector --output data\ml_equalizer\v2-stage5-ml-gate | Tee-Object -FilePath "$HOME\stage5-ml-gate.log"
```

```bash
nohup python3 -u -m serdes_sim.ctle_v2_ml_gate --workers 6 \
  --labels data/ml_equalizer/v2-stage1b-diagnostic data/ml_equalizer/v2-stage2-labels \
  --check-selector data/ml_equalizer/v2-stage2-selector \
  --output data/ml_equalizer/v2-stage5-ml-gate > ~/stage5-ml-gate.log 2>&1 &
tail -f ~/stage5-ml-gate.log
```

After a stop, the same command with `--resume`, appending to the log:

```powershell
python -u -m serdes_sim.ctle_v2_ml_gate --workers 6 --resume --labels data\ml_equalizer\v2-stage1b-diagnostic data\ml_equalizer\v2-stage2-labels --check-selector data\ml_equalizer\v2-stage2-selector --output data\ml_equalizer\v2-stage5-ml-gate | Tee-Object -FilePath "$HOME\stage5-ml-gate.log" -Append
```

The finished scenarios are kept in
`data/ml_equalizer/v2-stage5-ml-gate.checkpoint/`, which is deleted at the
end.

**Reading the log.** The first line is `building the prior from 64 links
(seed 9100)`. Then comes one line per scenario, for example
`[12/80] cont-05: baud-rate regret P1 0.000, P2 0.012, P3 0.000, P4 0.041 dB (9.3 min)`:
the `baud-rate` design's regret in that scenario, per profile. The console
ends with the gate per profile and the verdict. No line for 20 minutes is a
stall (see [Long runs](#long-runs)).

Options (both tools take `--profiles`, `--workers`, `--resume` and `--quick`):

| Option | Effect |
|---|---|
| `--labels <folders>` | Gate: the label runs (the Stage 1b run and the Stage 2 labels) |
| `--check-selector <folder>` | Gate: check that `four-setting` chooses as in the Stage 2 selector run (the result is in the report) |
| `--links N`, `--seed S` | Probe: the number of links (24) and their root seed (7300); seeds of other families are refused |
| `--scales 1,2,4` | Probe: also run every design with 2× and 4× longer records |

Outputs:

| File | Content |
|---|---|
| `report.md` | Gate: the gate and its decision, every design per profile and family, the estimates, the prior, the Stage 2 check. Probe: every design against the oracle. Read this first |
| `choices.csv` (gate), `probe.csv` (probe) | One row per profile, scenario (or link) and design |
| `prior.json` | The prior: spectra, scale, offsets and model errors per clock rule, and its link IDs |
| `summary.json` | Every number in the report, plus the worker time per task |
| `manifest.json` | Versions, inputs, the designs and their symbols, the prior's summary |

Quick-run numbers are not for analysis.
