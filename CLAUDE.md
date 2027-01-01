# CLAUDE.md: serdes-simulator

Context for Claude Code sessions in this repository. Durable rules come first.
The dated status snapshot at the end goes stale, so check it against `git log`
and the design docs.

## The project

- `src/serdes_sim/` is a behavioral PAM4 SerDes simulator: channel, TX, CTLE,
  FFE/DFE, clock-recovery proxies, eye and SNR metrics. On top of it sits an
  ML-equalizer research track. Its goal is to pick a CTLE setting from a short
  observation instead of searching the whole catalog.
- **V1 (Phases 1–5) is finished and frozen.** The files are `ctle_cascade.py`,
  `ctle_benchmark.py`, `ctle_dataset.py`, `ctle_ranker.py` and
  `ctle_test_eval.py`. Saved datasets and models depend on them, so never
  change their behavior.
- **V2** follows `docs/design_doc/ML_EQUALIZER_V2_PLAN.md`: physics first, and ML
  only if a headroom gate passes. There is one small PR per stage, and each
  stage has an exit gate (plan §9). The V2 modules:

  | Module | Content |
  |---|---|
  | `ctle_cascade_v2.py` | Catalogs (625 and 1,715: shelf plus three stages), AFE, PVT corners, frequency-domain filtering |
  | `ctle_benchmark_v2.py` | Receiver profiles P1–P4, crosstalk, clock rules, Stage 1b impairments, candidate evaluator, coarse-to-fine |
  | `ctle_v2_diagnostic.py` | Stage 1a diagnostic and gate |
  | `ctle_v2_analysis.py` | Reusable analysis of a Stage 1a diagnostic run |
  | `ctle_v2_range_probe.py` | Catalog-range probe: do the stages need more peaking? |
  | `ctle_v2b_diagnostic.py` | Stage 1b diagnostic and gate (three scenario families, 1,715 candidates) |
  | `ctle_v2b_analysis.py` | Reusable analysis of a Stage 1b run (one folder or a run split by profile) |
  | `ctle_physics_v2.py` | Stage 2 physics selector: reference acquisition (A, A/2, B, C), pulse and noise fits, figure of merit, oracle |
  | `ctle_v2_validation_labels.py` | Stage 2 labels: `continuous` (Latin hypercube) and `stress-drift` families, Stage 1b layout |
  | `ctle_v2_selector.py` | Stage 2 diagnostic and gate: the selector against the labels |
  | `ctle_v2_checkpoint.py` | Checkpoints of long runs: one file per finished task, `--resume` |
  | `ctle_fast_v2.py` | Stage 3 fast evaluator: 256 settle + 2,000 LS training + 8,000 measured symbols, a new seed per measurement, symbol accounting, fast search |
  | `ctle_v2_fast_diagnostic.py` | Stage 3 diagnostic and gate (plan §9.1): fast against full-repeat choices, fast-check study, calibration, `--resume` |
  | `ctle_physics_baud_v2.py` | Stage 5 baud-rate physics (A, B, C; no A/2): joint fit of A's half-UI samples from B and C, priors from 64 links outside the 80, the selector |
  | `ctle_v2_ml_gate.py` | Stage 5 ML gate (plan §9.2): four designs against the labels, `--check-selector`, `--resume` |
  | `ctle_v2_baud_rate_probe.py` | Stage 5 probe: the gate's designs on new links (seed 7300), scored by the oracle; rewrites the user's rough probe |

- Read these first, all in `docs/design_doc/`:
  - `ML_EQUALIZER_V2_PLAN.md`
  - `ML_EQUALIZER_BENCHMARK_3STAGE_V2.md`: the exact V2 model
  - `ML_EQUALIZER_COMMANDS.md`: every run command
  - `PAM4_SERDES_REFERENCE_NOTES.md`: a summary of the reference PDFs
  - `ML_EQUALIZER_V1_AUDIT.md`
  - `ML_EQUALIZER_PROPOSAL.md`: the idea, hypotheses, rules and status
- The README ("SerDes Equalizer Lab: pick the best PAM4 CTLE setting
  without a search", since 2027-01-01) stays at most about 1,000 words:
  question, a three-sentence answer, one figure, three practical results,
  "Try it" (first command `python examples/pick_ctle.py`), tutorials,
  links, limits, license.
  - The words, receivers, test links and every stage's results are in
    `docs/RESULTS.md`; modules, validation and layout in
    `docs/PACKAGE_GUIDE.md`.
  - Audience: SerDes DSP, front-end and link-training engineers, and it
    must stay clear to a newcomer: simple English, every term defined before
    it is used, and no stage numbers, "gate", "V2" or "P1 to P4" without an
    explanation. It names no companies and claims nothing beyond the
    measured simulation results.
  - Its figure (`docs/figures/selection_cost.png`) is drawn by
    `examples/selection_cost_figure.py` from the Stage 3 run's
    `summary.json` (test: `tests/test_selection_cost_figure.py`). The figure
    in `docs/RESULTS.md` (`ml_results.png`) is drawn by
    `examples/ml_results_figure.py` (test: `tests/test_ml_results_figure.py`).
    Drawing measures nothing, so Claude may run both.
  - `examples/pick_ctle.py` (test: `tests/test_pick_ctle.py`) simulates one
    new link (seed 8001) and writes nothing, so Claude may run it. Its
    printed numbers may differ slightly between machines; tests never
    compare them with stored values.

## Working rules from the user

1. **The user runs data commands; Claude does not.** This covers dataset
   generation, diagnostics, probes, training and evaluation, which write under
   `data/`.
   - When the code is done, document the commands for that version in
     `docs/design_doc/ML_EQUALIZER_COMMANDS.md`, for both PowerShell and WSL.
   - Then ask the user to run them, and analyze the outputs when they ask.
   - Unit tests and tiny development probes are fine to run.
2. **Never write into `data/`.** Write analysis outputs to a scratch directory;
   the tools take `--output`.
3. **Code must be readable line by line.** The user asked for this twice; see
   Code style.
4. **Create a new branch before starting a stage**, so its changes can be
   committed, pushed and opened as a PR.
5. **Documents**: concise, crystal clear, simple English, no dense text. Use
   tables and Mermaid diagrams where they help the reader. Stay exact: check
   every number against the code or the saved results.

## Code style

- **Comments.** Every Python file you create or change gets:
  - a module docstring;
  - a docstring for each function and class (purpose, arguments, units);
  - a clear comment on nearly every statement or small block, saying what it
    does, why, and in which units.

  Tests too: say what each test checks and why. Prefer simple, explicit steps
  over clever one-liners, so every line can be explained.
- **Settings and results** are frozen dataclasses. Validate them in
  `__post_init__` with clear `ValueError` messages. Reject `bool` where an
  integer is expected, and reject NaN and infinity.
- **Python versions.** Code must run on Python 3.10 and 3.12 (the CI matrix,
  `.github/workflows/tests.yml`).
  - Use `from __future__ import annotations`.
  - Use no syntax or standard-library API newer than 3.10.
  - Quick syntax check: `ast.parse(source, feature_version=(3, 10))`.
- **Command-line tools** follow the existing pattern:
  - `main(argv)` with argparse;
  - `--quick` for a smoke run;
  - refuse an existing output directory;
  - write `manifest.json` (versions, settings, scenario definitions) next to
    the results, plus a readable `report.md`;
  - make the measuring function injectable (`measure=`) so tests can fake it.
- **Every change updates its docs**: the benchmark doc, the commands doc and
  `CHANGELOG.md` (Unreleased). After a stage's results, also update the
  README's "Results so far" and the proposal's status.

## Modeling conventions (V2)

- **Units.** Time is in UI. Frequency is in cycles/UI (Nyquist is 0.5).
  Signals are in PAM4 level units (levels −3, −1, +1, +3). The launch is
  800 mV peak to peak, so one level unit is 133.3 mV. Waveforms use 16 samples
  per UI; clock recovery uses 64.
- **Versioning.** Changing any of these changes the benchmark and needs a new
  version ID:
  - the catalog;
  - a coupling model;
  - a clock rule;
  - an evaluator default.

  Every output records `BENCHMARK_ID_*` and `*_VERSION`. Old versions must stay
  reproducible: a new model term gets a default that reproduces the old results
  bit for bit.
- **Determinism.**
  - The evaluator is deterministic, and `evaluate` consumes no random numbers.
  - All randomness comes from named `SeedSequence` children created in
    `prepare`. Append new named streams at the end of the list, so the existing
    streams stay identical.
  - All candidates of a scenario share its streams (common random numbers).
    That is why coarse-to-fine can be replayed exactly on stored measurements.
- **Candidates.**
  - IDs have the form `ctle-S{s}-L{l}-M{m}-H{h}`.
  - In each stage, code 0 is the lowest zero, which gives the most peaking.
  - The reference CTLE is `ctle-S0-L2-M2-H2`. The catalog center is
    `ctle-S2-L2-M2-H2` (625 candidates) or `ctle-S2-L1-M1-H1` (1,715).
- **Score.** The score is the CMIS minimum eye SNR in dB. Analyses use 11 dB
  as the operational floor (pre-FEC BER about 1.5e-4).
- **Trainers.** Diagnostics default to the converged least-squares (`ls`)
  trainer. NLMS is the label definition; the NLMS label for P4 is an open
  Stage 3 item.
- **v1 and v2 stay in separate modules.** That is the recommendation. The user
  asked about merging them and has not decided.

## Environment and tests

- Claude edits on Windows (PowerShell). The user runs long jobs in WSL with its
  own `.venv` (`python3 -m ...`); see "Environment setup" in
  `ML_EQUALIZER_COMMANDS.md`.
- Full suite: `python -m pytest -q`. It takes 8–10 minutes; on 2026-12-31
  (with the Stage 3 modules) the result was 582 passed, 1 skipped.
- Windows quirks:
  - run scripts that print non-ASCII text with `python -X utf8`;
  - `pandas` is not installed;
  - git's LF-to-CRLF warnings are harmless.
- Keep scratch scripts and outputs outside the repository.

## Long data runs: lessons from a lost night (2026-12-30/31)

**What happened.** The user started the Stage 2 label run (224 tasks,
about 4 hours) from Windows PowerShell, with `Start-Process -NoNewWindow`.
The run was lost twice:

1. The laptop slept from about 11:24 PM to 5:29 AM (Windows power log,
   Kernel-Power events 42, 506 and 507). After it woke, all 7 workers used
   CPU, but no task finished for about 2 hours. The run was restarted.
2. The second run stopped at 214 of 224: 4 workers idle and 3 busy while
   10 tasks were left. Then a Ctrl+C reached it through the shared console.
   The outputs are written only at the end, so all of it was lost.

**What was changed.** Both Stage 2 tools now keep each finished task in
`<output>.checkpoint/` and take `--resume` (`ctle_v2_checkpoint.py`).
`ML_EQUALIZER_COMMANDS.md` has a "Long runs" section.

**What then worked (2026-12-31).** The labels (224 tasks, 225 minutes) and
the selector (128 scenarios, 40 minutes) both finished without a stop or any
data loss. The recipe, now "Long runs" in the commands doc:

1. the keep-awake script in its own PowerShell window;
2. the run in the foreground of a second window, with the venv active:
   `python -u -m ... --workers 6 --output ... | Tee-Object -FilePath "$HOME\<name>.log"`;
3. no keys pressed in that window; the log watched from a third one.

**Rules for the next long command you hand the user:**

- **Give that PowerShell recipe** (the user runs from PowerShell). WSL with
  `nohup python3 -u ...` is the alternative. Never `Start-Process
  -NoNewWindow`, and never bash syntax (`nohup`, `&`, `tail`) for PowerShell.
- **Tell the user to keep the PC awake** (the script in "Long runs").
- **Any new tool that runs an hour or more must checkpoint.** Reuse
  `ctle_v2_checkpoint.Checkpoint` and give it a `--resume` flag.
- **Give time estimates measured on the user's laptop.** It has 4 cores and
  8 threads (i7-8550U) and 16 GB of RAM, and VS Code uses about 5 GB of
  that. The Stage 2 label tasks took about 6 minutes per task and worker
  with 6 workers (7 workers were no faster); the first estimate of
  1.5–2.5 hours was about half the real time. The Stage 3 run went the
  other way: estimated at 2.5 hours from the label run's time per
  evaluation, it took 67 minutes. Base an estimate on the tool's own
  `--quick` task times, scaled by draws, tasks and workers (its quick run's
  16.5 s per task and draw predicted about 1 hour).
- **When the user says "it's stuck", check the facts first** (read-only,
  PowerShell):
  - the log's last write time;
  - each worker's CPU over 10 seconds (`Get-Process python`);
  - sleep events (`Get-WinEvent`, System log, IDs 42, 107, 506 and 507);
  - the free memory.

  Workers busy with no new log line for 15 minutes or more, or idle workers
  while tasks remain, means a stall: tell the user to stop the run and
  resume it. Python flushes its log at exit, so a stopped run's log is
  complete; a missing line is not just buffering.

## Git and pull requests

- **Branches.** One branch and one PR per stage, into `main`; the user
  squash-merges. After a squash merge, move the follow-up branch with
  `git rebase --onto origin/main <merged-branch> <follow-up-branch>`.
- **Push and fetch.** This machine cannot push: there is no SSH key, no `gh`
  and no stored login.
  - Fetching works over HTTPS because the repository is public:
    `git -c url."https://github.com/".insteadOf="git@github.com:" fetch origin`.
  - The user pushes (`git push -u origin <branch>`) and opens the PR. Give them
    the exact commands.
- **Never change git config.** Commit with the identity of the existing
  commits, passed per command (PowerShell):

  ```powershell
  $n = git log -1 --format=%an; $e = git log -1 --format=%ae
  git -c user.name="$n" -c user.email="$e" commit -F msg.txt
  ```

- **Attribution.** End commit messages and PR bodies with the attribution lines
  the session specifies.
- **Never commit:**
  - `data/`;
  - the third-party PDFs in `docs/design_doc/`;
  - the user's own untracked notes there: `ML_EQUALIZER_PHASES.md` and
    `ML-CTLE-selection-expert-opinion-and-next-steps.md`.
    (`ML_EQUALIZER_ALGORITHM_AND_MODEL.md` is tracked since Stage 2, at the
    user's request; keep it updated like the other docs.)

## Status snapshot (2027-01-01)

**Merged.** Stage 1a (PR #6), then the Stage 1a analysis tool and the range
probe (PR #7), then Stage 1b with its analysis, doc rewrites and README
figure (PR #8, squash 97eaf37), then Stage 2 with its runs and checkpoints
(PR #9, squash 431620d), then Stage 3 (PR #10, squash f2e2bb1).

**Stage 3 done.** The user's run
(`data/ml_equalizer/v2-stage3-fast`, 416 tasks, 67 minutes) **failed the
gate**, recorded as pre-registered; the evaluator is not changed:

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| `top5` added regret (gate ≤ 0.05 dB) | 0.029 | 0.025 | 0.026 | 0.029 |
| `search` added regret | 0.069 | 0.071 | 0.081 | 0.059 |
| Physics top 1 / fast search / long search, mean regret (dB) | 0.024 / 0.120 / 0.050 | 0.037 / 0.084 / 0.014 | 0.035 / 0.085 / 0.005 | 0.060 / 0.189 / 0.130 |

- One fast try (8,000 measured symbols) has 0.12–0.14 dB of error near the
  best candidates (0.20–0.28 dB in `stress-drift`); the search's pick among
  about 114 tries costs 0.06–0.07 dB. Physics uses about 65× fewer symbols
  than the fast search (about 41× with one fast check).
- Fast checks do not improve the physics pick (slightly worse for P1–P3),
  so K = 1 is recommended. NLMS for P4 reads 1.7 dB low; LS stays.
- The user's wording rules: never single out one family's number chosen
  after seeing the data (the gate is per profile over all 80 scenarios).

**Stage 5 ML gate done: every profile closed, stop ML** (plan §9.2). On
branch `v2-stage5-ml-gate`, rebased on main after PR #10: pre-registration
3bb4a61, code e8cc8e9, then the results with the README rework. The user's
runs: the probe (`data/ml_equalizer/v2-baud-rate-probe`, 24 links, 21 min;
no change to the frozen settings) and the gate
(`data/ml_equalizer/v2-stage5-ml-gate`, 80 tasks, 67 min):

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| `baud-rate` mean regret (gate: ML open at ≥ 0.1 dB) | 0.028 | 0.047 | 0.048 | 0.083 |
| 95% interval | 0.018–0.038 | 0.033–0.061 | 0.033–0.062 | 0.059–0.108 |
| Paired gap to `four-setting` | 0.004 | 0.010 | 0.013 | 0.023 |
| `a-only` | 0.269 | 0.292 | 0.381 | 0.106 |

- No invalid choice; `four-setting` matched Stage 2 in 320 of 320.
- The aliasing claim (no aliasing without A/2) is corrected with dated
  notes in plan §1, §5.2, §5.5, algorithm §6.4, the proposal and
  `docs/RESULTS.md`.
- Next: the fallback (Stage 6), the fresh holdout (Stage 7), and the P4
  longer-acquisition step (P4 misses the §8 bar with either design; to be
  pre-registered).

- Designs: `baud-rate` (decides, 17,592 symbols), `baud-rate-13200`,
  `a-only` (weak baseline), `four-setting` (must match the Stage 2 run).
- Prior: 64 links, seed 9100 (`prior-01`..`prior-64`, seeds 9101–9164).
  On 16 links λ was 547 (mm) and 574 (bb); the user's rough probe used 1.
- Probe-link finding (development, outside the 80): the joint fit's lock
  offsets miss by 1–2 lock steps on some links, which makes its half-UI
  error 5–10× that at the true offsets. The data term, not the offset
  prior, prefers those offsets (by 13–119 cost units, against an
  offset-prior term of 0.1–9), so a wider prior would not help. The probe
  run measures what this costs in regret.
- The user's rough probe `src/serdes_sim/baud_rate_joint_probe.py` stays
  untracked (it runs at import); never commit it.

**Results so far** (mean oracle headroom over `ctle-S0-L2-M2-H2`):

| Run | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| Stage 1a, 625 candidates | 2.98 | 1.67 | 1.08 | 2.41 |
| Stage 1b `extended`, 125 / 625 / 1,715 candidates | 1.73 / 2.47 / 2.74 | 0.85 / 1.30 / 1.41 | 0.63 / 0.85 / 0.94 | 0.67 / 1.83 / 1.93 |

- **Range probe: widen.** Codes −1 and −2 below every stage gave P1 0.35 dB
  and P4 0.10 dB on average. User decision: all three stages at codes −2..4
  (5 × 7³ = 1,715 candidates), shelf unchanged.
- **Stage 1b** (benchmark `ml-equalizer-3stage-sim-v2b`): the user's run is
  in `data/ml_equalizer/v2-stage1b-diagnostic` and is analyzed.
- **Stage 2** runs: `data/ml_equalizer/v2-stage2-labels` and
  `data/ml_equalizer/v2-stage2-selector`, analyzed (algorithm note §8.4).

**Stage 2 findings** (four-setting design, 80 validation scenarios per
profile):

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| Physics, mean regret (gate ≤ 0.1 dB) | 0.024 | 0.037 | 0.035 | 0.060 |
| Physics, best of its top 5 | 0.009 | 0.019 | 0.020 | 0.030 |
| Coarse-to-fine (about 110 measurements, about 11M symbols) | 0.050 | 0.012 | 0.004 | 0.124 |

- 17,600 acquisition symbols, about 600× fewer than the long coarse-to-fine
  search (100,000 symbols per try; Stage 3 measures the fast search). Physics
  beats it for P4 (5 against 22 scenarios above 0.2 dB) and for P1.
- The oracle's regret is below 0.003 dB: the error is in the estimates,
  chiefly the noise split (strong σ_HF is taken for input noise; P4 at 28 dB
  with high noise moves input noise into TX noise). Without setting C the
  regret grows 1.4–2×.
- `stress` (fixed-phase aggressors, not gated): P1–P3 0.30–0.41 dB, P4
  0.08 dB.
- Run times on the user's laptop (6 workers): labels 225 min, selector
  40 min, both without a stop (recipe: "Long runs" in the commands doc).

**Stage 1b findings:**

- The gate passed for all profiles. The `base` family reproduced Stage 1a
  exactly; no candidate was invalid or unlocked.
- **Fixed-phase crosstalk artifact.** In `base` and `stress`, P1–P3 at 12 dB
  with crosstalk, the best candidate locks 0.16–0.27 UI early, where the
  fixed-phase aggressor is quiet. That choice loses 2.4–2.7 dB once the
  aggressor clock drifts. P4 (bang-bang) is immune; the `extended` family
  (drifting aggressors) is clean.
- **Baselines** (`extended`, mean regret): one fixed CTLE, leave one out,
  0.47–1.16 dB; one CTLE per loss level, leave one out, 0.07–0.41 dB;
  coarse-to-fine 0.00–0.13 dB. Coarse-to-fine misses the plan's §8 bar for
  P4 in every family (a third of the scenarios above 0.2 dB).
- Catalog edges add at most 0.35 dB, so 1,715 candidates are enough. Shelf
  code 0 is never best.
- The CTLE choice decides pass or fail at 11 dB in 0–5 of 24 scenarios per
  profile and family.

**Stage 2 design** (`v2-physics-selector-v1`, settled by scratch probes):

- Four reference settings, A = `ctle-S0-L2-M2-H2`, A/2 (half a UI later),
  B = `ctle-S0-L2-M2-H-2`, C = `ctle-S0-L-2-M-2-H2`, in four interleaved
  rounds of 100 + 1,000 symbols (17,600 in all). Interleaving is needed
  because drifting aggressors make separate bursts see different phases.
- Flat crosstalk shape; NNLS noise split on lags 0–3. P4's remaining error
  (mean about 0.06–0.07 dB against the oracle in probes) is a split bias, not
  noise: longer acquisitions do not remove it.
- The 1,715-candidate noise model takes about 70 s per process to build
  (cached); tests use a 54-candidate subset.
- Gate: the four-setting design's mean regret ≤ 0.1 dB per profile on the
  `extended`, `continuous` and `stress-drift` families, with no invalid choice.
  `base` and `stress` are reported with the fixed-phase caveat.
- Both runs are done (see "Stage 2 findings" above).
