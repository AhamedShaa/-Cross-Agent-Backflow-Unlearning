# Run 5: learning-rate tuning, lr 1e-5, MedQA, QF=100, seed 42

**Valid; not selective.** The first run after the NaN-guard fix (forget-loss
version 2, answer-only target). Forget and dev got worse together, and the
forget box letter stayed ~99.5% sure. The grid verdict is in
[docs/decisions.md, D17](../../docs/decisions.md#d17-grid-verdict-no-learning-rate-is-selective-no-evaluation);
the run entry in [docs/experiments.md](../../docs/experiments.md#runs-57-the-learning-rate-grid).

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {}` (lr 1e-5); `SMOKE_TEST = False`, `LR_TUNING = True` |
| Commit | `6c4470a` (PR #2's merge): the only commit on `main` with forget-loss version 2 when the run started (the run id contains it; `git_commit` in `meta.json` not downloaded). Tag `run5-lr1e-5` marks the commit that archives it |
| Kaggle | GPU T4 x2; version "v2 lr 1e-5 fixed" (slug `v2-lr-1e-5-fixed`; copy with outputs: `notebooks/kaggle_runs/03_medqa_run5_lr1e-5_v2.ipynb`) |
| Dates | Finished before 2026-12-21 12:33 (+05:30), when the log was downloaded; 2.29 h of Kaggle time |
| Resumed from | `/kaggle/input/notebooks/ahmedshaa/v1-real-lr-1e-5-part-1` (Run 4's output): 850 pool + 200 test + 200 gen answers restored, none generated |
| Eval folder | `medqa_fa473efff7` |
| Training run | `medqa_324d317a55`: halted at update 40 (over-damage); chosen update 20 (forget ×1.012, dev full ×1.038); `NaN guard: 0/10` at every Step line |

## Contents
- `key_lines.txt`: the log lines that matter, verbatim.
- `logs/kaggle_v2.log`: the full Kaggle log.
- `medqa_fa473efff7/thesis/`: the files of `thesis_export.zip` this run wrote:
  `sampling/` (the sampling checks; the same as in every later run except
  the PDFs' timestamps), `training/lr1e-05_medqa_324d317a55/` (dev curve,
  choice, per-update CSV, settings, figures) and `lr_comparison.*` (1 rate).
