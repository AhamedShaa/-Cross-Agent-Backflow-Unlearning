# Run 6: learning-rate tuning, lr 2e-5, MedQA, QF=100, seed 42

**Valid; not selective.** Forget-loss version 2, answer-only target. Forget
and dev got worse together, faster than at 1e-5. The grid verdict is in
[docs/decisions.md, D17](../../docs/decisions.md#d17-grid-verdict-no-learning-rate-is-selective-no-evaluation);
the run entry in [docs/experiments.md](../../docs/experiments.md#runs-57-the-learning-rate-grid).

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {"parameter": {"learning_rate": 2.0e-5}}`; `SMOKE_TEST = False`, `LR_TUNING = True` |
| Commit | `6c4470a` (as Run 5). Tag `run6-lr2e-5` marks the commit that archives it |
| Kaggle | GPU T4 x2; version "v3 lr 2e-5" (slug `v3-lr-2e-5`; copy with outputs: `notebooks/kaggle_runs/03_medqa_run6_lr2e-5_v3.ipynb`) |
| Dates | Finished before 2026-12-21 15:53 (+05:30), when the log was downloaded; 1.66 h of Kaggle time |
| Resumed from | `/kaggle/input/notebooks/ahmedshaa/v2-lr-1e-5-fixed` (Run 5's output) |
| Eval folder | `medqa_fa473efff7` |
| Training run | `medqa_98c43d5619`: halted at update 30 (over-damage); chosen update 10 (forget ×1.012, dev full ×1.042); `NaN guard: 0/10` |

**The repeat version** (`logs/kaggle_repeat_wrong-override.log`, downloaded
2026-12-22 05:15): meant to be 5e-5, but its `OVERRIDES` line still said
2e-5 (only the commented example above it said 5e-5). It found this run
halted, did not train it again, and stopped after 17 min. No new run; the
user deleted that version on Kaggle.

## Contents
- `key_lines.txt`: the log lines that matter, verbatim (and the repeat's).
- `logs/kaggle_v3.log`, `logs/kaggle_repeat_wrong-override.log`: the full Kaggle logs.
- `medqa_fa473efff7/thesis/`: `training/lr2e-05_medqa_98c43d5619/` and
  `lr_comparison.*` (2 rates). The sampling files equal Run 5's.
