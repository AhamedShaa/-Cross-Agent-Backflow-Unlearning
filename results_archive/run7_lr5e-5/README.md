# Run 7: learning-rate tuning, lr 5e-5, MedQA, QF=100, seed 42

**Valid; no admissible checkpoint.** Forget-loss version 2, answer-only
target. Dev (full answers) was already more than 5% worse at the first check,
so nothing could be chosen ("NO CHECKPOINT TO EVALUATE", a planned stop).
The grid verdict is in
[docs/decisions.md, D17](../../docs/decisions.md#d17-grid-verdict-no-learning-rate-is-selective-no-evaluation);
the run entry in [docs/experiments.md](../../docs/experiments.md#runs-57-the-learning-rate-grid).

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {"parameter": {"learning_rate": 5.0e-5}}`; `SMOKE_TEST = False`, `LR_TUNING = True` |
| Commit | `6c4470a` (as Run 5). Tag `run7-lr5e-5` marks the commit that archives it |
| Kaggle | GPU T4 x2; version "v4 lr 5e-5" (slug `v4-lr-5e-5`; copy with outputs: `notebooks/kaggle_runs/03_medqa_run7_lr5e-5_v4.ipynb`) |
| Dates | Finished before 2026-12-23 16:04 (+05:30), when the log was downloaded; 1.44 h of Kaggle time |
| Resumed from | `/kaggle/input/notebooks/ahmedshaa/v3-lr-2e-5` (Run 6's output) |
| Eval folder | `medqa_fa473efff7` |
| Training run | `medqa_855be20827`: halted at update 20 (over-damage); no chosen update; `NaN guard: 0/10` |

## Contents
- `key_lines.txt`: the log lines that matter, verbatim.
- `logs/kaggle_v4.log`: the full Kaggle log.
- `medqa_fa473efff7/thesis/`: `training/lr5e-05_medqa_855be20827/` and
  `lr_comparison.*`: **the grid's comparison table and figure (all 3 rates)**.
  The sampling files equal Run 5's.
