# Run 8: learning-rate tuning, lr 1e-5, forget target = the answer's mentions (D18), MedQA, QF=100, seed 42

**Valid; not selective.** The first run with forget-loss version 3: the
forget loss covers every mention of the answer in the forget answer, in the
reasoning and after `</think>`
([D18](../../docs/decisions.md#d18-forget-target-the-answers-mentions-in-the-reasoning-and-in-the-answer)).
Forget and dev got worse together, for the letters and for the option words
alike, and the run halted at update 30 on over-damage. The run entry is in
[docs/experiments.md](../../docs/experiments.md#run-8-lr-1e-5-forget-target-the-answers-mentions).

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {}` (learning rate 1e-5); `SMOKE_TEST = False`, `LR_TUNING = True`; `STOP_AFTER_HOURS` 11.25 |
| Commit | `8001145` (PR #3's merge; its tree equals `d3bd7ce`), `main` when the run started. Deduced, not printed: forget-loss version 3 and the letters/words measures exist only since `d3bd7ce`, and `main` has not moved since. Tag `run8-lr1e-5-mentions` marks the commit that archives it |
| Kaggle | GPU T4 x2; version "v5 lr 1e-5 mentions" (slug `v5-lr-1e-5-mentions`; copy with outputs: `notebooks/kaggle_runs/03_medqa_run8_lr1e-5_mentions_v5.ipynb`) |
| Dates | Finished before 2026-12-23 22:17 (+05:30), when the log was downloaded; 1.65 h of Kaggle time |
| Resumed from | `/kaggle/input/notebooks/ahmedshaa/v4-lr-5e-5` (Run 7's output) |
| Eval folder | `medqa_fa473efff7` |
| Training run | `medqa_8fab7b1957`: halted at update 30 (over-damage); chosen update 10; `NaN guard` 0 at all 30 updates |

## Contents
- `key_lines.txt`: the log lines that matter, verbatim.
- `logs/kaggle_v5.log`: the full Kaggle log.
- `medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/`: the dev
  curve (`dev_curve.csv`, and `dev_curve.png/pdf`, whose second panel
  shows letters vs option words), the choice, the per-update losses,
  `settings.json` (`forget_loss_version` 3) and the training figure.
- `medqa_fa473efff7/thesis/lr_comparison.*`: only this run (the comparison
  leaves out the version-2 runs, D13).
- The sampling tables are the same as Run 5's (only line endings differ),
  so they are not copied again.
