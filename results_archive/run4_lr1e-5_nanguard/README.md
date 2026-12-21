# Run 4: learning-rate tuning, lr 1e-5, MedQA, QF=100, seed 42

**INVALID: the NaN-guard bug.** The NaN guard fired in 24 of 30 logged
updates. For the 28 forget answers whose only answer-content token is the
box letter, the fallback left no token for the KL, and the code's mean over
nothing was NaN. The guard then swapped in the full-vocabulary entropy, so
the forget loss was not the documented design. The cause and the fix are
in [docs/decisions.md, "Decisions of 2026-12-21"](../../docs/decisions.md#decisions-of-2026-12-21-the-nan-guard-bug-found-in-run-4).
The run entry is in [docs/experiments.md](../../docs/experiments.md#run-4).
Its numbers are not used to judge the learning rate.

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {}` (lr 1e-5); `SMOKE_TEST = False`, `LR_TUNING = True`, `STOP_AFTER_HOURS = 4` |
| Commit | The notebook cloned `main`, then `e8e4e75` (PR #1's merge); tag `run4-lr1e-5-nanguard` marks the commit that archives it. `git_commit` in `original/meta.json`: UNKNOWN, please confirm |
| Kaggle | GPU T4 x2; version "v1 real lr 1e-5 part 1" (copy with outputs: `notebooks/kaggle_runs/03_medqa_run4_lr1e-5_v1.ipynb`); notebook slug UNKNOWN, please fill |
| Dates | Finished before 2026-12-21 06:32 (+05:30), when the notebook was downloaded; start UNKNOWN, please fill |
| Resumed from | `RESUME_FROM = ["/kaggle/input/notebooks/ahmedshaa/arm-a"]`: 750 pool + 200 test + 200 gen answers restored |
| Eval folder | `medqa_fa473efff7` |
| Training run | `medqa_2d5807ba59` (forget-loss version 1): halted at update 40 (over-damage); chosen update 20 |

## Contents
- `key_lines.txt`: the log lines that matter, verbatim (from the user's
  copy of the Kaggle log and the notebook's outputs).
- The results folder (`medqa_fa473efff7/`, with `thesis/training/lr1e-05_medqa_2d5807ba59/`)
  is not downloaded yet: UNKNOWN, please fill. The next Kaggle version
  carries it in `thesis_export.zip`.
