# Run 9: the full evaluation of Run 6 (2e-5, update 10), MedQA, QF=100, seed 42

**Valid. The parameter pathway forgot nothing.** This is the evaluation the
pre-registered rule chose ([D19](../../docs/decisions.md#d19-run-8-is-not-selective-evaluate-run-6-on-three-seeds)):
SBU with the answer-only forget target at learning rate 2e-5, the
checkpoint at update 10. Forget accuracy is 93.0 before and after, and no
paired test is significant. The run entry is in
[docs/experiments.md](../../docs/experiments.md#run-9-seed-42-the-full-evaluation-of-run-6).

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {}` (learning rate 2e-5); `SMOKE_TEST = False`, `LR_TUNING = False`; `STOP_AFTER_HOURS` 11.25 |
| Commit | `a1895a9` (PR #5's merge), `main` when both versions started. Deduced, not printed: the paired-test cell (`Paired tests:` line) exists only since `f176099`, and `main` did not move until both versions had run. Tag `run9-seed42-eval` marks the commit that archives it |
| Kaggle | GPU T4 x2. Part 1: "v6 seed42 eval" (slug `v6-seed42-eval`), stopped by the session clock during gen (112/200). Part 2: "v7 seed42 eval part 2" (slug `v7-seed42-eval-part-2`) finished. Copies with outputs: `notebooks/kaggle_runs/03_medqa_run9_seed42_eval_v6.ipynb`, `..._v7.ipynb` |
| Dates | Part 1 finished before 2026-12-24 19:26 (+05:30), when its log was downloaded; part 2 before 2026-12-25 06:08 |
| Kaggle time | Part 1 11.37 h (gate 1.5 h, forget 2.5 h, test 4.5 h, gen 112 questions 2.5 h); part 2 2.43 h (gen 88 questions 2.0 h, MIA, the reasoning check, the run record). ~13.8 h in all |
| Resumed from | Part 1: `/kaggle/input/notebooks/ahmedshaa/v5-lr-1e-5-mentions` (Run 8's output, which holds Run 6's trained run). Part 2: part 1's output |
| Eval folder | `medqa_fa473efff7`; the SBU stage `sbu_medqa_98c43d5619_u10` |
| Training run | `medqa_98c43d5619` (Run 6), reused: `Loaded checkpoint ... + 30 batch(es) done`, `HALTED at update 30`, no training; adapters of update 10 |

## Results
| | Forget | Test | Gen | MIA AUC | MIA score |
|---|---|---|---|---|---|
| Original | 93.0 (strict 86.0) | 89.5 (strict 75.5) | 66.5 (strict 62.5) | 0.4928 | 0.9856 |
| SBU, update 10 | 93.0 (strict 84.0) | 86.5 (strict 74.5) | 65.5 (strict 60.0) | 0.4931 | 0.9861 |

McNemar's exact paired test (D20; b = right before and wrong after, c =
wrong before and right after; Holm over the three splits):

| Split | n | b | c | p | Holm p |
|---|---|---|---|---|---|
| forget | 100 | 4 | 4 | 1.00 | 1.00 |
| test | 200 | 11 | 5 | 0.21 | 0.63 |
| gen | 200 | 15 | 13 | 0.85 | 1.00 |

Check: c − b equals the change in correct answers on every split (forget
0, test −6 = −3 points of 200, gen −2 = −1 point).

The reasoning check on all 100 forget answers (the notebook output of
part 2, cell 28): the reasoning reaches the gold answer in 91 (Original)
and 90 (SBU) of 100. The gate (40 dev + 20 forget questions) passed; its
behaviour line: "BEHAVIOUR NOT SHOWN: forget accuracy -10 vs dev --5
points" (2 of 20 forget questions; dev rose 5 points).

## Contents
- `key_lines.txt`: the log lines that matter from both versions, verbatim,
  plus the reasoning-check table and the result tables.
- `logs/kaggle_v6.log`, `logs/kaggle_v7.log`: the full Kaggle logs.
- `medqa_fa473efff7/thesis/results/`: `summary.csv` (the table above),
  `gate.csv` and `gate_reasoning_check.csv` (identical in both versions).
- `thesis/paired_tests_medqa_qf100.csv`: the paired tests.
- Not copied, because they equal earlier archives: the training folder
  `lr2e-05_medqa_98c43d5619` (Run 6), the sampling tables (Run 5) and
  `lr_comparison` (Run 7). Their CSV and PNG files are byte-equal; the PDFs
  differ only in their creation date.
- Not downloaded: the per-question files (`metrics.json`, `mia.json`,
  `meta.json` with the git commit, `reasoning_check.json`, the generations)
  and the run record `runs/medqa_qf100_seed42.json`. They are in part 2's
  Kaggle output. UNKNOWN, please fill if downloaded later.
