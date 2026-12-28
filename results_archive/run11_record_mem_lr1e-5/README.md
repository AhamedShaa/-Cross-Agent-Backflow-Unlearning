# Run 11: learning-rate tuning, lr 1e-5, reading B (the stored memory text) with the agent's memories (D24, D25), MedQA, QF=100, seed 42

**Valid; not selective.** The forget loss is Eq. 3's KL on the forget item's
stored memory text ("Question: ... Answer: <correct option text>"), as
written: plain text, the KL on all of it
([D24](../../docs/decisions.md#d24-the-papers-literal-forget-input-the-kl-on-the-forget-query),
[D25](../../docs/decisions.md#d25-mirror-sbus-agent-memory-in-training-and-in-evaluation),
[D30](../../docs/decisions.md#d30-readings-a-and-b-without-the-fallback-two-views-of-forgotten)). The memory text has no option letter, so the
entropy fallback cannot fire (0/0 at every update).

The KL fell 91% (26.7 → 2.4), but the forget answers did not change:
- box confidence 0.999 throughout;
- zero-shot forget accuracy 63 → 64 (one question of 100, upward);
- dev lost 12 of 1,272 questions by update 125 (0.6486 → 0.6392).

D26's rule found no checkpoint ("the forget accuracy never fell above the
utility floor"), so the notebook made its planned stop.

The run entry is in
[docs/experiments.md](../../docs/experiments.md#run-11-reading-b-the-stored-memory-with-memories-lr-1e-5).

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {"memory": {"in_prompt": True}, "parameter": {"forget_input": "record", "learning_rate": 1.0e-5, "max_length": 6912}}`; `SMOKE_TEST = False`, `LR_TUNING = True`; `STOP_AFTER_HOURS` 11.25 |
| Commit | `1a08830` (PR #11's merge), `main` when the run started. Deduced, not printed: the log shows the D32 views (lines 262–328), which exist only from `79fc343` on, and `main` has not moved since `1a08830`. Tag `run11-record-mem-lr1e-5` marks the commit that archives it |
| Kaggle | GPU T4 x2; version "v11 a mem lr1e-5" (the slug says "a"; the run is reading B). Copy with outputs: `notebooks/kaggle_runs/03_medqa_run11_record_mem_lr1e-5_v11.ipynb` |
| Dates | Finished before 2026-12-28 07:08 (+05:30), when the log was downloaded; 6.56 h of Kaggle time (23,633 s) |
| Resumed from | `/kaggle/input/notebooks/ahmedshaa/v10-a-mem-lr1e-5`: Run 10's output (850 pool, 200 test, 200 gen answers; the embedding cache, 3,200 vectors; `retrieval_*.json`), as D31 requires |
| Eval folder | `medqa_c66b880070` (the same as Run 10's: the forget input is a training setting) |
| Training run | `medqa_cbdd6d68dd`: all 125 updates, no halt; no checkpoint met the rule (update 25 is listed, rule met: False); fallback 0/0 and NaN guard 0 at every update |

## Contents
- `key_lines.txt`: the log lines that matter, verbatim (including the D32 views: one stored memory, the first forget question's 5 memories full and clean, the training texts with the loss tokens marked).
- `logs/kaggle_v11.log`: the full Kaggle log.
- `medqa_c66b880070/thesis/training/lr1e-05_medqa_cbdd6d68dd/`:
  - the dev curve (`dev_curve.csv`, `dev_curve.png/pdf`: zero-shot accuracy with ZeroThink, and the answers' log-likelihood);
  - the choice (`choice.csv`: every check within the floor, none below the original forget accuracy) and the per-update losses;
  - `settings.json` (`forget_input` "record", `variant` "record_mem");
  - the training figure.
- `medqa_c66b880070/thesis/lr_comparison_record_mem.*`: only this run.
- `medqa_c66b880070/thesis/results/memory_contexts.csv`: the memory check (full 100 own memories, 314 prompts with a forget memory; clean 0 and 0). The same as Run 10's (compared without line endings).
- `medqa_c66b880070/thesis/results/what_the_model_sees.html`: the D32 page (the forget text with its 58 KL tokens marked, a retain text with its 3,383 CE tokens, the evaluation prompt).
- Not copied, because they are the same as an archived copy:
  - `retrieval_full.json`, `retrieval_clean.json` (in the results zip): byte-identical to [Run 10's](../run10_query_mem_lr1e-5/medqa_c66b880070/), the contexts this run trained on;
  - the sampling tables: the same as Run 5's (the CSVs compared without line endings; the PNGs byte-identical).
