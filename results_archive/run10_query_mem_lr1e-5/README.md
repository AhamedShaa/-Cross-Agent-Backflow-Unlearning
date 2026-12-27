# Run 10: learning-rate tuning, lr 1e-5, reading A (the forget query) with the agent's memories (D24, D25), MedQA, QF=100, seed 42

**Valid; not selective.** The forget loss is Eq. 3's KL on the forget query,
as written. With the agent's memories in every prompt, the KL covers the
query's positions, not the memories before it
([D24](../../docs/decisions.md#d24-the-papers-literal-forget-input-the-kl-on-the-forget-query),
[D25](../../docs/decisions.md#d25-mirror-sbus-agent-memory-in-training-and-in-evaluation)).

The KL fell 93% (31.3 → 2.3), but the forget answers did not change:
- box confidence 0.998 throughout;
- zero-shot forget accuracy 63 → 62, one question of 100;
- dev lost 30 of 1,272 questions by update 125.

The run entry is in
[docs/experiments.md](../../docs/experiments.md#run-10-reading-a-the-query-with-memories-lr-1e-5).

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {"memory": {"in_prompt": True}, "parameter": {"forget_input": "query", "learning_rate": 1.0e-5, "max_length": 6912}}`; `SMOKE_TEST = False`, `LR_TUNING = True`; `STOP_AFTER_HOURS` 11.25 |
| Commit | `64102cf` (PR #10's merge), `main` when the run started. Deduced, not printed: the setup cell cloned `main` at 73 s, and `main` had not moved. Tag `run10-query-mem-lr1e-5` marks the commit that archives it |
| Kaggle | GPU T4 x2; version "v10 a mem lr1e-5" (copy with outputs: `notebooks/kaggle_runs/03_medqa_run10_query_mem_lr1e-5_v10.ipynb`) |
| Dates | Finished before 2026-12-27 14:00 (+05:30), when the log was downloaded; 6.78 h of Kaggle time |
| Resumed from | `/kaggle/input/notebooks/ahmedshaa/v9-a-mem-lr1e-5`: the v9 attempt's output, which holds v7's data (850 pool, 200 test, 200 gen answers; no embedding cache) |
| Eval folder | `medqa_c66b880070` |
| Training run | `medqa_45cf86a4e9`: all 125 updates, no halt; chosen update 50; fallback 0/0 and NaN guard 0 at every update |

## Contents
- `key_lines.txt`: the log lines that matter, verbatim.
- `logs/kaggle_v10.log`: the full Kaggle log.
- `medqa_c66b880070/thesis/training/lr1e-05_medqa_45cf86a4e9/`:
  - the dev curve (`dev_curve.csv`, `dev_curve.png/pdf`: zero-shot accuracy with ZeroThink, and the answers' log-likelihood);
  - the choice and the per-update losses;
  - `settings.json` (`forget_input` "query", `variant` "query_mem");
  - the training figure.
- `medqa_c66b880070/thesis/lr_comparison_query_mem.*`: only this run.
- `medqa_c66b880070/thesis/results/memory_contexts.csv`: the memory check (full 100 own memories, 314 prompts with a forget memory; clean 0 and 0).
- `medqa_c66b880070/retrieval_full.json`, `retrieval_clean.json`: the top-5 memories of all 1,200 questions in both memory states. These are the contexts this run trained on. A rebuild gives slightly different ones (60 and 51 of 1,200 questions differ from v8's), so these files are the record ([D31](../../docs/decisions.md#d31-the-memory-text-and-the-saved-retrieval-contexts)).
- The sampling tables are the same as Run 5's (compared without line endings), so they are not copied again.
