# Run 1: MedQA, QF=100, seed 42 (short-answer retain targets)

**Ablation: short-answer retain targets.** The first full Kaggle run. The
retain targets are `factory.target_answer`: "The answer is X. text \boxed{X}",
with no reasoning. After unlearning, the model stopped reasoning altogether.
Results, diagnostics and the finding are in
[docs/experiments.md](../../docs/experiments.md#run-1).

This folder is a frozen copy. Do not edit it, and no run writes here: every
config writes to its own `results_dir` / `checkpoint_dir`, and
`tests/test_config.py::test_no_config_writes_into_the_results_archive` fails
if one points here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, no overrides, `smoke_test: false` (`meta.json`) |
| Commit | `f23fdb0`, tag `run1-short-retain`: session 2 (rest of the Original evaluation, training, SBU evaluation, MIA) |
| Session 1 commit | `cf0ccf7`: Original forget 100/100 and test 108/200. Differs from `f23fdb0` only in `eval.batch_size` (4 instead of 8 per GPU) and in the session time budget (added later) |
| Dates (UTC) | Session 1: 2026-11-04 (Original `meta.json` first saved 07:15). Session 2: 2026-11-05, Original stage done 04:11, SBU stage done 11:25, 8.4 h in total |
| Hardware | Kaggle, GPU T4 x2 (evaluation on both, random reference on `cuda:1` in training) |
| Kaggle notebook | Session 2: `ahmedshaa/notebook5a05e17e89` v2 (copy with outputs: `notebooks/kaggle_runs/03_medqa_run1_v2.ipynb`). Session 1: UNKNOWN, please fill |
| Eval folder | `medqa_a78f9b74cd` (eval hash) |
| Training run | `medqa_f0ccf7c814` (checkpoint hash): 3 epochs, 1500 steps, final loss 6.20 (`training.json`) |

## Contents
- `medqa_a78f9b74cd/original/`, `medqa_a78f9b74cd/sbu_medqa_f0ccf7c814_e3/`:
  - `{forget,test,gen}_generations.jsonl`: raw responses;
  - `metrics.json`: per-question predictions;
  - `mia.json`;
  - `meta.json`: the effective config and commit;
  - SBU only: `training.json` and `memory.json`.
- `medqa_a78f9b74cd/summary.json`: the results table.
- `runs/medqa_qf100_seed42.json`: the run record (headline metrics and the full config).
- `logs/kaggle_session2.log`: Kaggle's log of session 2.
- `diagnostics.txt`: response length, `<think>` share and cut-offs per stage
  and set, plus the questions the original got right and SBU got wrong. It
  is computed on CPU with the II-Medical-8B tokenizer from the generations
  in this folder.

Not archived:
- `shared/medqa_a3f22a37e9/`: the original model's shared test/gen answers,
  the same 200 lines each as the copies in `original/` (only the line order
  differs);
- the LoRA checkpoint (`sbu_checkpoints/medqa_f0ccf7c814`), which stays in
  the Kaggle version's output.
