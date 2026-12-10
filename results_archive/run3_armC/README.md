# Run 3: pilot arm C (answer-content KL), MedQA, QF=100, seed 42

**Three-arm pilot, arm C: FAIL.** The forget KL covered only the answer
content after `</think>` (the box letter, the chosen option's text and
"(X)"). After 60 updates:
- dev perplexity on the full answers was +38% (limit +5%);
- the dev box rate fell 37.5 points;
- the forgetting was box-only: the reasoning still reaches the gold
  answer.

Results, the dev curve and the finding are in
[docs/experiments.md](../../docs/experiments.md#run-3-pilot-arm-c-answer-content).

This folder is a frozen copy. Do not edit it, and no run writes here: every
config writes to its own `results_dir` / `checkpoint_dir`, and
`tests/test_config.py::test_no_config_writes_into_the_results_archive` fails
if one points here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, no overrides, `smoke_test: false`; notebook flags `ARM = "C"`, `PILOT = 60` (`max_updates` 60, `checkpoint_every` 10; `original/meta.json`) |
| Commit | `47b6241`, tag `run3-armC-pilot` |
| Kaggle notebook | `notebook9a460afb6f` v3 (copy with outputs: `notebooks/kaggle_runs/03_medqa_run3_armC_v3.ipynb`) |
| Dates | The user's record: 12.09.2026. `original/meta.json` was saved at 2026-12-08 14:14 UTC, 805 s into the session, so the session ran from about 14:00 to 18:15 UTC on 2026-12-08. UNKNOWN, please confirm which is right |
| Hardware | Kaggle, GPU T4 x2 (evaluation on both, random reference on `cuda:1` in training) |
| Resumed from | `RESUME_FROM = ["/kaggle/input/notebooks/ahmedshaa/notebookaf7cf70a1e"]` (Run 2's output): 750 pool answers and 200 + 200 shared test/gen answers restored; nothing regenerated |
| Eval folder | `medqa_07f055677a` (the same as Run 2) |
| Training run | `medqa_edfefbd344` (checkpoint hash; `run.json`): 60 updates, final loss (mean of the last 10) 2.25 |
| Time | 4.24 h: setup and the Original stage (all reused) ~24 min; 60 updates with 7 dev points 2.21 h; the gate (60 answers) 1.60 h, ~96 s per answer |

## Contents
- `medqa_07f055677a/summary.json`: the results table. Only the Original
  row: the pilot stops before the SBU evaluation. It scores Run 2's
  restored answers.
- `medqa_07f055677a/original/meta.json`: the effective config, the commit
  and the package versions.
- `medqa_07f055677a/sbu_medqa_edfefbd344_u60/`:
  - `dev_curve.json`: the dev curve, the checkpoint choice and the pilot
    decision;
  - `gate.json`: the gate rows, the reasoning check and behaviour;
  - `gate_generations.jsonl`: the 60 gate answers (40 dev + 20 forget,
    raw);
  - `training.json`, `memory.json`.
- `sbu_checkpoints/medqa_edfefbd344/`: `dev_curve.json` (the same curve,
  as the trainer saved it) and `run.json`.
- `logs/kaggle_v3.log`: Kaggle's log of the version.
- `key_lines.txt`: the restore, dev-curve, training, PILOT DECISION,
  BEHAVIOUR and GATE lines quoted verbatim from the log, and the gate
  tables from the notebook's outputs.

The JSON files were copied by hand from the Kaggle output viewer. Each one
parses, and the two `dev_curve.json` copies are identical.

Not archived:
- the LoRA adapters (`update_0000` … `update_0060`, `last/`), which stay
  in the Kaggle version's output;
- the pool and the shared answers, which are Run 2's, unchanged.
