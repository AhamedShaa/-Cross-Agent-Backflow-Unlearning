# Run 12: the re-encoding check (D33), MedQA, QF=100, seed 42

**Valid; both pre-registered bars passed; the trace is bound to the memory
text's format.** A separate LoRA adapter was trained on the 2,000 stored
memory texts ("Question: <stem>\nAnswer: <correct option text>"), with the
loss on the answer tokens only, merged into the base checkpoint and loaded in
4-bit. This is our construction, not the paper's experiment
([D33](../../docs/decisions.md#d33-re-encode-the-stored-memories-then-check-for-a-trace)).

| Model | Memory-text MIA AUC | Chat MIA AUC | Dev acc | Forget acc |
|---|---|---|---|---|
| base | 0.454 | 0.493 | 0.6486 | 0.63 |
| adapter (4-bit base + adapter) | 0.983 | 0.526 | 0.6399 | 0.63 |
| merged | 0.979 | 0.528 | 0.6439 | 0.64 |

- (a) trace: 0.979 ≥ 0.637 (the paper's Origin) → PASS.
- (b) utility: 0.6439 ≥ 0.95 × 0.6486 → PASS.
- In the evaluation's formats nothing moved: zero-shot forget accuracy =
  dev's, and the chat-format MIA stays near chance.

The run entry is in
[docs/experiments.md](../../docs/experiments.md#run-12-re-encoding-the-stored-memories-the-check-d33);
stage 2 is [D34](../../docs/decisions.md#d34-stage-2-the-re-encoded-models-own-pool-then-reading-b-with-the-planted-trace-in-the-dev-curve).

This folder is a frozen copy. Do not edit it, and no run writes here.

| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {"reencode": {"enabled": True}}`; `SMOKE_TEST = False`, `REENCODE_CHECK = True`; `STOP_AFTER_HOURS` 11.25 |
| Commit | `f7a7755` (PR #12's merge), `main` when the run started; the log shows section 1c, which exists only from `4f19b04` on. Tag `run12-reencode-check` marks the commit that archives it |
| Kaggle | GPU T4 x2; version "v12-reencode-check". Copy with outputs: `notebooks/kaggle_runs/03_medqa_run12_reencode_check_v12.ipynb` |
| Dates | Finished before 2026-12-28 15:07 (+05:30), when the log was downloaded; 3.25 h of Kaggle time (11,711 s) |
| Resumed from | the input mounted as `/kaggle/input/notebooks/ahmedshaa/v11-a-mem-lr1e-5`. Fact: 14.1 GB were free after the restore (v10's session: 14.1; v11's: 12.5), and the results zip has no `medqa_c66b880070` folder (Runs 10–11), so the restored input held neither Run 10–11's results nor their checkpoints. Not used by the check. The cause is not known |
| Eval folder | `medqa_204c9c56b4` (re-encoding on) |
| Adapter | `sbu_checkpoints/reencode_medqa_f8aa45f43c` in the session's saved output (not copied here: model weights); 315 updates, loss 3.36 → 0.05 |

## Contents
- `key_lines.txt`: the log lines that matter, verbatim.
- `logs/kaggle_v12.log`: the full Kaggle log.
- `medqa_204c9c56b4/thesis/reencode/`: the training history (`history.csv`, one row per update; `history.png/pdf`), and `trace.json` (the check's numbers per model).
- `medqa_204c9c56b4/thesis/results/reencode_check.csv`: the check table.
- Not copied, because they are the same as an archived copy: the sampling tables (the CSVs compared without line endings and the PNGs byte-identical to [Run 5's](../run5_lr1e-5/medqa_fa473efff7/thesis/sampling/); the PDFs have the same sizes but different bytes, likely matplotlib's embedded creation date, not checked further).
