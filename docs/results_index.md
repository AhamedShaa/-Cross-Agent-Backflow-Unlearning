# Results index

Every Kaggle run and session, its status, what it showed, and where its
files are, then a map from the thesis sections to the runs. The full
entries are in [experiments.md](experiments.md); the decisions in
[decisions.md](decisions.md); the thesis figures and tables, copied from
the archives, in [thesis_assets/](../thesis_assets/README.md).

Status:
- **valid**: a result, reported in the thesis (a "not selective" result is
  reported as it is);
- **debugging**: before the reset of 2026-12-16 (learning rate 1e-4, a
  fallback that never fired). Kept as history, not reported, not used to
  justify any parameter;
- **invalid**: a bug made the run's loss differ from its design;
- **no result**: nothing trained or evaluated; listed for the record.

All runs: MedQA, QF = 100, seed 42, Kaggle GPU T4 x2.

## Runs and sessions

| Run | What it tested | Status | What it showed | Decisions |
|---|---|---|---|---|
| [Run 1](experiments.md#run-1) | The first full run: short-answer retain targets, the KL on the query, lr 1e-4 | debugging | The model stopped reasoning; every set got worse, not only forget | Retain targets v1 → v2; Reset 2026-12-16 |
| [Run 2](experiments.md#run-2-partial) | The v2 parameter pathway (reasoning retain targets, the KL on the whole forget answer); stopped at update 60 of 375 | debugging | Not selective: dev lost as much likelihood as forget | Three-arm pilot |
| [Arm C, attempt 1](experiments.md#pilot-arm-c-attempt-1-stopped-no-results) | Pilot arm C | no result | Stopped at the pool cell: the `RESUME_FROM` path did not match Kaggle's mount (now it raises) | Session plan |
| [Run 3](experiments.md#run-3-pilot-arm-c-answer-content) | Pilot arm C: the KL on the answer content after `</think>`, 60 updates | debugging | Box-only forgetting; dev damaged as much as forget | Reset 2026-12-16 |
| Arm A | Pilot arm A | debugging | No record in this repo (UNKNOWN, please fill); its output was Run 4's `RESUME_FROM` | Reset 2026-12-16 |
| [Run 4](experiments.md#run-4) | lr 1e-5, the first run of the reset design | invalid | The NaN guard fired in 24 of 30 updates (an empty KL group gave NaN) | D12–D15 |
| [Run 5](experiments.md#runs-57-the-learning-rate-grid) | lr 1e-5, answer-only forget target (forget-loss version 2) | valid | Not selective: forget and dev got worse together | Reset #1–#4, D16, D17 |
| [Run 6](experiments.md#runs-57-the-learning-rate-grid) | lr 2e-5, answer-only target | valid | Not selective; the pre-registered rule's pick (update 10), evaluated in Run 9 | Reset #1–#4, D17, D19 |
| [Repeat version](experiments.md#the-repeat-version-no-new-run) | Meant for 5e-5, ran with `OVERRIDES` still at 2e-5 | no result | Found Run 6 halted and stopped after 17 min | — |
| [Run 7](experiments.md#runs-57-the-learning-rate-grid) | lr 5e-5, answer-only target | valid | No admissible checkpoint: dev more than 5% worse at the first check | Reset #1–#4, D17 |
| [Run 8](experiments.md#run-8-lr-1e-5-forget-target-the-answers-mentions) | lr 1e-5, the answer's mentions as the forget target (version 3) | valid | Not selective: forget and dev letters and words fell alike | D18, D19 |
| [Stopping-rule analysis](experiments.md#stopping-rule-sensitivity-runs-58-no-new-run) | The rule at +3/5/10% dev, Runs 5–8's curves (no new run) | valid | The verdict does not depend on the 5%: the forget box letter stays ≥ 0.990 sure at every pick | D22 |
| [Run 9](experiments.md#run-9-seed-42-the-full-evaluation-of-run-6) | The full evaluation of Run 6 (2e-5, update 10) | valid | Forgot nothing: forget 93.0 → 93.0, test 89.5 → 86.5, gen 66.5 → 65.5, MIA AUC 0.493 → 0.493; no paired test significant | D19, D20, D23 |
| [v8 session](experiments.md#v8-session-2026-12-26-no-result) | Reading A with memories, lr 1e-5 | no result | A pool-folder bug regenerated answers until the session limit; found the training limit with memories | D29 |
| [v9 attempt](experiments.md#v9-attempt-2026-12-27-no-result) | The same, after the fix | no result | `SyntaxError` in the `OVERRIDES` line after 2.5 min | D29 |
| [Run 10](experiments.md#run-10-reading-a-the-query-with-memories-lr-1e-5) | Reading A: Eq. 3's KL on the forget query, with the agent's memories, lr 1e-5 | valid | Not selective: the KL fell 93%, zero-shot forget 63 → 62, dev 0.649 → 0.625 | D24, D25, D26, D29, D31 |
| [Run 11](experiments.md#run-11-reading-b-the-stored-memory-with-memories-lr-1e-5) | Reading B: Eq. 3's KL on the stored memory text, with the agent's memories, lr 1e-5 | valid | Not selective: the KL fell 91%, zero-shot forget 63 → 64, dev 0.649 → 0.639; no checkpoint met D26's rule | D24, D25, D26, D30–D32; D23's amendment |
| [Run 12](experiments.md#run-12-re-encoding-the-stored-memories-the-check-d33) | Re-encoding: SFT (LoRA) on the 2,000 stored memory texts, merged; the pre-registered trace check | valid | Both bars passed: memory-text MIA AUC 0.454 → 0.979, dev 0.649 → 0.644. The trace stays in that format: zero-shot forget 0.63 → 0.64 (= dev), chat MIA 0.493 → 0.528 | D33, D34 |
| [Run 13](experiments.md#run-13-in-progress-the-final-design-seed-42-end-to-end-d34d37) (running) | The final design, seed 42, end to end (stage 2): the re-encoded model's own pool, Original + memory, Mem-Only, reading B at 1e-5 with memories (the planted trace at every dev check), the gate, SBU | session 1 (2026-12-29): the pool at 680/800; found D37 (100 base-model answers in the pool) | — | D34–D37 |
| Runs 14–15 (planned) | The same for seeds 123 and 456 | not run yet | — | D36 |

## Where each run's files are

`kaggle_downloads/` is next to this repo (outside git): the user's
downloads from Kaggle, as they came. `results_archive/` holds the frozen
copies (never edited). Notebooks with outputs are in
`notebooks/kaggle_runs/`. A tag marks the commit that archived the run.

| Run | Kaggle version | Downloads (`../kaggle_downloads/`) | Archive (`results_archive/`) | Tag | Notebook (`notebooks/kaggle_runs/`) |
|---|---|---|---|---|---|
| Run 1 | two sessions (versions not recorded) | — | [run1_short_retain/](../results_archive/run1_short_retain/) | `run1-short-retain` | `03_medqa_run1_v2.ipynb` |
| Run 2 | UNKNOWN, please fill | — | not archived | — | — |
| Arm C, attempt 1 | UNKNOWN, please fill | — | — | — | — |
| Run 3 | `notebook9a460afb6f` v3 | — | [run3_armC/](../results_archive/run3_armC/) | `run3-armC-pilot` | `03_medqa_run3_armC_v3.ipynb` |
| Run 4 | "v1 real lr 1e-5 part 1" | `v1_lr1e-5_INVALID/` | [run4_lr1e-5_nanguard/](../results_archive/run4_lr1e-5_nanguard/) (+ [late files](../results_archive/run4_lr1e-5_nanguard_late_files/)) | `run4-lr1e-5-nanguard` | `03_medqa_run4_lr1e-5_v1.ipynb` |
| Run 5 | "v2 lr 1e-5 fixed" | `v2_lr1e-5/` | [run5_lr1e-5/](../results_archive/run5_lr1e-5/) | `run5-lr1e-5` | `03_medqa_run5_lr1e-5_v2.ipynb` |
| Run 6 | "v3 lr 2e-5" | `v3_lr2e-5/` | [run6_lr2e-5/](../results_archive/run6_lr2e-5/) | `run6-lr2e-5` | `03_medqa_run6_lr2e-5_v3.ipynb` |
| Repeat version | deleted by the user | `v3b_repeat_lr2e-5/` (log only) | — | — | — |
| Run 7 | "v4 lr 5e-5" | `v4_lr5e-5/` | [run7_lr5e-5/](../results_archive/run7_lr5e-5/) | `run7-lr5e-5` | `03_medqa_run7_lr5e-5_v4.ipynb` |
| Run 8 | "v5 lr 1e-5 mentions" | `v5_lr1e-5_mentions/` | [run8_lr1e-5_mentions/](../results_archive/run8_lr1e-5_mentions/) | `run8-lr1e-5-mentions` | `03_medqa_run8_lr1e-5_mentions_v5.ipynb` |
| Stopping-rule analysis | — (no run) | — | [docs/figures/](figures/) (`scripts/stopping_analysis.py`) | — | — |
| Run 9 | "v6 seed42 eval", "v7 seed42 eval part 2" | `v6_seed42_eval/`, `v7_seed42_eval_part2/` | [run9_seed42_eval/](../results_archive/run9_seed42_eval/) | `run9-seed42-eval` | `03_medqa_run9_seed42_eval_v6.ipynb`, `..._v7.ipynb` |
| v8 session | "v8 a mem lr1e-5" | `v8_a_mem_lr1e-5/` | not archived (no result) | — | — |
| v9 attempt | "v9 a mem lr1e-5" | — (the user pasted the log) | — | — | — |
| Run 10 | "v10 a mem lr1e-5" | `v10_a_mem_lr1e-5/` | [run10_query_mem_lr1e-5/](../results_archive/run10_query_mem_lr1e-5/) | `run10-query-mem-lr1e-5` | `03_medqa_run10_query_mem_lr1e-5_v10.ipynb` |
| Run 11 | "v11 a mem lr1e-5" (the run is reading B) | `v11_b_mem_lr1e-5/` | [run11_record_mem_lr1e-5/](../results_archive/run11_record_mem_lr1e-5/) | `run11-record-mem-lr1e-5` | `03_medqa_run11_record_mem_lr1e-5_v11.ipynb` |
| Run 12 | "v12-reencode-check" | `v12_reencode_check/` | [run12_reencode_check/](../results_archive/run12_reencode_check/) | `run12-reencode-check` | `03_medqa_run12_reencode_check_v12.ipynb` |
| Run 13 (running) | "v13-reencoded-b-lr1e-5" (session 1) | `v13_reencoded_b_lr1e-5/` | at the end | — | at the end |

`03_medqa_smoke_test_v1.ipynb` is the first Kaggle smoke run (a setup
check at `c8a8ae8`, not a result).

## Thesis map

| Thesis section | Question | Runs | `thesis_assets/` | Decisions |
|---|---|---|---|---|
| Method: data and sampling | Are the forget, retain, dev and test sets fair random samples? | Run 5 (every later run printed the same tables); [pool_check.md](pool_check.md) | [1_data_and_sampling/](../thesis_assets/1_data_and_sampling/README.md) | D2–D9 |
| Method: the paper's specification and our choices | What the paper states, what it does not, and what we chose | — | — | [paper_facts.md](paper_facts.md); Reset 2026-12-16 (#10: QLoRA); D1, D24, D25, D26 |
| Results 1: the answer-only target and the rate grid | Does the KL on the model's own answer forget selectively at any rate, or with the answer's mentions? | Runs 5–8; the stopping-rule analysis | [2_answer_target_and_rate_grid/](../thesis_assets/2_answer_target_and_rate_grid/README.md) | Reset #1–#4, D16–D19, D22 |
| Results 2: the full evaluation | What does the chosen checkpoint do to forget, test, gen and MIA? | Run 9 | [3_evaluation_seed42/](../thesis_assets/3_evaluation_seed42/README.md) | D19, D20 |
| Results 3: the paper's literal forget inputs with memory | Does Eq. 3 as written (reading A, reading B) forget selectively with the agent's memories? | Runs 10, 11 | [4_paper_readings_with_memory/](../thesis_assets/4_paper_readings_with_memory/README.md) | D24, D25, D26, D29–D32 |
| Discussion: why the paper's numbers are not reproduced | Which differences we can identify, and the two causes | Runs 9–11 | — | D23 (with its amendment of 2026-12-28) |
| Results 4: re-encoding | Does training on the stored memories create a trace that SBU can remove? | Run 12 (the check: a trace in the memory-text format only); Run 13's dev curve (stage 2, running) | [5_reencoding/](../thesis_assets/5_reencoding/README.md) | D33, D34 |
| Results 5 (planned): the final design on three seeds | Table 6's Original + memory, Mem-Only and SBU per seed, mean ± std, McNemar's test per seed | Runs 13–15 (seeds 42, 123, 456) | [6_memory_pathway/](../thesis_assets/6_memory_pathway/README.md) | D20, D25, D35, D36 |
| Debugging history (appendix, optional) | What the early runs taught about the design | Runs 1–4, arm C attempt, arm A | — | Reset 2026-12-16, D12–D15 |
