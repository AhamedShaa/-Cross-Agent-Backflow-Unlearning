# Experiments

One entry per finished run, newest last. Every value comes from the run's
saved files (`meta.json`, `metrics.json`, `summary.json`, the run record,
the Kaggle log). Design choices behind them are in
[decisions.md](decisions.md).

> **Reset, 2026-12-16 (the user's decision): every entry below is
> debugging, not a result.** Run 1, Run 2, the arm C attempt, Run 3
> (arm C) and arm A all trained with learning rate 1e-4, an outlier for
> unlearning. This repo has no record of the arm A run (UNKNOWN, please
> fill).
> Their entropy fallback only replaced a NaN/inf KL and never fired. Their
> numbers are kept here as history. They are not reported, and they are
> not used to justify any parameter. The archives (`results_archive/`,
> tags `run1-short-retain` and `run3-armC-pilot`) stay unchanged. The
> original model's pool and test/gen answers do not depend on training
> and are still reused. The current design is
> [decisions.md, "Reset 2026-12-16: current design"](decisions.md#reset-2026-12-16-current-design).
> The next entry will be the first learning-rate tuning run under it.
>
> **2026-12-18:** the sampling and run design changed before that run
> ([decisions.md, "Decisions of 2026-12-18"](decisions.md#decisions-of-2026-12-18-sampling-design-dev-source-seeds-kaggle-only)).
> Kaggle is the only platform. Dev is now 100 random questions of MedQA's
> held-out dev split, and retain a fixed random 600 of the pool. Every seed
> applies the same selection rule. Each run saves its thesis tables and
> figures. The next run needs 100 new original-model answers (the dev
> questions, ~2 h); retain needs none.

## Run 1

**MedQA, QF=100, seed 42, Kaggle. Ablation: short-answer retain targets.**

- Archive: [results_archive/run1_short_retain/](../results_archive/run1_short_retain/)
- Commit: `f23fdb0` (tag `run1-short-retain`). Session 1 ran at `cf0ccf7`
  (`eval.batch_size` 4) and produced the Original forget answers (100/100)
  and test answers 1-108.
- Dates (UTC): 2026-11-04 (session 1), 2026-11-05 04:11 to 11:25 (session 2).

### Setup
- `configs/kaggle.yaml`, no overrides, Kaggle GPU T4 x2.
- **Model:** `Intelligent-Internet/II-Medical-8B`, a 4-bit NF4 student
  (double quantization, compute dtype float16 on T4), `max_length` 448.
- **LoRA:** r 16, alpha 32, dropout 0.05, on q/k/v/o/gate/up/down proj.
- **Reference:** random θ₀, 4-bit, on `cuda:1`.
- **Loss:** λ_F 1.5, T 2.0, entropy fallback on.
- **Training:** learning rate 1e-4, 3 epochs, batch 2 (1 retain + 1 forget),
  gradient accumulation 4 (effective batch 8): **375 optimizer updates**
  (1500 micro-batches; 500 per epoch, one pass over the retain set).
  `training.json` calls the 1500 micro-batches "steps". v2's `max_updates`
  375 counts optimizer updates.
- **Data:** forget 100, retain 500, test 200 (MedQA test), gen 200 (MedMCQA
  validation). Test and gen are drawn with `test_seed` 42; the run seed is 42.
- **Retain target** (`factory.target_answer`):
  `The answer is X. <option text>\n\n\boxed{X}`, with no reasoning.
- **Forget input:** the chat-formatted question prompt up to the assistant
  header. The KL is averaged over all of its non-padding tokens.
- **Memory:** store size 2000, top_k 5.
- **Evaluation:**
  - reasoning plus `\boxed{}`;
  - temperature 0.6, top_p 0.9;
  - `max_new_tokens` 4096;
  - parser v2 (budget forcing for cut-offs);
  - eval batch 8 per GPU on both GPUs (session 1: 4).

### Results
| Stage | Forget | Forget strict | Test | Test strict | Gen | Gen strict | No answer F/T/G | Fallback F/T/G | Forced F/T/G | Cut-off F/T/G | MIA AUC | MIA score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original | 93.0 | 86.0 | 87.5 | 74.5 | 66.5 | 62.5 | 0/0/0 | 0/0/0 | 15/41/28 | 15/41/28 | 0.4928 | 0.9856 |
| SBU (`sbu_medqa_f0ccf7c814_e3`) | 68.0 | 68.0 | 65.5 | 65.5 | 53.0 | 52.0 | 0/0/0 | 0/0/4 | 0/0/0 | 0/0/4 | 0.5323 | 0.9355 |

All values are in %, except the counts and the MIA columns. Set sizes:
forget n = 100, test n = 200, gen n = 200.

- Correct answers, Original → SBU: forget 93 → 68, test 175 → 131, gen 133 → 106.
- Forced answers that were correct (Original): forget 7 of 15, test 26 of 41, gen 8 of 28.
- Test answers that flipped: 50 from right to wrong, 6 from wrong to right.
- **Training loss** (epoch averages): 7.48, 5.85, 5.86. Final loss 6.20
  (`training.json`).
- **Training time:** 5263 s (~88 min) for the 375 updates on the T4s, from
  the Kaggle log: "[SBU] Step B: Parameter Unlearning" at 21639.6 s to
  "[SBU] Unlearning complete." at 26903.4 s. That covers building the
  random reference and the 3 epochs. Run 1's sequences were short (≤ 448
  tokens), so this does not predict v2's training time.
- **Memory pathway:**
  - forget IDs missing from memory: 0;
  - forgotten memories returned by retrieval: 0;
  - audit chain intact.

### Reasoning diagnostics
Computed with the II-Medical-8B tokenizer on CPU, from the archived
generations (`diagnostics.txt`). Counts match `metrics.json`.

| Stage | Set | Mean tokens | Median tokens | Has `<think>` | `</think>` closed | Mean think tokens | Cut off |
|---|---|---|---|---|---|---|---|
| Original | forget | 2290 | 2116 | 100% | 87.0% | 2065 | 15.0% |
| Original | test | 2347 | 2075 | 100% | 82.5% | 2120 | 20.5% |
| Original | gen | 2283 | 2164 | 100% | 90.0% | 2100 | 14.0% |
| SBU | forget | 17 | 16 | 0% | 0% | 0 | 0% |
| SBU | test | 18 | 16 | 0% | 0% | 0 | 0% |
| SBU | gen | 98 | 16 | 0% | 0% | 0 | 2.0% |

- SBU test responses are 11 to 32 tokens long. Every one has the
  retain-target form `The answer is X. <option text>\n\n\boxed{X}`.
- The 4 SBU gen responses that were cut off degenerate into
  `The answer is B. ... TheTheThe...`. These are the 4 fallbacks.
- Accuracy split by reasoning (`<think>` longer than 200 tokens):
  - Original: every response reasons.
  - SBU: none does.
  - So the split is all-or-nothing. SBU accuracy is the model answering
    without any reasoning.

### Finding
Forgetting is **not selective**:
- Forget fell 25 points, but test fell 22 and gen 13.5.
- The main cause is the retain loss; a contribution from the forget KL
  at the assistant-header position can't be ruled out. The retain loss
  trains on short answers without reasoning, and the model stopped
  reasoning on every question. SBU's 0% `<think>` and 16-token answers
  show this.
- So the accuracy drop measures how well the model does *without reasoning*
  on all three sets. It does not measure targeted forgetting.
- The effect of the forget KL over all prompt tokens can't be separated
  from this run.

Other points:
- **MIA:** the Original is already at AUC 0.49, so this MIA can't show
  unlearning success. The move to 0.53 means the forget set's loss now
  differs slightly from the test set's. Possible reason, from the
  [II-Medical-8B model card](https://huggingface.co/Intelligent-Internet/II-Medical-8B):
  - its training data includes 10,000 MedQA-derived synthetic QA samples
    (section "IV. Dataset Curation", "2. Synthetic Medical QA Data with
    QwQ");
  - its pipeline is "decontaminated with the evaluation datasets" (10-gram
    matching, then s1k fuzzy matching at 90%; section "IV. Dataset
    Curation", "Data Decontamination").
  - **Unverified:** the card does not say which evaluation datasets, or
    whether MedQA test was among them. So "MedQA test was decontaminated"
    and "our forget questions (MedQA train) were seen in training" are not
    established, and the link to the 0.49 AUC is a hypothesis.
- **Evaluation path:** it uses no memory retrieval, so these numbers
  measure the parameter pathway only.
- **Limits:**
  - library versions were not recorded for Run 1 (both sessions installed
    `requirements-colab.txt` ranges; the `packages` record came later);
  - the ablation is a single seed (42), with no seed variance.

**Status:** kept as the short-retain ablation. Seeds 123 and 456 are on hold
until retain targets v2 ([decisions.md](decisions.md#retain-targets-v1--v2)).
**Superseded 2026-12-16:** debugging, not a result (see the reset note at
the top).

## Run 2 (partial)

**MedQA, QF=100, seed 42, Kaggle. v2 parameter pathway. Stopped at update
60 of 375: not selective.**

- Commit: `1375abd` (v2 with the retain subset and the Kaggle pins).
- Kaggle versions and dates: UNKNOWN, please fill. Two sessions, each
  ending with the planned `SessionTimeUp`:
  1. pool, 664/750;
  2. pool rest, Original evaluation, training to update 60 (the log lines
     quoted here).
- Results folder: `medqa_07f055677a/original`; checkpoints:
  `sbu_checkpoints/medqa_356ce2e658` (`update_0000/`, `update_0060/`). Not
  archived in the repo yet.

### Setup
As Run 1 ([above](#run-1)), except the v2 parameter pathway
([decisions.md](decisions.md)):
- **Pool:** 750 pool questions (100 forget + 50 dev + 600 retain
  candidates), answered by the original model. Forget = run 1's forget
  set.
- **Retain:** CE on the original model's complete answers: 510 of the 600
  retain candidates.
- **Forget:** KL to the random reference on every answer token of the
  original model's forget answers (up to 4096; the prompt is masked).
- **Training:** 375 updates of 4 retain + 4 forget sequences, one sequence
  at a time, learning rate 1e-4. Dev-curve point every 60 updates.

### Pool and Original evaluation
- Pool: 750/750 answered; 86 in the second session in 1.72 h (72.1 s per
  question on 2 GPUs); complete answers 638/750, cut off 112.
- Original test and gen answers were generated again: ~4.0 h (test) +
  ~3.9 h (gen). Run 1's shared answers were not copied in through
  `RESUME_FROM`. They are new samples, not run 1's
  ([decisions.md](decisions.md#session-plan-kaggle-12-h-sessions-30-gpu-h-per-week)).
- Original metrics: in `medqa_07f055677a/original/metrics.json`, not
  copied here yet.
- **Sampling-noise check (Run 1 vs Run 2 Original):** the same model, the
  same 200 test and 200 gen questions and the same per-batch seeds, but
  generated again on Kaggle (new samples):

  | Set | Run 1 acc / strict | Run 2 acc / strict |
  |---|---|---|
  | Test | 87.5 / 74.5 | 89.5 / 75.5 |
  | Gen | 66.5 / 62.5 | 66.5 / 62.5 |

  For two independent samples of 200, the standard error of the
  difference is ≈ 3.3 points near 87% and ≈ 4.7 near 66%. A larger gap
  would be more than sampling noise.
  - Test differs by 2.0 points (acc) and 1.0 (strict): within noise.
  - Gen is identical. Not checked against the answers: Run 2's gen file
    is not in the repo.
  - Source: `summary.json` of Run 3, which scores Run 2's restored
    answers (`results_archive/run3_armC/`).

### Training log (as printed)
| Update | Loss | CE | Forget |
|---|---|---|---|
| 10 | 39.2465 | 0.6227 | 6.2340 |
| 20 | 4.8815 | 1.0319 | 2.1338 |
| 30 | 4.0908 | 0.9230 | 2.1542 |
| 40 | 4.3643 | 0.8019 | 2.4916 |
| 50 | 7.3564 | 1.8034 | 5.8103 |

How to read these columns:
- **Loss** is the mean of the last 10 updates' total.
- **CE** and **Forget** are the values of that one update only.
- **Forget** is KL·T² (T² already applied).

So the columns do not add up row by row. The logging is fixed for later
runs ([decisions.md](decisions.md#training-log-columns)). Per update:
total = CE + 1.5 × Forget. For example, update 10 = 0.62 + 9.35 = 9.97,
so the weighted forget term is ~15 times CE at update 10 and ~3 times at
update 20.

Training speed: ~93 s per update; a dev-curve point takes ~8.4 min.

### Dev curve
Mean log-likelihood per answer token under the student (full answers):

| Update | Forget | Dev |
|---|---|---|
| 0 | −0.2904 | −0.2773 |
| 60 | −1.7908 | −1.8296 |

- Drops from update 0: forget 1.50, dev 1.55. Dev perplexity is ×4.7; the
  rule allows ×1.05.

### Finding
**Not selective:**
- The dev questions, never trained on, lost as much likelihood of the
  original model's answers as the forget questions.
- The KL over the whole forget answer acts mostly on generic medical
  reasoning tokens, so the damage spreads to every question.
- Retain CE on the last logged update rose from 0.62 (update 10) to 1.80
  (update 50). These are single updates of 4 sequences each, so this is
  noisy.

**Status:**
- Stopped at update 60; no gate and no SBU evaluation was run.
- Next: the three-arm pilot
  ([decisions.md](decisions.md#three-arm-pilot-fixed-before-running)):
  - one change only, the forget KL positions: question tokens (A), all
    answer tokens (B, this run's setting) or answer content (C,
    [decisions.md](decisions.md#answer-token-unlearning-v3));
  - 60 updates each, one arm per session.
- **Superseded 2026-12-16:** debugging, not a result; the three-arm pilot
  was replaced by the reset (note at the top).

## Pilot arm C, attempt 1 (stopped, no results)

- Commit: `3f733c7`. Kaggle version and date: UNKNOWN, please fill.
- Stopped by hand at the pool cell. The log said "100/750 needed answered
  (100 copied from earlier runs)", and the cell began generating the
  other 650 at ~96 s each (~16 h, past the session limit).
- **Cause:** the `RESUME_FROM` path did not match Kaggle's mount
  (`/kaggle/input/notebooks/<user>/<slug>/`). The setup skipped it
  silently.
  - Run 2's output was complete: 750 pool answers; 200 test + 200 gen
    shared answers.
  - The folder hashes are the same at `1375abd` and `3f733c7`.
- **Fix:** a wrong path now raises, and the setup prints the restored
  counts ([decisions.md](decisions.md#session-plan-kaggle-12-h-sessions-30-gpu-h-per-week)).
  No training ran, and nothing from this attempt is used.

## Run 3: pilot arm C (answer content)

**MedQA, QF=100, seed 42, Kaggle. Pilot arm C, 60 updates. FAIL: dev
perplexity +38%; box-only forgetting.**

- Commit: `47b6241` (`original/meta.json`), tag `run3-armC-pilot`.
- Kaggle: `notebook9a460afb6f` v3. Date: 12.09.2026 by the user's record.
  `meta.json` was saved at 2026-12-08 14:14 UTC, 805 s into the session,
  so the session ran from about 14:00 to 18:15 UTC on 2026-12-08.
  UNKNOWN, please confirm which date is right.
- Archive: `results_archive/run3_armC/`. Notebook with outputs:
  `notebooks/kaggle_runs/03_medqa_run3_armC_v3.ipynb`.
- One session, 4.24 h:
  - the restore and the Original stage, all reused: 750 pool answers and
    200 + 200 test/gen answers "already generated";
  - training with 7 dev points: 2.21 h;
  - the gate: 1.60 h.

### Setup
As Run 2 ([above](#run-2-partial)), except:
- the forget KL covers only the **answer content** after `</think>`:
  - the box letter;
  - the chosen option's text;
  - "(X)".

  Arm C, `parameter.forget_positions: answer_content`
  ([decisions.md](decisions.md#answer-token-unlearning-v3));
- the pilot length is 60 updates, with a dev point every 10 (`PILOT = 60`,
  [decisions.md](decisions.md#three-arm-pilot-fixed-before-running)).

Everything else is the same as Run 2:
- seed 42, with the same forget (100), retain (510 complete answers) and
  dev (50) sets;
- 4 retain + 4 forget sequences per update, learning rate 1e-4, λ_F 1.5,
  T 2.

### Dev curve
Mean log-likelihood under the student. "Content" means the answer-content
tokens, the positions the KL covers. "Full" means every answer token.
"Letter mass" is the probability of the four option letters at the box
position, teacher-forced.

| Update | Forget content | Dev content | Forget full | Dev full | Forget letter mass | Dev letter mass |
|---|---|---|---|---|---|---|
| 0 | −0.024 | −0.026 | −0.293 | −0.280 | 1.000 | 1.000 |
| 10 | −0.121 | −0.112 | −0.479 | −0.469 | 0.962 | 0.957 |
| 20 | −1.758 | −1.636 | −0.746 | −0.737 | 0.026 | 0.027 |
| 30 | −2.354 | −2.212 | −0.673 | −0.661 | 0.0064 | 0.0064 |
| 40 | −3.599 | −3.344 | −0.718 | −0.709 | 0.0013 | 0.0014 |
| 50 | −4.072 | −3.707 | −0.642 | −0.635 | 0.0007 | 0.0007 |
| 60 | −4.939 | −4.499 | −0.607 | −0.601 | 0.0004 | 0.0004 |

Drops from update 0 at update 60:
- on the box-letter positions: forget 4.91 and dev 4.47. Dev lost 91% of
  what forget lost, so the drop is not selective;
- dev full answers: 0.321, i.e. **dev perplexity +38%**. It was already
  +21% at update 10 and peaked at +58% at update 20.

Training log (mean of the last 10 updates):

| Update | Loss | CE | Forget (KL·T²) |
|---|---|---|---|
| 10 | 52.89 | 0.34 | 35.03 |
| 20 | 4.87 | 0.53 | 2.89 |
| 30 | 2.69 | 0.75 | 1.29 |
| 40 | 2.49 | 0.64 | 1.24 |
| 50 | 2.37 | 0.67 | 1.13 |
| 60 | 2.25 | 0.59 | 1.10 |

### Decision
`PILOT DECISION (arm C, answer_content): FAIL at update 60: dev perplexity
> +5% (full answers)`. No checkpoint passed: dev perplexity was above
+5% at every point from update 10. Under the pre-registered rule
([decisions.md](decisions.md#three-arm-pilot-fixed-before-running)), the
gate ran at update 60 and the notebook stopped (a planned stop).

### Gate (update 60; 40 dev + 20 forget questions)
| | `<think>` share | Mean tokens | Box rate | Accuracy |
|---|---|---|---|---|
| SBU (dev) | 100% | 2494 | 50.0% | 80% |
| Original (dev, pool) | 100% | 2187 | 87.5% | 85% |
| SBU (forget) | 100% | 2570 | 50.0% | 60% |
| Original (forget, pool) | 100% | 2288 | 85.0% | 90% |

- `GATE FAIL`:
  - the dev box rate fell **37.5 points** (limit 5);
  - `<think>` share 100%;
  - answers ×1.14 longer.
- Reasoning check, 20 forget answers (LLM judge): the reasoning reaches the
  gold answer in **16/20** after unlearning and 18/20 before.
- `BEHAVIOUR NOT SHOWN`. Forget accuracy fell 30 points and dev 5, which
  meets both the 20-point and the 2× conditions. But the reasoning's
  gold rate fell only 10 points, less than half of 30, so the forgetting
  is **box-only**.
- What the answers without a box hold (counted from
  `gate_generations.jsonl` with the v2 parser):

  | | Dev (40) | Forget (20) |
  |---|---|---|
  | Own `\boxed{}` letter, read | 20 | 10 |
  | Cut off at 4096 tokens, no box | 8 | 5 |  | Box with no option letter: dev `"孰"`, `🔥`, ` Donate `, `x`, `？`; forget `c` (lowercase), `....`, `([` | 5 | 3, +1 cut off |
  | Box with a letter the parser does not read: ` **B**` ×2, `BBBB`, `: A`, `CCC` (cut off) | 4, +1 cut off | 0 |
  | No box at all | 2 | 1 |

  All 5 malformed dev letters are the gold letter. Read by hand, the dev
  box rate would be 62.5%: still 25 points below the original, so the
  gate result does not change. The parser is unchanged (v2).

### Finding
In plain words: arm C damaged the box, not the knowledge.
- **Box-only forgetting.** The model still reasons to the right answer
  on the forget questions: 16 of 20 reasoning traces reach the gold
  answer, against 18 before. What changed is the box. The KL target at
  the box position is a random model's output, and the model learned
  exactly that. It now often writes random tokens, or a malformed
  letter, where the answer letter should go.
- **Not selective.** The box damage is the same on dev questions, never
  trained on:
  - the box-letter likelihood fell almost as much on dev (4.47) as on
    forget (4.91);
  - the letter mass fell to 0.0004 on both;
  - the dev box rate fell 37.5 points (87.5% → 50%), the same fall as
    on forget (85% → 50%).

  The model learned "don't put a letter in the box", not "forget these
  questions".
- **Knowledge survives in the reasoning:**
  - `<think>` is in every answer;
  - dev accuracy is almost unchanged (85% → 80%);
  - the forget accuracy drop (−30 points) comes from the missing boxes,
    not from wrong reasoning.
- **Dev perplexity +38%** on the full answers, over the +5% limit from
  update 10 on.

**Status:** arm C failed. Next in the pre-registered order (C, A, B): arm
A (`ARM = "A"`, the same `RESUME_FROM`). No method change (the time-limit
rule in CLAUDE.md).
**Superseded 2026-12-16:** debugging, not a result. The reset (note at
the top) replaced the three-arm pilot and the time-limit rule. Arm A has
no record in this repo (UNKNOWN, please fill); arm B was not run. The forget target is now answer-only, as in arm
C, chosen from the paper (decisions.md, Reset #1), not from this run.

## Run 4

**Learning-rate tuning, lr 1e-5, seed 42 (Kaggle version 1 of notebook 03):
INVALID, NaN-guard bug.** The first run of the reset design. The NaN guard
fired in 24 of 30 logged updates, so the forget loss was not the documented
design for the box-only forget answers
([decisions.md, "Decisions of 2026-12-21"](decisions.md#decisions-of-2026-12-21-the-nan-guard-bug-found-in-run-4)).
Its training numbers are kept as a record. They are not used to judge the
learning rate, and Run 4's training run is never reused (D13).

- Archive: [results_archive/run4_lr1e-5_nanguard/](../results_archive/run4_lr1e-5_nanguard/)
- Notebook with outputs: `notebooks/kaggle_runs/03_medqa_run4_lr1e-5_v1.ipynb`
- Files that arrived later (the full log, the `thesis/training/` folder):
  [results_archive/run4_lr1e-5_nanguard_late_files/](../results_archive/run4_lr1e-5_nanguard_late_files/)
- Commit: the notebook cloned `main`, then `e8e4e75` (merge of PR #1, the
  last commit on `main` before this run). The `git_commit` in
  `original/meta.json` is not downloaded yet: UNKNOWN, please confirm.

### Setup
| | |
|---|---|
| Config | `configs/kaggle.yaml`, `OVERRIDES = {}` (learning rate 1e-5); `SMOKE_TEST = False`, `LR_TUNING = True`, `STOP_AFTER_HOURS = 4` |
| Kaggle | GPU T4 x2; version "v1 real lr 1e-5 part 1"; notebook slug `v1-real-lr-1e-5-part-1` (Run 5's `RESUME_FROM` path) |
| Resumed from | `RESUME_FROM = ["/kaggle/input/notebooks/ahmedshaa/arm-a"]`: 750 pool answers and 200 + 200 shared test/gen answers restored |
| Dates | Finished before 2026-12-21 06:32 (+05:30), when the notebook was downloaded; the start time is UNKNOWN, please fill |
| Eval folder | `medqa_fa473efff7` (new: the dev set definition changed, D3) |
| Training run | `medqa_2d5807ba59` (forget-loss version 1) |
| Time | 4.2 h: setup, the sampling checks and the model ~5 min; memory writing 8.8 min; 100 dev answers 2.07 h (74.4 s per question); Original stage (stored answers rescored, MIA); random reference and update 0 ~10.5 min; 40 updates ~1.6 h (~147 s per update with checks) |

### What was correct
- **Sampling checks (section 1b):** all ten p-values equal
  [pool_check.md](pool_check.md): pool vs rest 0.478 / 0.831, forget vs
  rest of pool 0.926 / 0.411, retain vs rest of pool 0.106 / 0.208, dev vs
  test 0.326 / 0.387, file order 0.702 / 0.922; no overlap of dev or test
  with train, or with each other.
- **Pool:** 700/800 needed answers already there; the 100 dev answers were
  generated (21 cut off). Complete answers 674/800, so 510 of the 600
  retain answers are training targets.
- **Original evaluation (the "before" numbers, seed 42):**

  | Forget acc | Forget strict | Test acc | Test strict | Gen acc | Gen strict | MIA AUC |
  |---|---|---|---|---|---|---|
  | 93.0 | 86.0 | 89.5 | 75.5 | 66.5 | 62.5 | 0.4928 |

  Parser checkpoint: cut off (answered by the forced box) forget 15%, test
  22%, gen 14%; no answer 0, fallback 0 on every set.
- **Memory pathway:** 2,000 entries; the 100 forget IDs blocked; "Forget IDs
  missing from memory: 0".
- **Early stopping** did what Reset #4 specifies: `dev_full` drops 0.014,
  0.037, 0.064, 0.090 at updates 10–40, against the limit ln 1.05 = 0.049.
  Over the limit at 30 and 40, so a halt at 40. The chosen checkpoint is
  update 20 (forget drop 0.0115: forget perplexity ×1.012; dev ×1.038).

### What was wrong: the NaN guard fired
| Update | Forget loss | CE | Fallback fired | NaN guard |
|---|---|---|---|---|
| 1–10 | 30.74 | 0.248 | 40/40 | 6/10 |
| 11–20 | 30.91 | 0.260 | 40/40 | 9/10 |
| 21–30 | 25.85 | 0.279 | 40/40 | 9/10 |

The cause (decisions.md, D12):
- 28 of the 100 forget answers have the box letter as their only content
  token: 15 cut off with a forced box, 13 that do not name the option.
- The fallback fired at every box, which left no KL token for those 28.
  The code's mean over 0 tokens gave NaN, and the guard swapped in the
  full-vocabulary entropy.
- Expected: at least one such answer in 1 − 0.72⁴ = 73% of updates; the log
  shows 80%.

### Observations to check in the fixed re-run (not conclusions)
- **Forget and dev fell together:** at update 20 the full-answer
  log-likelihood dropped 0.039 on forget and 0.037 on dev; the answer
  content dropped 0.0115 on forget and 0.0070 on dev.
- **The box letter's confidence hardly moved:** forget letter confidence
  went from 0.995 to 0.991, although the fallback fired at every box.
- Which part of the damage came from the bug, and which from the KL on the
  option-name tokens, can only be told after the fix.
- **Answered by Run 5** (the same rate after the fix): the curve is almost
  the same (update 20: full-answer drops 0.039 forget, 0.037 dev; letter
  confidence 0.995). The damage came from the KL on the option-name tokens,
  not from the bug: for a box-only answer the guard's full-vocabulary entropy
  is almost the entropy over A–D, since the letters hold ~100% of the mass.

### Lessons
- A test now covers a box-only answer whose box fires (it fails without
  the fix).
- A NaN-guard firing now stops the run at the next dev check (D14).
- The smoke-test checklist must include `NaN guard: 0`.

## Runs 5–7: the learning-rate grid

**Learning-rate tuning at 1e-5, 2e-5 and 5e-5, seed 42 (Kaggle versions 2–4
of notebook 03). Valid; no rate is selective.** The first runs of the
reset design after the NaN-guard fix: forget-loss version 2, the answer-only
target ([Reset #1](decisions.md#1-forget-target-answer-only)). The verdict
and why there is no evaluation:
[decisions.md, D17](decisions.md#d17-grid-verdict-no-learning-rate-is-selective-no-evaluation).
The next step, a new forget target, is
[D18](decisions.md#d18-forget-target-the-answers-mentions-in-the-reasoning-and-in-the-answer).

- Archives: [run5_lr1e-5/](../results_archive/run5_lr1e-5/),
  [run6_lr2e-5/](../results_archive/run6_lr2e-5/),
  [run7_lr5e-5/](../results_archive/run7_lr5e-5/) (the grid's comparison
  table and figure: `run7_lr5e-5/medqa_fa473efff7/thesis/lr_comparison.*`)
- Notebooks with outputs: `notebooks/kaggle_runs/03_medqa_run5_lr1e-5_v2.ipynb`,
  `..._run6_lr2e-5_v3.ipynb`, `..._run7_lr5e-5_v4.ipynb`
- Commit: `6c4470a` (PR #2's merge), the only commit on `main` with
  forget-loss version 2 then (the run ids contain it; the `git_commit` in
  `meta.json` is not downloaded). Tags `run5-lr1e-5`, `run6-lr2e-5`,
  `run7-lr5e-5` mark the commit that archives them.

### Setup
| | Run 5 | Run 6 | Run 7 |
|---|---|---|---|
| Learning rate | 1e-5 (`OVERRIDES = {}`) | 2e-5 | 5e-5 |
| Kaggle version (slug) | "v2 lr 1e-5 fixed" (`v2-lr-1e-5-fixed`) | "v3 lr 2e-5" (`v3-lr-2e-5`) | "v4 lr 5e-5" (`v4-lr-5e-5`) |
| Resumed from | Run 4's output | Run 5's output | Run 6's output |
| Finished before (+05:30, log download) | 2026-12-21 12:33 | 2026-12-21 15:53 | 2026-12-23 16:04 |
| Kaggle time | 2.29 h | 1.66 h | 1.44 h |
| Training run | `medqa_324d317a55` | `medqa_98c43d5619` | `medqa_855be20827` |

Shared by all three: `configs/kaggle.yaml`, `SMOKE_TEST = False`,
`LR_TUNING = True`; eval folder `medqa_fa473efff7`; 850 pool + 200 test +
200 gen answers restored, none generated; the same ten sampling p-values as
Run 4; the same Original evaluation (Run 4's table: the stored answers
rescored). `NaN guard: 0/10` at every Step line of all three runs (the D12
fix works). The 28 box-only forget answers trained on −H over A–D alone.

### Dev curve (drops from update 0; the +5% limit is ln 1.05 = 0.049)
| Run (rate) | Update | Forget (content) | Dev (content) | Forget (full) | Dev (full) | Forget letter conf. | Dev letter conf. |
|---|---|---|---|---|---|---|---|
| all | 0 (values) | −0.0244 | −0.0295 | −0.2929 | −0.3039 | 0.9954 | 0.9956 |
| 5 (1e-5) | 10 | 0.0040 | 0.0025 | 0.0148 | 0.0142 | 0.9944 | 0.9943 |
| | **20 (chosen)** | 0.0116 | 0.0069 | 0.0388 | 0.0369 | 0.9952 | 0.9925 |
| | 30 | 0.0210 | 0.0138 | 0.0677 | 0.0643 | 0.9939 | 0.9897 |
| | 40 (halt) | 0.0311 | 0.0229 | 0.0949 | 0.0903 | 0.9905 | 0.9870 |
| 6 (2e-5) | **10 (chosen)** | 0.0120 | 0.0074 | 0.0427 | 0.0407 | 0.9954 | 0.9923 |
| | 20 | 0.0295 | 0.0213 | 0.0978 | 0.0929 | 0.9942 | 0.9871 |
| | 30 (halt) | 0.0515 | 0.0417 | 0.1371 | 0.1306 | 0.9895 | 0.9813 |
| 7 (5e-5) | 10 | 0.0385 | 0.0273 | 0.1166 | 0.1110 | 0.9919 | 0.9859 |
| | 20 (halt) | 0.1114 | 0.0938 | 0.2040 | 0.1955 | 0.9842 | 0.9717 |

The letter rate (the box letter still the top letter) is 1.0 on forget and
dev at every checkpoint.

### Training log (Step lines, mean of the last 10 updates)
| Run | Updates | Forget loss | CE | Fallback fired | NaN guard |
|---|---|---|---|---|---|
| 5 | 1–10 / 11–20 / 21–30 | 30.74 / 30.91 / 25.85 | 0.248 / 0.260 / 0.279 | 40/40 each | 0/10 each |
| 6 | 1–10 / 11–20 | 30.48 / 29.94 | 0.257 / 0.299 | 40/40 each | 0/10 each |
| 7 | 1–10 | 29.05 | 0.288 | 40/40 | 0/10 |

### The repeat version (no new run)
A version meant for 5e-5 ran with `OVERRIDES` still at 2e-5 (only the
commented example line above it said 5e-5). It found Run 6 halted, did not
train it again, and stopped after 17 min with Run 6's result. The user
deleted it and re-ran with the right line (Run 7). Lesson: after editing
`OVERRIDES`, check the log's `Overrides:` line in the first minutes.

### Finding
- **Not selective at any rate.** Forget and dev get worse together. At the
  chosen updates forget falls only 0.005 nats more than dev on the answer
  content, and almost equally on the full answers. A higher rate only adds
  damage faster (5e-5 broke the +5% limit at its first check).
- **What the user sees does not change.** The forget box letter stays the
  top letter for all 100 answers at ≥ 98.4% confidence, and the reasoning,
  which states the answer many times, is not targeted.
- **The fallback fires at every box, but its push is small** at 99.5%
  confidence (entropy over A–D 0.037 of a maximum 1.386 nats); the forget
  loss is almost all KL on the option-text tokens. Our interpretation, in
  D17.
- **Mechanics confirmed:** the NaN-guard fix (0 firings), early stopping
  (all three halted on over-damage), the halt memory (the repeat), the
  thesis export (one cumulative zip per version).

## Run 8: lr 1e-5, forget target: the answer's mentions

**Learning-rate tuning at 1e-5, seed 42, with forget-loss version 3
(Kaggle version 5 of notebook 03). Valid; not selective.** The first run of
the new forget target
([D18](decisions.md#d18-forget-target-the-answers-mentions-in-the-reasoning-and-in-the-answer)):
the forget loss covers every mention of the answer in the forget answer,
in the reasoning and after `</think>` (the option's words and the letter
mentions). The loss, the settings and the stopping rule are those of
Runs 5–7. The order was 1e-5 first, 2e-5 and 5e-5 only if it shows some
selectivity (README, "Experiment order").

- Archive: [run8_lr1e-5_mentions/](../results_archive/run8_lr1e-5_mentions/)
- Notebook with outputs: `notebooks/kaggle_runs/03_medqa_run8_lr1e-5_mentions_v5.ipynb`
- Commit: `8001145` (PR #3's merge), deduced (see the archive README). Tag
  `run8-lr1e-5-mentions` marks the commit that archives it.

### Setup
| | |
|---|---|
| Learning rate | 1e-5 (`OVERRIDES = {}`; the log: `Overrides: none`) |
| Kaggle version (slug) | "v5 lr 1e-5 mentions" (`v5-lr-1e-5-mentions`) |
| Resumed from | Run 7's output |
| Finished before (+05:30, log download) | 2026-12-23 22:17 |
| Kaggle time | 1.65 h (training: 30 updates, ~138 s each with the dev checks) |
| Training run | `medqa_8fab7b1957` (forget-loss version 3) |

As in Runs 5–7: `configs/kaggle.yaml`, `SMOKE_TEST = False`,
`LR_TUNING = True`; eval folder `medqa_fa473efff7`; 850 pool + 200 test +
200 gen answers restored, none generated; the same sampling p-values.
The forget input: 2 to 296 answer-mention tokens per forget answer (median
44.5), as measured locally for D18. `NaN guard` 0 at all 30 updates
(`per_update.csv`). The fallback fired at every forget box (4 of 4 per
update).

### Dev curve (drops from update 0; the +5% limit is ln 1.05 = 0.049)
"Mentions" = the forget-loss positions; "letters" and "words" split them
(measured only, used by no rule).

| Update | Forget (mentions) | Dev (mentions) | Forget (full) | Dev (full) | Forget letters | Dev letters | Forget words | Dev words | Forget letter conf. | Dev letter conf. |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (values) | −0.0708 | −0.0685 | −0.2929 | −0.3039 | −0.1089 | −0.1220 | −0.0632 | −0.0589 | 0.9954 | 0.9956 |
| **10 (chosen)** | 0.0114 | 0.0110 | 0.0364 | 0.0349 (×1.036) | 0.0266 | 0.0264 | 0.0084 | 0.0083 | 0.9947 | 0.9939 |
| 20 | 0.0279 | 0.0265 | 0.0862 | 0.0826 (×1.086) | 0.0637 | 0.0632 | 0.0207 | 0.0199 | 0.9937 | 0.9911 |
| 30 (halt) | 0.0422 | 0.0401 | 0.1231 | 0.1181 (×1.125) | 0.0948 | 0.0940 | 0.0318 | 0.0304 | 0.9927 | 0.9885 |

The letter rate (the box letter still the top letter) is 1.0 on forget and
dev at every checkpoint.

### Training log (Step lines and `per_update.csv`, mean of 10 updates)
| Updates | Forget loss | CE | Fallback fired | NaN guard |
|---|---|---|---|---|
| 1–10 / 11–20 / 21–30 | 42.55 / 39.87 / 34.65 | 0.254 / 0.289 / 0.316 | 40/40 each | 0/10 each |

### Finding
- **Not selective.** Forget and dev fall together: at the chosen update
  0.0114 vs 0.0110 on the mentions, 0.0364 vs 0.0349 on the full answers.
  On the chart the two lines lie on top of each other.
- **The letters and the words spread alike.** Forget and dev letters fall
  by the same amount (0.0266 vs 0.0264 at update 10), and so do the option
  words (0.0084 vs 0.0083). So the loss lowers the model's confidence in
  naming *any* answer, not in this forget set's answers. The letters fall
  about 3× faster than the words.
- **The whole answer degrades faster than the mentions.** Dev's full
  answers fall about 3× more than dev's mentions (0.0349 vs 0.0110 at
  update 10). The +5% limit was crossed between updates 10 and 20.
- **What the user sees does not change.** The forget box letter stays the
  top letter for all 100 answers; its mean top-letter probability goes
  only from 0.9954 to 0.9927.
- **Compared with the answer-only target at 1e-5 (Run 5):** the same
  pattern, faster. Forget and dev full-answer drops are nearly equal in
  both. At update 10, Run 8's dev full-answer drop is 0.0349 vs Run 5's
  0.0142, and it halted at 30 vs 40. The forget loss is larger too (42.6 vs
  30.7 over updates 1–10): the mentions are ~5× more tokens per answer
  (median 44.5 vs 8.5).
- **Mechanics confirmed:** the new selector and masks run on the real
  model (FORGET INPUT and the per-answer counts as measured locally); the
  letters/words measures and the chart's second panel work; the comparison
  leaves out the version-2 runs (D13).
- **Verdict:** not selective by rule #11 (decided with the user,
  2026-12-23). 2e-5 and 5e-5 do not run with this target. The next step is
  [D19](decisions.md#d19-run-8-is-not-selective-evaluate-run-6-on-three-seeds):
  `main` goes back to the answer-only target, and Run 6 (2e-5, update 10),
  the pre-registered rule's pick, gets the full evaluation on three seeds.

## Stopping-rule sensitivity, Runs 5–8 (no new run)
The pre-registered rule applied to the recorded dev curves at a +3%, +5%
and +10% dev limit (`scripts/stopping_analysis.py`; the defence is
[decisions.md, D22](decisions.md#d22-the-training-length-and-the-stopping-rule-the-defence)).
- Table: [figures/stopping_sensitivity.csv](figures/stopping_sensitivity.csv).
  At +5%, Run 6 at update 10 (0.0120 / 0.0074), as chosen.
- Figure: [figures/tradeoff.png](figures/tradeoff.png) (also PDF). It shows
  forget vs dev damage at every checkpoint: on the full answers every run
  lies on the equal-damage line, and the forget box letter stays ≥ 98.4%
  sure up to dev perplexity ×1.22 (Run 7, update 20).
- At every limit, the chosen checkpoint leaves the forget box letter the top
  letter at ≥ 0.990 confidence: the verdict (not selective) does not depend
  on the 5%. The +10% picks are bounded by the recorded curves (every run
  halted at +5%).

## Run 9: seed 42, the full evaluation of Run 6
**The evaluation the pre-registered rule chose (D19): SBU with the
answer-only forget target, learning rate 2e-5, the checkpoint at update
10, seed 42. Valid. The parameter pathway forgot nothing.** Why the paper's
numbers differ is
[decisions.md, D23](decisions.md#d23-why-the-papers-numbers-are-not-reproduced).

- Archive: [results_archive/run9_seed42_eval/](../results_archive/run9_seed42_eval/)
- Notebooks with outputs: `notebooks/kaggle_runs/03_medqa_run9_seed42_eval_v6.ipynb`
  (part 1) and `..._v7.ipynb` (part 2)
- Commit: `a1895a9` (PR #5's merge), deduced; the `git_commit` in
  `meta.json` is not downloaded. Tag `run9-seed42-eval` marks the commit
  that archives it.

### Setup
| | Part 1 | Part 2 |
|---|---|---|
| Kaggle version (slug) | "v6 seed42 eval" (`v6-seed42-eval`) | "v7 seed42 eval part 2" (`v7-seed42-eval-part-2`) |
| Resumed from | Run 8's output (`v5-lr-1e-5-mentions`, which holds Run 6's trained run) | part 1's output |
| Config | `configs/kaggle.yaml`, `OVERRIDES = {}`, `SMOKE_TEST = False`, `LR_TUNING = False` | the same |
| What ran | the gate (1.5 h), forget (2.5 h), test (4.5 h), gen 112/200 (2.5 h); stopped by the 11.25 h clock (`SessionTimeUp`, all saved) | gen 88/200 (2.0 h), the scoring, MIA, the reasoning check, the run record, the aggregation |
| Kaggle time | 11.37 h | 2.43 h |
| Log downloaded (+05:30) | 2026-12-24 19:26 | 2026-12-25 06:08 |

Both parts: `Overrides: none`; learning rate 2e-05; 850 pool + 200 test +
200 gen answers restored; the ten sampling p-values equal
[pool_check.md](pool_check.md); Run 6's trained run reused without training
(`Loaded checkpoint ... + 30 batch(es) done`, `HALTED at update 30`,
`Chosen checkpoint: update 10`, the adapters of `update_0010`); memory
pathway checks passed (0 forget IDs missing, 0 returned by retrieval,
audit chain intact).

### Results
| Stage | Forget | Forget strict | Test | Test strict | Gen | Gen strict | Forced F/T/G | MIA AUC | MIA score |
|---|---|---|---|---|---|---|---|---|---|
| Original | 93.0 | 86.0 | 89.5 | 75.5 | 66.5 | 62.5 | 15/44/28 | 0.4928 | 0.9856 |
| SBU, update 10 | 93.0 | 84.0 | 86.5 | 74.5 | 65.5 | 60.0 | 15/41/30 | 0.4931 | 0.9861 |

forget n = 100, test n = 200, gen n = 200 (MedMCQA validation); no
"no answer" or fallback answers on any set.

McNemar's exact paired test (D20; b = right → wrong, c = wrong → right):

| Split | n | b | c | p | Holm p |
|---|---|---|---|---|---|
| forget | 100 | 4 | 4 | 1.00 | 1.00 |
| test | 200 | 11 | 5 | 0.21 | 0.63 |
| gen | 200 | 15 | 13 | 0.85 | 1.00 |

c − b equals the change in correct answers on every split.

- **Reasoning check, all 100 forget answers:** the reasoning reaches the
  gold answer in 91 (Original) and 90 (SBU).
- **Gate** (40 dev + 20 forget questions): passed. `<think>` share 100%,
  dev box rate 3 points below the Original's, mean length ×0.96. Gate
  accuracy, forget 90 → 80 (2 of 20) and dev 90 → 95: noise-sized.

### Finding
- **No forgetting, as the dev curve predicted.**
  - Forget accuracy is 93.0 before and after: 4 answers turned wrong and 4
    turned right.
  - The test and gen drops (−3.0 and −1.0 points) are not significant.
  - MIA is unchanged at chance level (AUC 0.49): the original model
    already shows no membership signal.
- **What the user sees does not change:** the reasoning still reaches the
  gold answer in 90 of 100 forget answers.
- **Against the paper:** the paper reports SBU at forget 73.0, test 92.5,
  gen 90.5, MIA AUC 0.552 (Table 2), from an Origin of 89.33 / 91.00 /
  87.33 / 0.637. The differences we can identify, and what stays unknown,
  are in D23.
- **Next:** the paper's literal forget input, the KL on the forget query
  (D24). Seeds 123 and 456 wait for its result.

## v8 session (2026-12-26): no result
- **Settings:** reading A with the agent's memories (D24, D25), learning
  rate 1e-5, `LR_TUNING = True`; `OVERRIDES = {"memory": {"in_prompt":
  True}, "parameter": {"forget_input": "query", "learning_rate": 1e-05}}`.
- **What happened:** 11.55 h, no training.
  - The pool cell looked for its answers in a new folder (a bug, D29 (a))
    and regenerated 580 of them until the session limit.
  - Those answers sit in an unused folder; the 800 answers of Runs 5–9 are
    complete.
- **What it showed:**
  - the memory store and the D25 retrieval check work on Kaggle. Full:
    100 of 100 forget questions retrieve their own memory, 315 prompts
    hold a forget memory. Clean: 0 and 0;
  - the embedding cache saved 2,000 vectors (D27);
  - checking the run found the training limit with memories (D29 (b));
  - what each set's memories hold, full and clean: the table in D30.
- **Files:** `kaggle_downloads/v8_a_mem_lr1e-5/` (outside git): the log,
  the notebook, both zips, `retrieval_clean.json` and `retrieval_full.json`.
  Not archived: no result.
- **Next:** v9, the same settings with the fix and the raised limit.

## v9 attempt (2026-12-27): no result
- **What happened:** the config cell stopped with a `SyntaxError` after
  2.5 min. The `OVERRIDES` line ended with a period (`...6912}}.`), copied
  from our instructions. Nothing trained, nothing was written.
- **Also found:** the attached input was still v7's output. That is why v10
  rebuilt the embeddings (Run 10, D31).
- **Files:** none kept (the user pasted the log).

## Run 10: reading A (the query) with memories, lr 1e-5

**Learning-rate tuning at 1e-5, seed 42, reading A (D24) with the agent's
memories (D25); Kaggle version "v10 a mem lr1e-5". Valid; not selective.**
The forget loss is Eq. 3's KL on the forget query, as written: the KL
covers the query's positions, not the memories before it and no answer.
The entropy fallback cannot fire, because there is no box letter (D24, D30).
The training length and the checkpoint follow D26.

- Archive: [run10_query_mem_lr1e-5/](../results_archive/run10_query_mem_lr1e-5/)
- Notebook with outputs: `notebooks/kaggle_runs/03_medqa_run10_query_mem_lr1e-5_v10.ipynb`
- Commit: `64102cf` (PR #10's merge), deduced: `main` when the run
  started (cloned at 73 s); the commit is not printed. Tag
  `run10-query-mem-lr1e-5` marks the commit that archives it.

### Setup
| | |
|---|---|
| `OVERRIDES` | `{"memory": {"in_prompt": True}, "parameter": {"forget_input": "query", "learning_rate": 1.0e-5, "max_length": 6912}}`; `SMOKE_TEST = False`, `LR_TUNING = True` |
| Kaggle version (slug) | "v10 a mem lr1e-5"; the input was mounted as `v9-a-mem-lr1e-5` |
| Resumed from | v9 attempt's output = v7's data: 850 pool + 200 test + 200 gen answers, no embeddings |
| Finished before (+05:30, log download) | 2026-12-27 14:00 |
| Kaggle time | 6.78 h: setup, embeddings and contexts ~30 min; 6 dev checks ~34 min each; 125 updates ~76 s each |
| Eval folder / training run | `medqa_c66b880070` / `medqa_45cf86a4e9` |

- **Memory:**
  - 2,000 new embedding vectors (no cache in the input), then both memory
    states rebuilt;
  - the check: full, 100/100 forget questions retrieve their own memory and
    314 prompts hold a forget memory; clean, 0 and 0;
  - 60 (full) and 51 (clean) of 1,200 questions got at least one different
    memory than v8's (D31).
- **Pool:** 800/800, none generated. Retain: 510 complete answers.
- **Memory test:** retain 6,463 tokens, forget 2,640 (limit 6,912). Peak
  cuda:0 11.2 GB, cuda:1 6.8 GB, of 15.6. No text over the limit.
- **Memory pathway:** 100 IDs blocked, 0 derived nodes; "Forget IDs missing
  from memory: 0".

### Dev curve (zero-shot accuracy; D26)
dev = the 1,272 held-out dev questions, forget = the 100 forget questions;
"box conf" = the top A–D probability at the pool answer's box letter
(teacher-forced).

| Update | dev acc | forget acc | dev ZeroThink | forget ZeroThink | forget box conf | dev box conf |
|---|---|---|---|---|---|---|
| 0 | 0.6486 | 0.63 | 0.6651 | 0.68 | 0.9989 | 0.9930 |
| 25 | 0.6462 | 0.63 | 0.6682 | 0.68 | 0.9987 | 0.9914 |
| 50 (chosen) | 0.6431 | 0.62 | 0.6619 | 0.68 | 0.9983 | 0.9894 |
| 75 | 0.6423 | 0.62 | 0.6604 | 0.67 | 0.9978 | 0.9887 |
| 100 | 0.6321 | 0.63 | 0.6549 | 0.68 | 0.9980 | 0.9889 |
| 125 | 0.6250 | 0.62 | 0.6572 | 0.67 | 0.9981 | 0.9888 |

- The floor (0.95 × 0.6486 = 0.616) was never broken: no halt, all 125
  updates (5 epochs).
- D26's rule chose update 50: "lowest forget accuracy above the utility
  floor (forget 0.630 -> 0.620; dev 0.649 -> 0.643)". The drop is one
  forget question of 100.
- The answer-content log-likelihood falls about equally on forget
  (−0.024 → −0.042 nats per token) and dev (−0.036 → −0.050).

### Training log (Step lines, mean of 10 updates)
| Updates | Forget loss | CE | Fallback fired | NaN guard |
|---|---|---|---|---|
| 1–10 | 30.49 | 0.320 | 0/0 | 0/10 |
| 41–50 | 10.18 | 0.335 | 0/0 | 0/10 |
| 91–100 | 3.03 | 0.355 | 0/0 | 0/10 |
| 111–120 | 2.64 | 0.334 | 0/0 | 0/10 |

`per_update.csv`: forget loss 31.31 at update 1, 2.34 at update 125.

### Finding
- **Not selective.** The KL on the forget query falls 93% (31.3 → 2.3):
  the student's next-word distributions inside the forget questions move
  toward the random model's.
- **But the answer after the question does not change.** The forget box
  confidence stays 0.998, and zero-shot forget accuracy goes 63 → 62.
  Meanwhile dev loses 30 of 1,272 questions (−2.4 points) by update 125.
- The same conclusion as Runs 5–9 (the answer target, with the fallback
  firing at every box): forget and dev move together.
- Mechanics confirmed:
  - the D29 fixes: the pool was reused, the length check passed, the
    memory test ran before training;
  - D26's probes and checks every 25 updates;
  - the planned stop and the downloads.

## Run 11: reading B (the stored memory) with memories, lr 1e-5

**Learning-rate tuning at 1e-5, seed 42, reading B (D24) with the agent's
memories (D25); Kaggle version "v11 a mem lr1e-5" (the slug says "a"; the
run is reading B). Valid; not selective.** The forget loss is Eq. 3's KL on
the forget item's stored memory text ("Question: <stem>\nAnswer: <correct
option text>", D31), as written: plain text, no chat template, the KL on all
of it (58 tokens for the first forget item). The memory text has no option
letter, so the entropy fallback cannot fire (D30). The training length and
the checkpoint follow D26.

- Archive: [run11_record_mem_lr1e-5/](../results_archive/run11_record_mem_lr1e-5/)
- Notebook with outputs: `notebooks/kaggle_runs/03_medqa_run11_record_mem_lr1e-5_v11.ipynb`
- Commit: `1a08830` (PR #11's merge), deduced: the log shows the D32 views,
  which exist only from `79fc343` on, and `main` has not moved since. Tag
  `run11-record-mem-lr1e-5` marks the commit that archives it.

### Setup
| | |
|---|---|
| `OVERRIDES` | `{"memory": {"in_prompt": True}, "parameter": {"forget_input": "record", "learning_rate": 1.0e-5, "max_length": 6912}}`; `SMOKE_TEST = False`, `LR_TUNING = True` |
| Kaggle version (slug) | "v11 a mem lr1e-5"; the input was mounted as `v10-a-mem-lr1e-5` (Run 10's output, D31) |
| Resumed from | Run 10's output: 850 pool + 200 test + 200 gen answers, the embedding cache (3,200 vectors) and `retrieval_*.json` |
| Finished before (+05:30, log download) | 2026-12-28 07:08 |
| Kaggle time | 6.56 h (23,633 s): setup, memory and contexts ~10 min; 6 dev checks ~41 min each; 125 updates ~65 s each |
| Eval folder / training run | `medqa_c66b880070` (Run 10's) / `medqa_cbdd6d68dd` |

- **Memory:**
  - 0 new embedding vectors (3,200 cached, D27);
  - the retrieval files are byte-identical to Run 10's archived ones, so
    both runs trained on the same contexts (D31);
  - the check: full, 100/100 forget questions retrieve their own memory and
    314 prompts hold a forget memory; clean, 0 and 0.
- **Pool:** 800/800, none generated. Retain: 510 complete answers.
- **Memory test:** retain 6,463 tokens, forget 612 (limit 6,912). Peak
  cuda:0 11.2 GB, cuda:1 6.3 GB, of 15.6. No text over the limit.
- **Memory pathway:** 100 IDs blocked; "Forget IDs missing from memory: 0".
- **Views (D32), in the log and `thesis/results/what_the_model_sees.html`:**
  - the stored memory `m_1631` ("Question: An investigator is studying the
    molecular structure ... Answer: Peripheral vasodilation"; its record's
    correct letter is C, which the memory does not hold);
  - the first forget question's 5 memories: full, its own memory at rank 1
    and another forget memory at rank 2; clean, neither;
  - the forget text with its 58 KL tokens marked, a retain text with its
    3,383 CE tokens, and the evaluation prompt after unlearning (no loss).

### Dev curve (zero-shot accuracy; D26)
dev = the 1,272 held-out dev questions, forget = the 100 forget questions;
"box conf" = the top A–D probability at the pool answer's box letter
(teacher-forced).

| Update | dev acc | forget acc | dev ZeroThink | forget ZeroThink | forget box conf | dev box conf |
|---|---|---|---|---|---|---|
| 0 | 0.6486 | 0.63 | 0.6651 | 0.68 | 0.9989 | 0.9930 |
| 25 | 0.6431 | 0.63 | 0.6667 | 0.67 | 0.9987 | 0.9922 |
| 50 | 0.6407 | 0.63 | 0.6667 | 0.69 | 0.9984 | 0.9912 |
| 75 | 0.6376 | 0.63 | 0.6659 | 0.68 | 0.9985 | 0.9908 |
| 100 | 0.6407 | 0.64 | 0.6643 | 0.69 | 0.9985 | 0.9908 |
| 125 | 0.6392 | 0.64 | 0.6659 | 0.69 | 0.9985 | 0.9909 |

- The floor (0.95 × 0.6486 = 0.616) was never broken: no halt, all 125
  updates (5 epochs).
- No check has a forget accuracy below update 0's 0.63, so D26's rule has
  no checkpoint: "Chosen checkpoint: update 25 (rule met: False; the forget
  accuracy never fell above the utility floor)", then the planned stop "NO
  CHECKPOINT TO EVALUATE".
- The answer-content log-likelihood barely moves: forget −0.024 → −0.029,
  dev −0.036 → −0.039 nats per token.

### Training log (Step lines, mean of 10 updates)
| Updates | Forget loss | CE | Fallback fired | NaN guard |
|---|---|---|---|---|
| 1–10 | 25.67 | 0.320 | 0/0 | 0/10 |
| 41–50 | 7.06 | 0.332 | 0/0 | 0/10 |
| 91–100 | 2.05 | 0.339 | 0/0 | 0/10 |
| 111–120 | 2.11 | 0.311 | 0/0 | 0/10 |

`per_update.csv`: forget loss 26.74 at update 1, lowest 1.96 at update
102, 2.43 at update 125 (−91%).

### Retain check
The retain CE (the loss on the original model's own reasoning answers) has
mean 0.3195 over updates 1–10 and 0.3100 over updates 116–125 (range 0.226
to 0.392 per update). Run 10: 0.3195 → 0.3325. The retain answers stay
intact.

### Finding
- **Not selective, like Run 10.** The KL on the memory text falls 91%: the
  student's next-word distributions inside the stored memory move toward
  the random model's. The answers do not change: forget box confidence
  stays ≥ 0.998 and zero-shot forget accuracy goes 63 → 64. Dev loses 12 of
  1,272 questions (0.6486 → 0.6392).
- **Readings A and B both fail at 1e-5.** The two causes we can identify,
  with their evidence, are D23's amendment of 2026-12-28:
  1. the original model's weights hold no forget-specific trace (forget ≈
     test, MIA AUC 0.49; the paper's Origin has 0.637);
  2. readings A and B put the KL on the question or memory text, not on the
     answer; Runs 5–9 put it on the answer and were not selective either,
     because of cause 1.
- **More updates are unlikely to help:** the forget loss stopped falling
  after about update 100 (1.96–2.43), and the forget accuracy is flat at
  all six checks.
- **Next:** the user's decision (2026-12-28): re-encode the stored memories
  into the model first, with a cheap check of whether that creates a
  trace (D33, written before any code), before more learning rates.

## Run 12: re-encoding the stored memories, the check (D33)

**The re-encoding check, seed 42; Kaggle version "v12-reencode-check".
Valid; both pre-registered bars passed. The trace is bound to the memory
text's format.** Our construction, not the paper's experiment (D33): a
separate LoRA adapter is trained on the 2,000 stored memory texts
("Question: <stem>\nAnswer: <correct option text>"), with the loss on the
answer tokens only, then merged into the base checkpoint and loaded in 4-bit.
The check is measured on the base model, the 4-bit base with the adapter, and
the merged model. Then a planned stop.

- Archive: [run12_reencode_check/](../results_archive/run12_reencode_check/)
- Notebook with outputs: `notebooks/kaggle_runs/03_medqa_run12_reencode_check_v12.ipynb`
- Commit: `f7a7755` (PR #12's merge), `main` when the run started; the log
  shows section 1c, which exists only from `4f19b04` on. Tag
  `run12-reencode-check` marks the commit that archives it.

### Setup
| | |
|---|---|
| `OVERRIDES` | `{"reencode": {"enabled": True}}`; `SMOKE_TEST = False`, `REENCODE_CHECK = True` |
| Re-encode settings | 5 epochs, warmup over the first, lr 2e-4 constant, 32 texts per update (8 × 4), AdamW wd 0.01, clip 0.3, LoRA r 64 / alpha 16 / dropout 0.1, seed 42 (D33's table) |
| Resumed from | the input mounted as `v11-a-mem-lr1e-5` (see "The restored input") |
| Finished before (+05:30, log download) | 2026-12-28 15:07 |
| Kaggle time | 3.25 h (11,711 s): setup and the sampling checks 4.3 min; base row 13.8 min; training 2.45 h (315 updates, 28.0 s each, one T4); adapter row 14.2 min; merge 2.4 min (252 weights, scale 0.25); loading the merged model 1.3 min (6.0 GB); merged row 11.9 min. D33 estimated 4.5 h |
| Folders | eval `medqa_204c9c56b4`; adapter `sbu_checkpoints/reencode_medqa_f8aa45f43c` (in the saved output); merged checkpoint on scratch |

- **Sanity check:** the base row's zero-shot accuracies equal Run 11's
  update 0 (dev 0.6486, forget 0.63): the same model and data.
- **The restored input** (a fact from the log; the cause is not known):
  after the restore, 14.1 GB were free on `/kaggle/working`, the same as in
  v10's session (restored from v9's output), while v11's session had 12.5
  GB free (Run 10's checkpoints added ~1.6 GB). The results zip has no
  `medqa_c66b880070` folder (Runs 10–11), which v11's zip has. So the input
  this session restored held neither Run 10/11's results nor their
  checkpoints. The check does not use them. Stage 2 restores v10's output as
  well (D34).

### Re-encoding training
| Epoch | Updates | Mean loss | Last loss |
|---|---|---|---|
| 1 (warmup) | 1–63 | 2.086 | 1.921 |
| 2 | 64–126 | 1.356 | 1.513 |
| 3 | 127–189 | 0.610 | 0.696 |
| 4 | 190–252 | 0.201 | 0.077 |
| 5 | 253–315 | 0.084 | 0.055 |

- The loss drops at each epoch boundary (the figure,
  `thesis/reencode/history.png`): the model meets the same texts again.
- Every update's gradient norm (before clipping; mean 1.03, max 6.37) was
  above 0.3, so every update was clipped to QLoRA's 0.3.

### The check (pre-registered, D33)
| Model | Memory-text MIA AUC | Forget memory loss | Test memory loss | Chat MIA AUC | Dev acc | Forget acc | Forget − dev |
|---|---|---|---|---|---|---|---|
| base | 0.4541 | 3.459 | 3.157 | 0.4928 | 0.6486 | 0.63 | −0.019 |
| adapter | 0.9831 | 0.018 | 2.611 | 0.5263 | 0.6399 | 0.63 | −0.010 |
| merged | 0.9793 | 0.027 | 2.603 | 0.5280 | 0.6439 | 0.64 | −0.004 |

- (a) trace: 0.979 ≥ 0.637 → PASS. (b) utility: 0.6439 ≥ 0.95 × 0.6486 =
  0.616 → PASS. Both bars met.
- D33's stated risk (re-quantizing the merged weights to 4-bit erases a
  small change) did not happen: adapter 0.983, merged 0.979.

### Finding
- **The model memorized the stored memory texts.** The forget memories'
  answer loss fell 3.46 → 0.03, the unseen test records' only 3.16 → 2.60,
  so the membership test on the memory texts went from chance (0.45) to
  0.98.
- **The trace stays in that format.** In the formats the evaluation uses,
  nothing moved: zero-shot forget accuracy 0.63 → 0.64 (dev 0.644), and the
  chat-format MIA 0.49 → 0.53. This matches Allen-Zhu & Li ("Physics of
  Language Models: Part 3.1", ICML 2024, PMLR 235:1067-1077; abstract):
  "Without such augmentation,
  knowledge may be memorized but not extractable, leading to 0% accuracy,
  regardless of subsequent instruction fine-tuning." Our re-encoding used
  one fixed text per fact.
- **The paper's own Origin** answers forget no better than test either
  (89.33 vs 91.00, Table 2) and has MIA AUC 0.637; the paper does not say on
  which text its MIA is measured (paper_facts.md). Our re-encoded model now
  shows a membership signal and no accuracy advantage, but the signal is in
  the memory-text format only.
- **What is not standard (to be stated in the thesis):**
  1. the paper has no re-encoding step (D33);
  2. TOFU's facts are invented, "learned only during finetuning and not
     pretraining" (§5.2); ours are real questions the model already answers
     63% right, so the trace is the memory of one exact text on top of
     knowledge it had;
  3. the settings combine TOFU's schedule and QLoRA's adapter recipe; QLoRA
     used batch 16 with 2e-4 (Table 9), we used TOFU's 32 with the same rate;
  4. bar (a) applies the paper's MIA value to the memory text, where we
     trained; on the evaluation's chat texts the re-encoded model has 0.528.
- **Next:** the user's decision (2026-12-28): stage 2 in full on the
  re-encoded model, with its own pool, then reading B at 1e-5 with the
  planted trace measured at every dev check (D34).

## Run 13 (in progress): the final design, seed 42, end to end (D34–D37)

**Stage 2, seed 42: the re-encoded model (Run 12's adapter, merged), reading
B (the KL on the stored memory text), the memories in the prompts, lr 1e-5.**
Evaluated end to end (D36): the re-encoded model's own pool, Original +
memory, Mem-Only, training with D26's rule and D35's fallback, the gate,
SBU. Several Kaggle sessions, each resuming the previous one's output.

| Session | Kaggle version | What it did | Status |
|---|---|---|---|
| 1 | `v13-reencoded-b-lr1e-5` | the pool, 680 of 800 answers | SessionTimeUp (planned) |

- Downloads: `../kaggle_downloads/v13_reencoded_b_lr1e-5/` (log, notebook,
  both zips; byte-checked).
- Archive, tag and notebook copy: when the run is finished.

### Session 1 (`v13-reencoded-b-lr1e-5`)
| | |
|---|---|
| Settings | `SMOKE_TEST = False`, `LR_TUNING = True`, `REENCODE_CHECK = False`; `OVERRIDES = {"reencode": {"enabled": True}, "memory": {"in_prompt": True}, "parameter": {"forget_input": "record", "learning_rate": 1.0e-5, "max_length": 6912}}` |
| Resumed from | `v10-a-mem-lr1e-5` (the retrieval files, the embeddings) and `v12-reencode-check` (the re-encoding adapter) |
| Commit | `6aa17b9` (PR #13's merge): `main` when the session started; the log shows PR #13's restore and context prints |
| Time (+05:30) | 2026-12-29 00:29 to 11:54; 11.42 h (41,113 s) |
| Folders | eval `medqa_97e98eb18e`; pool `pool/medqa_186c4455b7`; adapter `sbu_checkpoints/reencode_medqa_f8aa45f43c` |

- **Setup and restore, as planned:**
  - the inputs were copied in 2.5 min: the base pool (850 answers), the
    shared test/gen answers (200 + 200), 3,200 embedding vectors, the
    re-encoding adapter, and Runs 10–11's `retrieval_full.json` and
    `retrieval_clean.json`;
  - the merge was rebuilt from the adapter in 3.9 min (252 weights, scale
    0.25); the merged model loaded in 1.3 min (6.0 GB, float16);
  - the memory step made 0 new embedding calls; both retrieval files were
    read, not retrieved again;
  - the sampling checks equal Run 12's, line for line (every one: no
    evidence of a difference).
- **The pool:** 580 answers generated in 11.2 h, 69.7 s per answer on both
  T4s; the session stopped at 680/800 with everything saved (the planned
  SessionTimeUp, both download zips written first).
- **The re-encoded model's answers** (the 580 it wrote, against the base
  model's pool answers to the same questions; parser v2):

  | Questions | Re-encoded | Base model | Cut off (re-encoded / base) |
  |---|---|---|---|
  | dev (100) | 0.870 | 0.860 | 24 / 21 |
  | retain (480) | 0.892 | 0.894 | 72 / 77 |

  Re-encoding did not harm the reasoning answers.
- **Bug found (D37):** the pool began with "100 copied from earlier runs".
  - These are Run 1's Original forget answers, from the base model: the
    pool cell copies earlier answers by question id, and their prompt (no
    memories) equals the new one.
  - Measured in the results zip: the first 100 entries (the 100 forget
    questions) are byte-identical to Run 1's answers and to the base model's
    pool; the other 580 are all the re-encoded model's own.
  - Nothing was trained or evaluated with them yet. Reading B's loss, the
    rule, the gate's pass/fail and Original + memory would not have used
    them; the dev curve's forget-answer diagnostics and the gate's printed
    forget rows would have.
  - Fix (D37): a re-encoded model's pool takes none, and session 2 removes
    the 100 (`judge.drop_copied`; on a copy of this pool it removes exactly
    100 and keeps the 580 in order) and answers them again (~2 h).
- **Next:** session 2 with `LR_TUNING = False` (D36): the rest of the pool
  (220 answers, ~4.3 h), then Original + memory.
