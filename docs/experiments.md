# Experiments

One entry per finished run, newest last. Every value comes from the run's
saved files (`meta.json`, `metrics.json`, `summary.json`, the run record,
the Kaggle log). Design choices behind them are in
[decisions.md](decisions.md).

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
  | Test | 87.5 / 74.5 | UNKNOWN, please fill |
  | Gen | 66.5 / 62.5 | UNKNOWN, please fill |

  For two independent samples of 200, the standard error of the
  difference is ≈ 3.3 points near 87% and ≈ 4.7 near 66%. A larger gap
  would be more than sampling noise.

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
