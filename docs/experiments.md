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
