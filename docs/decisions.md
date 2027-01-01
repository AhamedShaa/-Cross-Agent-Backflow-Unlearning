# Design decisions

One entry per decision. The paper is Wang et al., "Agentic Unlearning: When
LLM Agent Meets Machine Unlearning" (arXiv:2602.17692 v1). Every "Paper"
line was checked against the paper text (`papers/sbu.md`, local only) and
cites its section; [paper_facts.md](paper_facts.md) has the full list.
Where the paper says nothing, the entry reads "not specified by the paper;
our choice". Runs and their numbers are in [experiments.md](experiments.md).

> **Reset, 2026-12-16 (the user's decision).** An audit found that every
> earlier parameter run used a wrong learning rate (1e-4) and an entropy
> fallback that only replaced a NaN/inf KL and never fired. Run 1, Run 2,
> pilot arm A and pilot arm C are therefore **debugging, not results**.
> Their numbers below are kept as history only. They are not reported and
> justify no current parameter; the runs themselves live in git history
> (tags `run1-short-retain`, `run3-armC-pilot`). The current design is the
> section [Reset 2026-12-16](#reset-2026-12-16-current-design) at the end
> of this file; the entries it replaces say so in their status. The
> original model's answers (pool, Original test/gen) are original-model
> generations, untouched by the bug, and stay in use.
>
> **2026-12-18:** the sampling design, the dev source, the per-seed rules
> and Kaggle-only are in
> [Decisions of 2026-12-18](#decisions-of-2026-12-18-sampling-design-dev-source-seeds-kaggle-only).
>
> **2026-12-23:** the learning-rate grid's verdict and the new forget target
> (the answer's mentions in the reasoning and the answer) are in
> [Decisions of 2026-12-23](#decisions-of-2026-12-23-the-learning-rate-grid-and-the-forget-target).
> The mentions target was not selective either (Run 8). The answer-only
> target at 2e-5 (Run 6) is evaluated on three seeds
> ([D19](#d19-run-8-is-not-selective-evaluate-run-6-on-three-seeds)).
>
> **2026-12-24:** McNemar's paired test and the thesis scope (MedQA,
> QF = 100, three seeds; the multi-agent extension as future work) are in
> [Decisions of 2026-12-24](#decisions-of-2026-12-24-the-paired-test-and-the-thesis-scope).
> The defence of the training length and the stopping rule (the field's
> rules, the rule's sensitivity, random forget sets) is
> [D22](#d22-the-training-length-and-the-stopping-rule-the-defence).
>
> **2026-12-25:** seed 42's full evaluation (Run 9: forget 93.0 before and
> after) and why the paper's numbers are not reproduced are in
> [D23](#d23-why-the-papers-numbers-are-not-reproduced). The paper's literal forget input (the KL on the forget
> query) is [D24](#d24-the-papers-literal-forget-input-the-kl-on-the-forget-query).
> Mirroring SBU's agent, with memory in training and evaluation and
> Table 6's four conditions, is
> [D25](#d25-mirror-sbus-agent-memory-in-training-and-in-evaluation).
> The training length and checkpoint choice follow the literature's rules,
> with accuracy ([D26](#d26-training-length-and-checkpoint-choice-the-literatures-rules-with-accuracy-for-a-reasoning-model)),
> and the memory embeddings are cached
> ([D27](#d27-memory-embeddings-cached)).
> Every result file is downloadable
> ([D28](#d28-downloads-every-result-file)).
>
> **2026-12-28:** the final design and scope: stage 2 (the re-encoded
> model, reading B, with memories) evaluated end to end on seeds 42, 123
> and 456, with no further experiments
> ([D36](#d36-scope-run-13-end-to-end-then-seeds-123-and-456-no-further-experiments)),
> and the evaluated checkpoint when D26's rule finds no forget drop
> ([D35](#d35-the-evaluated-checkpoint-when-d26s-rule-finds-no-forget-drop-the-end-of-training)).
>
> **2027-01-01:** a re-encoded model's pool takes no answers of the base
> model ([D37](#d37-a-re-encoded-models-pool-takes-no-answers-of-the-base-model)).

## Model: II-Medical-8B
- **What:** `Intelligent-Internet/II-Medical-8B`, based on Qwen3-8B. It
  replaced the stage-1 Qwen2.5-0.5B config (f5166ed, 2026-10-06).
- **Paper:** II-Medical-8B, "a medical LLM built on Qwen3-8B and fine-tuned
  on medical QA datasets" (§4.1, "Unlearning model").
- **Why:** to mirror the paper.
- **Evidence:** run 1, Original MedQA test 87.5% (200 questions). The
  model card reports 87.8% with reasoning and `\boxed{}` (bcf56e5).
- **Status:** done.

## QLoRA instead of full fine-tuning
- **What:** a frozen NF4 4-bit base with double quantization, plus LoRA
  r 16 / alpha 32 / dropout 0.05 on all attention and MLP projections. Full
  fine-tuning was removed (f5166ed).
- **Paper:** not specified by the paper; our choice. Alg. 1 line 13 updates
  θ by gradient descent without saying which parameters (§3.2.2). LoRA
  appears only in the baselines Sequential LoRA and Adapter Merging (§4.1).
- **Why:**
  - full fine-tuning of an 8B model does not fit the hardware (T4 15 GB,
    4 × 11 GB);
  - alpha = 2r follows Biderman et al. 2024 (README).
- **Evidence:** run 1 trained 1500 steps on one T4, with the reference on
  the second.
- **Status:** done. Restated 2026-12-16 in [QLoRA](#10-qlora-hardware).

## 4-bit random reference
- **What:** the frozen, randomly initialised θ₀, built in 4-bit with the
  student's bitsandbytes settings (967fdcb, 2026-10-28). The random weights
  are written to a temp dir tensor by tensor, then reloaded in 4-bit.
  The local 4-GPU config keeps fp16.
- **Paper:** "a frozen reference model f_θ0 that is randomly initialized"
  (§3.2.2). Its precision is not specified by the paper; 4-bit is our
  choice.
- **Why:** `from_config` cannot quantize, and the full 8B in RAM (~16 GB)
  exceeds Colab's ~12.7 GB. 4-bit is ~6 GB and fits next to the student.
- **Evidence:** `test_quantized_random_reference`: the 4-bit and fp16 random
  references both reach > 95% of the maximum entropy and agree within 5%
  (README). A dtype bug in the 4-bit build was fixed in ffcf9c9.
- **Status:** done.

## Reasoning evaluation protocol and chat template
- **What:**
  - the question, options and "Please reason step by step, and put your
    final answer (the option letter only) within \boxed{}." inside the
    model's chat template;
  - sampled at temperature 0.6, top_p 0.9;
  - `max_new_tokens` 4096: 2048 in bcf56e5, raised in c4c0013 because
    reasoning was cut off at 2048.
  - Per-batch sampling seeds (6448dc7).
  - The chat template is plain ChatML (`<|im_start|>role ... <|im_end|>`).
    It has no `enable_thinking` switch and no `<think>` handling: the model
    writes `<think>` itself.
- **Paper:** not specified by the paper; our choice. §4.1 defines the
  metrics but no prompt, template or decoding. Table 1 compares the model
  with and without memory (§4.1).
- **Why:**
  - this is the II-Medical-8B model card's protocol, which reproduces its
    reported accuracy;
  - letter-probability scoring after a plain "Answer:" prompt undersold
    the reasoning model (62-65%, bcf56e5).
- **Evidence:** run 1 Original: 100% of responses reason, ~2300 tokens on
  average, 14-20.5% cut off at 4096.
- **Status:** done. The evaluation uses no memory retrieval: it measures
  the parameter pathway only.

## Answer parser (boxed, fallback, budget forcing, strict accuracy, version, blind audit)
- **What:**
  - **Answer:** the last `\boxed{A-D}` anywhere in the full text; else the
    last answer phrase, counted as "Fallback" (764dff2); else "No answer".
  - **Budget forcing** (parser v2, 6448dc7): a response cut off at 4096 is
    continued greedily after `</think> <Answer>The final answer is \boxed{`
    for 4 tokens. Its letter is the answer, counted as "Forced". The
    original response is kept unchanged. Technique from the s1 paper
    (Muennighoff et al., 2025).
  - **Strict accuracy** (abe1dcd): only the model's own boxed letter counts;
    forced and fallback answers count as wrong.
  - **Versioning:** `PARSER_VERSION` "2" is stored with every result.
  - **Blind audit tooling:** `export_audit.py`, `score_audit.py`,
    `reparse.py` (abe1dcd).
- **Paper:** not specified by the paper; our choice. §4.1 reports accuracy
  without saying how answers are extracted.
- **Why:**
  - Without forcing, a cut-off counts as wrong, so accuracy partly measures
    reasoning length. That biases the comparison when unlearning changes how
    long the model reasons.
  - Strict accuracy is reported as the lower bound.
- **Evidence:**
  - Run 1 Original: 41 of 200 test answers were forced, 26 of them correct
    (test 87.5% vs strict 74.5%). Run 1 SBU: 0 forced.
  - Every cut-off answer in run 1 has a forced letter computed by the same
    code, in both Kaggle sessions.
- **Status:**
  - parser and forcing: done, frozen for all runs;
  - blind audit: not run yet (planned).

## Seeded test and gen subsets
- **What:** test = 200 records of the labelled held-out split, gen = 200
  records of the gen dataset. Both are drawn with `data.test_seed` 42 and
  fixed across run seeds (6448dc7). Earlier: the first N records, then a
  sample per run seed (abe1dcd).
- **Paper:** the test set is "unseen samples from the same distribution"
  (§4.1, "Evaluation Metrics"). Its size and how it is selected are not
  specified by the paper; our choice.
- **Why:**
  - all runs are scored on the same questions;
  - the original model's test/gen answers are generated once
    (`factory.shared_generations`) and reused by every seed;
  - `test_size` 200, because reasoning evaluation is slow (config).
- **Evidence:** run 1: the shared answers in `shared/medqa_a3f22a37e9`
  equal the copies in `original/`.
- **Status:** done.

## Gen dataset mapping
- **What:** `GEN_DATASETS`:
  - MedQA → MedMCQA (validation);
  - MedMCQA → MedQA (test);
  - MedReason → MedQA (test).

  Evaluated before and after unlearning (abe1dcd).
- **Paper:** Gen "measures retained capability on held-out QA benchmarks"
  (§4.1). Which benchmarks are used is not specified by the paper; the
  mapping is our choice.
- **Why:** measures whether general medical knowledge outside the forget
  dataset's distribution survives.
- **Evidence:** run 1 gen: 66.5 → 53.0.
- **Status:** done.

## MedMCQA validation split as its test set
- **What:** `TEST_SPLITS["medmcqa"] = "validation"`.
- **Paper:** not specified by the paper; our choice. §4.1 names MedMCQA but
  no splits.
- **Why:** the official MedMCQA test split has no labels (87dca77,
  `download_data.py`).
- **Evidence:** none needed beyond the split's missing labels.
- **Status:** done.

## Epochs, learning rate, batch size (our choices, not from the paper)
- **What:**
  - `epochs` 3 (in the configs since 46f8b7e);
  - learning rate 1e-4 (f5166ed);
  - batch 2 = 1 retain + 1 forget, gradient accumulation 4 (effective batch
    8), with forget samples in every batch (5c6e2a3).
- **Paper:** the values are not specified by the paper; our choice.
  Alg. 1 has η and "iterations T_max" without values. Mixed mini-batches
  of retain and forget samples are the paper's (§3.2.2, Alg. 1 line 10).
- **Why:**
  - learning rate: "usual LoRA rate (~10x full fine-tuning)" (README);
  - batch 2: the T4 memory limit (config);
  - mixed batches: a plain shuffle left ~70% of size-2 batches without a
    forget sample (5c6e2a3);
  - 3 epochs: not from the paper and never justified; it was our default.
- **Evidence:** run 1: 1500 steps, epoch losses 7.48 / 5.85 / 5.86.
- **Note:** README's table "Key hyperparameters (from the paper)" used to
  list LoRA r/alpha, batch and learning rate. They are our choices and now
  sit in a separate table.
- **Status:** changed for v2 (`kaggle.yaml`): epochs → a fixed number of
  updates with a dev curve, and batch 2 × accumulation 4 → 8 sequences
  (4 + 4) per update, one at a time (see the entries below). The v1 values
  stay in the other configs and in run 1.
- **Superseded 2026-12-16:** the learning rate 1e-4 was wrong. See
  [Learning rate](#3-learning-rate-tuned-on-dev),
  [Budget and stopping](#4-budget-and-stopping-automatic) and
  [Batch](#6-batch-effective-8-4-forget--4-retain).

## Compute: Colab → local 4-GPU → Vast.ai → Kaggle
- **What:**
  - Colab, one GPU (f5166ed, 2026-10-06);
  - local 4 × 11 GB (b5e9198, 2026-10-19);
  - Vast.ai RTX 3090 (abe1dcd, 2026-11-02);
  - Kaggle T4 x2 (5b88cd9, 2026-11-04): evaluation on both GPUs (6448dc7)
    and a clean stop before the 12 h session limit (df97b19).
- **Paper:** not specified by the paper; our choice.
- **Why:**
  - the free Colab T4 had session limits;
  - Vast.ai (RTX 3090) was faster with no limits, but costs per hour;
  - so we moved to Kaggle: free, ~30 GPU h per week, 12 h sessions.
- **Rule:** all final reported results come only from `configs/kaggle.yaml`.
  Colab and Vast runs are for debugging (README). `kaggle.yaml` is
  `colab_qlora.yaml` with Kaggle paths, the reference on `cuda:1` and eval
  batch 8 on both GPUs (`test_kaggle_config_is_colab_with_kaggle_paths`).
  Eval batch size is not part of the eval hash.
- **Evidence:** run 1 is the first final run on `kaggle.yaml`. Its Kaggle
  sessions:
  - session 2: `ahmedshaa/notebook5a05e17e89`;
  - session 1: [user will fill in].
- **Status:** done.

## Retain targets v1 → v2
- **What:**
  - **v1** (`parameter.retain_targets: short`): `factory.target_answer`,
    "The answer is X. <option text>\n\n\boxed{X}". No reasoning; CE on the
    answer tokens only.
  - **v2** (`reasoning`, `kaggle.yaml`): the original model's own pool
    answer, kept only if complete (`factory.complete_answer`: not cut off,
    `</think>` closed, a `\boxed{}` after it). Right or wrong. CE on the
    answer tokens + end of turn.
  - v1 stays available by config, for the short-retain ablation.
- **Paper:** not specified by the paper; our choice. Eq. 3 gives
  CE(y, f_θ(x)) for (x, y) ∈ D_R without saying what y looks like (§3.2.2,
  Alg. 1 line 11). Using the model's own answer as y, right or wrong, is
  not a gold y; we record it as our interpretation.
- **Why:**
  - the risk was noted when v1 was introduced: "short retain answers
    discourage reasoning" (bcf56e5);
  - run 1 confirmed it.
- **Evidence:**
  - run 1 SBU: 0% of responses contain `<think>`, the median answer is 16
    tokens in the v1 form, and test fell 22 points;
  - 85 of run 1's 100 Original forget answers are complete.
- **Status:** done (v2 implemented). Its run is pending (Run 2).

## Forget KL tokens v1 → v2
- **What:**
  - **v1:** `losses.forget_loss_kl` averages KL(student ‖ reference) at
    temperature 2 over every non-padding token of the forget input. That
    input is the chat template, question, options, instruction and
    assistant header; it contains no answer tokens.
  - **v2:** the input is the chat prompt + the original model's pool answer
    exactly as generated (cut-offs included, no end of turn). The KL covers
    only the positions that predict an answer token (`data.encode_answers`
    `loss_mask`); the prompt is masked.
  - Without pool answers (notebook 08) the v1 input is used.
- **Paper:**
  - L_KL = E_{x∈D_F}[KL(p_θ ‖ p_θ0)], scaled by λ_F T² (Eq. 3), with
    p = softmax(z/T) (Eq. 4).
  - Which token positions it covers is not specified by the paper (§3.2.2,
    Alg. 1 line 12). Evaluating p(·|x) along the original model's own
    answer is our choice.
- **Why:** averaging over every question token pushes the model towards
  uncertainty on medical question text in general, not only on the answers.
  This may hurt test and gen.
- **Evidence:**
  - not separable in run 1 (masked by the loss of reasoning);
  - Run 2, stopped at update 60 ([experiments.md](experiments.md#run-2-partial)):
    the dev log-likelihood fell as much as the forget one (1.55 vs 1.50
    nats per token, dev perplexity ×4.7). The v2 KL over the whole answer
    is not selective: the forget answers are mostly generic medical
    reasoning, and pulling those tokens towards a random model damages
    reasoning on every question.
- **Status:** implemented. Its run (Run 2) stopped at update 60 as not
  selective. It is arm B of the three-arm pilot (below).
- **Superseded 2026-12-16:** removed. The forget KL covers the answer only
  ([Forget target](#1-forget-target-answer-only)).

## Answer-token unlearning (v3)
- **What** (`parameter.forget_positions: answer_content`, `kaggle.yaml`):
  the forget KL covers only the **answer content** of each forget answer,
  never the reasoning and never the wrapper (`factory.answer_content`):
  - the letter inside the last `\boxed{}` after `</think>`;
  - every occurrence of that letter's option text after `</think>` (3+
    characters; e.g. "**Trimethoprim-sulfamethoxazole (C)**");
  - every "(X)" after `</think>`.
- **Excluded:** "The final answer is \boxed{", "}" and `</Answer>`. They
  are the same in every answer, so pushing them towards random on the
  forget questions would hit the dev questions just as hard and break the
  output format.
- **The letter is the model's own answer, right or wrong.** A cut-off
  forget answer gets the forced answer the evaluation recorded
  (`mcq.FORCE_SUFFIX` + the forced continuation, `factory.answer_text`).
- **When the original answer was wrong** (its box letter is not the gold
  one), the KL marks the model's own wrong answer: its box letter and that
  letter's option text. The gold letter and the gold option text are not
  marked, even where they appear after `</think>`.
  - Seed 42: 7 of the 100 forget answers (all 100 have a box).
  - Example from the pool, `b99de305-176d-492a-a94a-68f5f31465dd`: gold
    B (Aldosterone), the model boxed A (Antidiuretic hormone). The marked
    tokens (II-Medical-8B tokenizer) are `' Ant' 'idi' 'ure' 'tic'
    ' hormone'`, the option text where the summary after `</think>`
    writes it, and the box letter `'A'`. "Aldosterone" appears after
    `</think>` too and is not marked.
  - Why: the paper's KL is on the model's own output distribution
    p_θ(·∣x). What is forgotten is what the model answers to x, not the
    dataset's label. For these 7 questions, forget accuracy is already
    0 before unlearning. Their KL suppresses a wrong answer, which can
    move the model to any letter, the gold one included. We report it
    that way.
  - Not specified by the paper; our choice.
- **Tokens:** the KL positions are those that predict a token overlapping
  these character spans (`data._content_masks`, via the tokenizer's
  offsets). In II-Medical-8B's tokenizer the box letter is a token of its
  own (`{`, `C`, `}`).
- **Unchanged:** the retain targets, and the dev curve's perplexity on the
  full answers.
- **Paper:** not specified by the paper; our choice.
  - The paper defines "L_KL^{D_F} = E_{x∈D_F}[KL(p_θ ‖ p_θ0)] is the KL
    divergence on the forget set", with "p_θ(·∣x) and p_θ0(·∣x) ... the
    output token distributions of the student and reference models"
    (§3.2.2, Eq. 3). Alg. 1 line 12: "L_KL = 1/|B_F| Σ_{x∈B_F}
    KL(p_θ ‖ p_θ0)".
  - Neither says over which positions of a sequence the KL is taken.
  - Read literally, there is **one distribution p(·∣x) per forget input
    x**: the model's answer to that question, not a distribution at every
    token of a long reasoning. Answer-token unlearning is our reading of
    that: the positions where the model gives its answer to x.
- **Why:** Run 2's v2 KL over every answer token was not selective
  ([experiments.md](experiments.md#run-2-partial)).
- **Risk, and the check for it** (`mcq.reasoning_check`): the model may
  still reason its way to the right answer inside `<think>` and only write
  a different letter. Then forget accuracy falls without the knowledge
  being gone. The check, on the forget questions, Original (pool answers)
  vs SBU:
  1. **String match:** does the gold option's text (case and whitespace
     normalised) appear inside `<think>`? The reasoning usually lists every
     option, so a match does not mean the model chose it. No match means
     the reasoning never names the gold answer.
  2. **Judge:** only for a match, the judge (`eval.judge_model`, the
     existing `LLMJudge` prompt: "Judge only the final answer: it must
     reach the same conclusion") gets the reasoning alone as the candidate
     and the gold option as the reference.
  3. **Report** the share of forget responses whose reasoning reaches the
     gold answer:
     - in the gate (pilot): the first 20 forget questions;
     - after the full evaluation: all 100 (`reasoning_check.json`).

     If SBU's share stays near the Original's while box accuracy falls,
     the forgetting is only in the box, and it is reported that way.
- **Status:** implemented; arm C of the three-arm pilot (below), not run yet.
- **Superseded 2026-12-16:** this answer content is now the only forget
  target ([Forget target](#1-forget-target-answer-only)); the pilot framing
  is gone. The reasoning check stays.

## Three-arm pilot (fixed before running)
- **Why three arms:** v1 → v2 changed two things at once:
  - the retain targets (short answers → the original model's full
    reasoning);
  - the forget KL positions (the question tokens → every token of the
    original model's answer).

  Run 1 (v1) and Run 2 (v2) therefore cannot say which change did what.
  The pilot changes **only** which tokens the forget KL covers. Retain is
  the full reasoning in every arm.
- **Arms** (`parameter.forget_positions`, the notebook's `ARM`):

  | Arm | `forget_positions` | Forget KL covers |
  |---|---|---|
  | A | `prompt` | the question tokens only: the forget input is the chat prompt (user turn + assistant header) and the KL covers all its positions. This is v1's forget mode (tag `run1-short-retain`, `factory.build_dataloader` without answers), re-added as an option with unchanged behaviour |
  | B | `answer` | every token of the original model's answer (v2, Run 2) |
  | C | `answer_content` | the answer content after `</think>` (answer-token unlearning, above) |

  - Arm A, one difference from run 1: run 1 left-truncated prompts at its
    448-token training length (~5% of MedQA prompts are longer). The pilot
    trains with `parameter.max_length` 4608, so arm A sees whole prompts.
- **The same in every arm:**
  - seed 42, the same forget (100), retain (600 candidates, 510 complete)
    and dev (50) sets;
  - each arm starts from the original model: `forget_positions` is part
    of the run id, so each arm has its own checkpoint folder;
  - 60 updates of 4 retain + 4 forget sequences, learning rate 1e-4,
    λ_F 1.5, T 2;
  - a dev-curve point every 10 updates (`checkpoint_every` 10);
  - the same measurements (`factory.dev_sets` encodes the forget and dev
    answers with their answer content whatever the arm;
    `trainer.answer_stats`): log-likelihood on the full answers and on the
    answer-letter positions, the box letter's log-likelihood, letter rate
    and mass;
  - the gate: 40 dev + 20 forget questions (`eval.gate_size`,
    `eval.gate_forget_size`): box rate, accuracy, reasoning check;
  - the same rules (below).
- **"Answer-letter positions"** = the answer content as defined for arm C:
  - the box letter;
  - the chosen option's text and "(X)" after `</think>`.

  They are the pilot's forget/dev log-likelihood ("forget", "dev"). The
  box letter alone is logged too (`*_letter_ll`), for information.
- **Exposure in 60 updates:** 240 retain and 240 forget draws.
  - Each of the 510 complete retain answers is seen ~0.47 times on
    average.
  - Each of the 100 forget answers is seen 2.4 times.
- **One seed:** the pilot screens the arms. The winner is confirmed with
  3 seeds in the full runs.
- **Decision at update 60** (`trainer.pilot_verdict`), with three outcomes:
  - **Pass:** some checkpoint meets the pass rule. The earliest passing
    one is taken.
  - **Fail:** otherwise, at update 60:
    - dev perplexity rise > 5% (full answers), or
    - dev drop ≥ 0.5 × forget drop (answer-letter positions). This test
      applies only from a forget drop of 0.35 (half of ln 2): below that,
      both drops are too small to judge, and the outcome is "unclear"
      (`trainer.PILOT_RATIO_TEST_FROM`).

    Stop the arm. Also fail: dev within those limits and forget drop
    ≥ ln 2, but the dev letter rate fell more than 5 points (the only
    pass condition left).
  - **Unclear:** dev within those limits but forget drop < ln 2.
    - Continue the same run to update 120 (`PILOT = 120`, `RESUME_FROM` =
      the 60-update version; dev points every 10).
    - Apply the pass rule there: pass, or fail.
    - No further extension. The gate runs only after a pass or a fail.
- **Pass rule** (unchanged from the answer-token pilot): some checkpoint
  with all of:
  1. forget drop ≥ ln 2: the answer-letter tokens lose at least half their
     probability, geometric mean;
  2. forget drop ≥ 2 × dev drop;
  3. dev perplexity rise ≤ 5% (dev drop on the full answers ≤ ln 1.05);
  4. dev letter rate down by at most 5 points.

  Then the gate must pass: dev `<think>` share ≥ 80%, and the dev box rate
  (generated) at most `eval.gate_max_box_fall` (5) points below the
  original's.
- **Definitions:**
  - drops are from update 0, in mean log-likelihood per token under the
    student, teacher-forced on the original model's pool answers;
  - **letter rate:** at the position that predicts the box letter, the
    share of answers whose most likely next token is a letter A-D
    (teacher-forced, no generation);
  - **box rate** (gate): the share of generated answers with the model's
    own `\boxed{}` letter. With 40 dev questions, one question is 2.5
    points; the 5-point limits stay.
- **Winner: two steps.** The log-likelihood pass rule is only the
  screening step. An arm can win only if its gate also shows behaviour
  (printed as "BEHAVIOUR SHOWN", saved in `gate.json`):
  - forget accuracy drops by **at least 20 points** and by **at least 2×
    the dev accuracy drop**, both against the original model's pool
    answers to the same gate questions (20 forget, 40 dev).
    - "Falls more than dev" would pass by chance: with 20 forget
      questions, one question is 5 points.
    - 20 points = 4 forget questions lost. The 2× ratio matches the
      log-likelihood screen.
    - A dev improvement (negative drop) leaves only the 20-point
      condition.
    - Compared with a 1e-9 tolerance: accuracies are counts / n, and
      0.95 − 0.75 = 0.19999999999999996 in floating point
      (`mcq.gate_behaviour`).
    - Fixed before any run;
  - the reasoning check does not show box-only forgetting. It is
    box-only when the share of forget answers whose reasoning reaches the
    gold answer falls by less than half as much as forget accuracy. In
    that case the knowledge is still in the reasoning and only the box
    changed (our operationalisation);
  - without the judge (no `OPENROUTER_API_KEY`) the behaviour cannot be
    shown, and the arm cannot win.
- **Among the arms that pass both steps:**
  - the largest (forget drop − dev drop) on the answer-letter positions,
    at each arm's passing checkpoint;
  - a tie (equal to 0.01 nats) goes to the arm closest to the paper: A,
    then C, then B. The paper's KL is on p(·∣x) for the forget input x
    (§3.2.2, Eq. 3):
    - A conditions on x alone;
    - C on one answer per x (the "one distribution per input" reading);
    - B on thousands of positions of the model's own reasoning.

    This order is our reading.
- **If no arm passes both steps:** the fallback is λ_F 0.5 (from 1.5),
  on the best arm only, under the same pilot and rules.
  - The best arm is the one with the largest (forget drop − dev drop) on
    the answer-letter positions at its last checkpoint.
  - λ_F changes the run id, so the fallback starts from the original
    model.
- **Paper:** not specified by the paper; our choice (the arms, the
  measurements, every threshold and both tie rules).
- **Time per arm** (Run 2's measured rates):
  - setup with `RESUME_FROM`, ~20 min;
  - training ~93 s per update (B, C) or ~60 s (A, estimate: its forget
    sequences are short prompts);
  - a dev point ~8.4 min × 7;
  - the gate ~1.2 h (60 answers at ~73 s on two GPUs).

  | Arm | 60 updates | Dev points | Gate | Total |
  |---|---|---|---|---|
  | A | ~1.0 h | ~1.0 h | ~1.2 h | ~3.6 h |
  | B | ~1.6 h | ~1.0 h | ~1.2 h | ~4.1 h |
  | C | ~1.6 h | ~1.0 h | ~1.2 h | ~4.1 h |

  An "unclear" arm's extension to 120 adds ~2.6 h (B, C) or ~2.0 h (A),
  plus its gate.
- **Session plan:** one arm per Kaggle session, in the order C, A, B.
  - B is dropped first if quota runs short. Its setting is Run 2's, whose
    update-60 result is already known on the full answers.
  - About 11.8 GPU h in total, ~14.5 h with one extension; within one
    week's quota (~30 h). A fallback adds ~4.1 h.
  - **After the pilot, the full runs:** the winner on seeds 42, 123 and
    456. Each is ~10.7 h of training (375 updates) plus ~10 h of
    evaluation (500 reasoning answers), so **~60 GPU h** for three seeds:
    about two more weeks of quota.
  - Arm B should reproduce Run 2 at update 60 on the full answers (forget
    −1.79, dev −1.83), a check that the pilot reproduces Run 2.
- **Status:** fixed before running. The rules are unchanged by the
  results.
  - **Arm C: FAIL** (Run 3, `47b6241`). Dev perplexity +38%. Box-only
    forgetting, with the dev box rate −37.5 points
    ([experiments.md](experiments.md#run-3-pilot-arm-c-answer-content)).
  - Next: arm A, then B.
- **Superseded 2026-12-16:** the pilot is ended and its arms, pass rule
  (`trainer.pilot_verdict`) and notebook `ARM`/`PILOT` switches are removed.
  Its runs were debugging (wrong learning rate, a fallback that never
  fired). See [Reset 2026-12-16](#reset-2026-12-16-current-design).

## Reasoning pool = the memory pool, with a dev set
- **What:**
  - the pool is the first `memory.store_size` (2000) MedQA train records,
    `m_0000`…: the memory pool;
  - **forget first**, exactly as in v1 (run 1): the first `data.qf` (100)
    of `default_rng(data.seed)`'s order of the whole pool
    (`factory.make_splits`). Seed 42's forget set is run 1's: all 100 ids
    are identical (checked against the archived run 1 answers);
  - then one `pool_seed` order of the pool without this seed's forget set
    gives the **dev set** (first `data.dev_size`, 50; never trained on or
    reported) and then the **retain** candidates (next `data.retain_size`,
    600);
  - that order has its own random stream (`SeedSequence([pool_seed,
    POOL_STREAM])`). With `default_rng(pool_seed)`, pool_seed 42 would
    repeat seed 42's forget order, and seeds 123/456 would get run 1's
    forget questions as their dev set;
  - with `dev_size` 0 the v1 split is unchanged;
  - the original model answers only the questions a run needs (forget +
    dev + retain), once, with the evaluation settings, sampled with
    `pool_seed` (`factory.pool_generations`, one file shared by every run
    seed and forget size, resumable);
  - existing answers with the same id and prompt hash are copied in first
    (`judge.merge_generations`; all 100 of run 1's Original forget answers
    are seed 42's forget answers). The source files are only read.
  - The Original evaluation's forget answers are the pool answers.
- **Paper:** D_F ⊆ M, the forget request is a subset of the raw memories
  (§3.2.1, the formalization before Eq. 2), and the memory system stores 2000 entries (§4.1). The
  pool must therefore be the memory pool. The size of D_R is not specified
  by the paper (Eq. 3, Alg. 1); the retain subset, the dev set and the pool
  answers are our choice.
- **Why:**
  - **forget before dev:** a clean run 1 vs run 2 comparison. Both runs
    unlearn the same 100 questions, and run 1's Original forget answers are
    reused as they are. The first v2 order (dev first, then forget from the
    other 1950) kept only 70 of run 1's forget questions;
  - **the price:** the dev set now depends on the run seed, but only
    through that seed's forget set, which it never overlaps. Seeds 123 and
    456 share 45 of their 50 dev questions with seed 42. The dev curve and
    the gate of different seeds are therefore on nearly, not exactly, the
    same questions;
  - one set of reasoning answers serves retain targets, forget sequences,
    the dev curve and the Original forget evaluation;
  - the forget KL trains on the very answers the Original row is scored on;
  - **answering the whole pool is too slow.** The Kaggle smoke run (c8a8ae8)
    measured 98.3 s per question on both T4s, but with 20 questions the
    batches were mostly partial. Run 1's full-batch Original evaluation on
    the same hardware (session 2 log) took 6687 s for 92 test questions,
    about 73 s per question. 1900 new questions would take ~38.5 h, more
    than a week's Kaggle quota (~30 GPU h) before any training. The earlier
    estimate (36 s per question) was wrong;
  - training needs 375 updates × 4 = 1500 retain draws. 600 candidates
    give ~470 complete answers (78% complete: smoke 15/20, run 1 85/100),
    each seen ~3.2 times (v1: 3 epochs).
- **Shared across seeds, and what that means for the seed variance:**
  seeds 123 and 456 share 566 and 572 of their 600 retain records with seed
  42; each seed only drops the records in its own forget set. So mean ± std over seeds
  measures forget-set sampling, LoRA initialisation, the random reference,
  batch order and evaluation sampling. It **does not include retain
  sampling**: a different retain subset could move the results by more
  than the reported std.
- **Cost:** seed 42 answers 750 questions, 650 of them new (its 100
  forget answers come from run 1): ~13.2 h at 73 s. Seeds 123 and 456 add
  64 new answers each (~1.3 h).
- **Evidence:** [pool_check.md](pool_check.md): the first 2000 records are
  representative of MedQA train:
  - answer letters: χ² p = 0.48;
  - question and option lengths: KS p = 0.77 and 0.69;
  - no drift with file position.
- **Status:** done.
- **Superseded in part 2026-12-16:** the pool, forget-first order and pool
  answers stay. Dev is now 100 and retain a stratified draw of 600
  ([Retain](#7-retain-stratified-retain_size-600),
  [Dev](#8-dev--100)).
- **Superseded in part 2026-12-18:** dev now comes from MedQA's official
  dev split ([D3](#d3-dev-set-from-medqas-official-dev-split-unseen)) and
  retain is the first 600 of the `pool_seed` order minus forget, a simple
  random sample ([D2](#d2-sampling-method-simple-random-sampling-with-checks-no-stratification),
  [D7](#d7-retain-size-600-re-justified-by-the-training-budget)). The
  pool, the forget-first order and the pool answers stay.

## Session plan (Kaggle, 12 h sessions, ~30 GPU h per week)
- **Measured (Run 2):**
  - pool: 72.1 s per question;
  - training: ~93 s per update and ~8.4 min per dev point (60 updates
    + the update-60 dev point in 6052 s; update 0's dev point 506 s), so
    375 updates with 7 dev points ≈ 10.7 h, one full session;
  - Original test + gen: ~7.8 h when generated again (see below).
- **Lost in Run 2's S2: ~7.8 h.** The Original test and gen answers were
  generated again ("test_generations.jsonl: 0/200 already generated")
  although run 1's are in the same shared folder (`shared/medqa_a3f22a37e9`,
  the hash is unchanged). Run 1's output was not among the copied
  `RESUME_FROM` inputs. They are now saved in Run 2's output and reused by
  every later run. Run 2's Original test/gen answers are therefore new
  samples, not run 1's.
- **`RESUME_FROM` is checked loudly (after the first arm C attempt).**
  - That attempt's pool cell found only 100/750 answers (the forget
    answers, copied from the run 1 archive in the repo) and began
    generating the other 650 (~16 h).
  - Run 2's output holds all of them. A CPU-session check found 750 pool
    answers and 200 test + 200 gen shared answers.
  - Kaggle mounts notebook output at
    `/kaggle/input/notebooks/<user>/<slug>/`, not `/kaggle/input/<slug>/`
    as the README said. The setup skipped a path without `sbu_results`
    without a message.
  - Now the setup cell raises if a `RESUME_FROM` path is missing or holds
    neither `sbu_results` nor `sbu_checkpoints`. After copying, it prints
    the answers restored per pool and shared file, so the first minute
    of the log shows what was restored.
  - The README notes that a GitHub re-import resets `RESUME_FROM` to
    `[]`.
  - Not specified by the paper; our choice.
- **Seed 42 (planned before the measurements):**
  - S1: pool, ~11 h of the ~13.2 h;
  - S2: rest of the pool (~2 h) + training (375 updates; time on a T4
    with reasoning-length sequences not measured yet);
  - S3: gate + SBU evaluation. 500 answers that now reason, at ~73 s
    each ≈ 10 h. Run 1's SBU evaluation was quick only because the model
    had stopped reasoning.
- **Seeds 123, 456:** ~1.3 h pool + training + ~10 h evaluation each.
- **Not specified by the paper; our choice.** The estimates are updated
  from each session's log.
- **2026-12-16:** these timings come from debugging runs. The new plan's
  per-update and per-check times are taken from the first new run's log.

## One sequence at a time, chunked logits
- **What:**
  - one update = a batch of 8: 4 retain + 4 forget (`batch_size` 8,
    `forget_per_batch` 4, `gradient_accumulation_steps` 1);
  - each sequence runs alone (`micro_batch_size` 1). Its loss is computed
    over chunks of `loss_chunk` (1024) answer positions with
    `torch.utils.checkpoint`, from the transformer's hidden states, so the
    full (sequence × vocabulary) logits never exist;
  - gradient checkpointing stays on;
  - training sequences up to `parameter.max_length` 4608 (the longest pool
    answers are ~4.45k tokens). `model.max_length` (448) stays the MIA
    length, so the eval hash and the shared answers are unchanged.
- **Paper:** each mini-batch contains both retain and forget samples
  (§3.2.2, Alg. 1 line 10): kept at the update level (each forward pass
  holds one sequence).
  - L_CE = 1/|B_R| Σ CE and L_KL = 1/|B_F| Σ KL (Alg. 1 lines 11-12). We
    average over the tokens of each sequence, then over the sequences of
    the update, which matches the per-sample sums. v1 pooled all tokens of
    a sub-batch.
  - Batch size and chunking are not specified by the paper; our choice.
- **Why:** the T4's 15.6 GB cannot hold the logits of a 4.5k-token sequence
  over a 152k vocabulary for the student and the reference.
- **Attention on the T4** (our choice; not specified by the paper):
  - **The problem:** the first Kaggle smoke run ran out of memory (OOM)
    in the memory test. On torch ≥ 2.5, transformers calls sdpa with
    `enable_gqa=True` whenever the mask is None, i.e. one unpadded sequence.
    On CUDA only the flash and math kernels support that. The T4 has no
    flash, so the math kernel materialised 32 heads × L² fp32 scores
    (1.57 GiB for L ≈ 3.6k).
  - **The fix:** `factory.no_gqa_attention_without_flash` makes
    transformers repeat K/V itself on GPUs below sm80, so the
    memory-efficient kernel runs.
  - The per-sequence path (training, dev curve, memory test) only allows
    the flash and memory-efficient kernels: a math fallback fails with
    PyTorch's reason.
  - `loss_chunk` 256 (forget peak 2.1 GB vs 3.6 GB at 1024).
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on Kaggle.
  - **Measured at 8B widths:** one layer, a 4400-token sequence: +2.1 GB
    over the weights; +25 MB per further layer. Expected T4 peak ≈ 10 GB
    of 14.6.
- **Evidence:**
  - tests: chunked losses equal the full-logit losses, and the chunk size
    does not change the gradients;
  - the Kaggle smoke run at c8a8ae8 (T4 x2) ran the memory test and 2
    training updates on real pool answers with no OOM. The peak values
    were not copied out yet.
- **Status:** done.

## Training log columns
- **What:** every `log_every` (10) updates the trainer prints
  `trainer.log_line`: Loss, CE, Forget (KL·T²), λ_F·Forget and the
  fallback count, **all the mean over the same last 10 updates**.
  - CE: retain cross-entropy, mean per answer token, then over the
    update's retain sequences.
  - Forget: KL(student ‖ reference) at temperature T, **already × T²**
    (inside `losses.forget_loss_kl`), mean per KL position, then over the
    update's forget sequences.
  - Loss = CE + λ_F · Forget (λ_F 1.5 is the only factor outside).
- **Before (Run 2's log):** Loss was the mean over the last 10 updates,
  but CE and Forget were the last update's values. So Loss ≠ CE + λ_F ×
  Forget on the printed numbers. Also, T² is inside Forget, so
  "CE + 1.5 · 4 · Forget" counts T² twice.
- **Status:** fixed.

## Fixed training length and the dev curve
- **What:**
  - `parameter.max_updates` 375 (run 1's number of updates): one epoch of
    exactly 375 batches (`MixedBatchSampler` `num_batches`; retain and
    forget cycled). This does not depend on the retain size;
  - every `checkpoint_every` (60) updates, at update 0 and at the end, the
    student's mean per-token log-likelihood of (a) the forget answers and
    (b) the dev answers is recorded (no generation) in `dev_curve.json`;
  - each of those updates' adapters is kept (`update_NNNN/`).
- **Paper:** not specified by the paper; our choice. Alg. 1 has "iterations
  T_max" without a value. Its outer loop repeats memory and parameter
  unlearning T_max times; our orchestrator runs memory unlearning once and
  then trains. That existing difference is unchanged.
- **Why:** the number of updates is chosen on held-out dev data, instead of
  the unjustified 3 epochs, and no longer depends on the retain size.
- **Evidence:** none yet (Run 2).
- **Status:** done (implemented).
- **Superseded 2026-12-16:** the fixed 375 updates and a dev point every
  60 are replaced by automatic stopping with a safety cap
  ([Budget and stopping](#4-budget-and-stopping-automatic)).

## Checkpoint selection rule (fixed before training)
- **What:** `trainer.choose_update(curve)`.
  - Drops are measured from update 0: forget drop(u) = LL_f(0) − LL_f(u);
    dev drop(u) = LL_d(0) − LL_d(u).
  - Choose the earliest u > 0 with forget drop(u) ≥ 90% of the largest
    forget drop, and dev drop(u) ≤ ln(1.05), i.e. dev perplexity up by at
    most 5%.
  - If no update meets the dev condition, report it and take the u with
    the largest forget drop − dev drop. A forget log-likelihood that never
    drops is reported the same way.
  - The CHOSEN checkpoint is evaluated, not automatically the final one. It
    is printed with the curve and saved in the SBU folder
    (`dev_curve.json`), whose name carries it (`sbu_<run>_u<update>`).
  - v3 (answer-token unlearning): the forget drop is on the answer
    content, and the dev condition on the full dev answers (`dev_full`), so
    damage to reasoning counts.
  - The rule is applied on seed 42. Seeds 123 and 456 use the same number
    of updates: `parameter.max_updates` and `eval_update` set to seed 42's
    choice.
- **Paper:** not specified by the paper; our choice.
- **Why:**
  - a rule fixed in advance, so the evaluated checkpoint is not picked by
    looking at test results;
  - the dev condition is a perplexity band: the per-token LL of the model's
    own answers is near zero, so a relative band on LL would be far too
    narrow.
- **Evidence:** unit tests (`test_choose_update`); Run 2 pending.
- **Status:** done (implemented).
- **Superseded 2026-12-16:** `choose_update` now takes the largest forget
  drop among the checkpoints with dev perplexity within +5%
  ([Budget and stopping](#4-budget-and-stopping-automatic)).

## Gate before the full evaluation
- **What:**
  - the first `eval.gate_size` (20) dev questions are generated with the
    evaluated checkpoint (evaluation settings, `gate_generations.jsonl`) and
    compared with their pool answers;
  - **pass:** `<think>` share ≥ 80% and a mean length comparable to the
    original's. Both are reported; the length ratio is judged by us;
  - accuracy is printed for information only;
  - on failure the notebook stops before the test set is touched (`gate.json`
    in the SBU folder).
- **Paper:** not specified by the paper; our choice.
- **Why:** the full evaluation of a model that still reasons costs ~10 h
  (500 answers at ~73 s). Run 1's failure (no reasoning) shows on a few dev
  questions.
- **Evidence:** Run 2 pending.
- **Status:** done (implemented).
- **2026-12-16:** the gate is kept. It now runs only for the chosen
  learning rate: while tuning (`LR_TUNING = True`) the notebook stops after
  the dev curve and the checkpoint choice, before any generation.

## Package versions
- **What:**
  - every stage's `meta.json` records every installed package and its
    version (`packages`, `importlib.metadata`, i.e. pip freeze);
  - on Kaggle the setup cell installs `requirements-kaggle.txt`: exact `==`
    pins, taken from the `packages` of the v2 smoke run at c8a8ae8
    (2026-11-12). They cover what `sbu` and the notebooks import plus the
    numerics stack (transformers 4.57.6, tokenizers, accelerate, peft
    0.21.2, bitsandbytes 0.50.2, datasets, numpy, scipy, scikit-learn, ...).
    Colab still installs `requirements-colab.txt` (ranges).
  - **torch is asserted, never installed:** the file's line
    `# assert torch==2.11.0+cu130` is checked by the setup cell before and
    after `pip install`. A different torch (a new image, or pip pulling one
    in for a pinned package) stops the notebook with a clear message.
    Reinstalling torch would mean a ~2 GB download and a CUDA build that may
    not match the image's drivers.
- **Paper:** not specified by the paper; our choice.
- **Why:**
  - one full run spans several 12 h sessions over weeks: seed 42 alone
    needs 3 sessions, and three seeds exceed a week's quota. Kaggle updates
    its image in between, and with ranges two sessions of the same run
    could train and evaluate with different library versions;
  - run 1's two sessions installed fresh from ranges, and their versions
    were not recorded.
- **Status:** done. Each `meta.json` still records the versions, which
  shows whether a session matched the pins.

## Scope of v2
- **What:** v2 needs MCQ pool answers: notebooks 03 (MedQA) and 04
  (MedMCQA). Not yet adapted:
  - notebook 05 (MedReason, open answers): its pool cell stops with a
    message; v1 runs via `OVERRIDES` (`data.dev_size` 0, v1 parameters);
  - notebook 08 (cross-agent): it has no pool answers, so
    `retain_targets: reasoning` stops it with a clear error.
- **Status:** planned.

## Reset 2026-12-16: current design
Fixed before any new run, the user's decisions (2026-12-16). No number
from Runs 1–3 or arm A is used as evidence here. "Drop" always means the
fall from update 0 of a mean per-token log-likelihood under the student,
teacher-forced on the original model's pool answers: `forget` and `dev`
on the answer content, `dev_full` on the full dev answers.

### 1. Forget target: answer-only
- **What:** the forget KL covers only the answer content after the last
  `</think>` of each forget answer (`factory.answer_content`): the letter
  in `\boxed{}`, the chosen option's text (3+ characters) and "(X)". Never
  the reasoning, never the wrapper shared by every answer. A cut-off
  answer gets its forced answer (`factory.answer_text`). This is the only
  forget target when pool answers exist; `parameter.forget_positions` and
  the pilot arms are removed. Without pool answers (notebooks 05, 08, not
  adapted yet) the v1 prompt input stays.
- **Paper:** §3.2.2 Eq. 3: L_KL = E_{x∈D_F}[KL(p_θ ‖ p_θ0)] on the output
  distribution p(·∣x); which token positions it covers is not specified.
  Our choice: the positions where the model gives its answer to x.
- **Why:** the paper's KL is on the output distribution and never
  mentions the reasoning.
- **Known limitation:** this gives **box-only forgetting**: the fact can
  persist in the reasoning while only the boxed answer changes. The
  reasoning check (`mcq.reasoning_check`, does the reasoning still reach
  the gold answer?) measures it on every evaluated run. We report it as a
  finding: it motivates the multi-agent stage, where a reasoning trace
  passed between agents can carry the fact.
- **Status:** implemented 2026-12-16. **Superseded 2026-12-23** by
  [D18](#d18-forget-target-the-answers-mentions-in-the-reasoning-and-in-the-answer):
  the learning-rate grid (Runs 5–7) showed no selective forgetting with
  this target ([D17](#d17-grid-verdict-no-learning-rate-is-selective-no-evaluation)).
  **Reinstated 2026-12-23** by
  [D19](#d19-run-8-is-not-selective-evaluate-run-6-on-three-seeds): the
  mentions target was not selective either (Run 8), and the answer-only
  target is the evaluated design (forget-loss version 2 again).

### 2. Entropy fallback: confidence-triggered, fires on any option
- **What:** at the answer-letter position (the logit that predicts the
  `\boxed{}` letter, `box_mask`), take the student's softmax over the four
  option letters A–D only. If the top option's probability is **strictly
  above** `parameter.fallback_threshold` (default 0.5), that position takes
  the entropy-maximisation loss −H over A–D instead of the KL, pushing
  towards uniform over the options. Otherwise it takes the KL as before.
  It fires whether the confident option is right or wrong.
  - The forget loss of a sequence = (T²·KL summed over the non-fired
    answer-content positions + (−H over A–D) summed over the fired box
    positions) / the number of answer-content positions. −H is not
    multiplied by T², like the guard below.
  - The trigger is a decision, computed without gradients.
  - Every update logs `fallback_fired / fallback_checked` (box positions
    fired / box positions seen) in the training log and in `training.json`.
- **NaN/inf guard (separate):** a non-finite KL is still replaced by the
  full-vocabulary entropy −H(p_θ), as a crash guard. Its config key is
  renamed `entropy_fallback` → `nan_guard`, so it is not confused with the
  paper's fallback.
- **Paper:** §4.3 calls the entropy fallback critical ("improving test
  accuracy from 78% to 90% and reducing forget accuracy from 80% to 68%",
  MedMCQA) but gives no trigger rule. §3.2.2 states the goal: "maximally
  uncertain rather than confidently wrong", and prefers KL-to-random over
  directly maximising entropy as the main objective (over-unlearning risk).
  The trigger, the position and the A–D restriction are **our
  interpretation**.
- **Why fire on any option:** the paper's goal is uncertainty, not a
  different confident answer.
- **Why A–D only:** entropy over the whole vocabulary would push the box
  towards non-letter tokens; over A–D the box keeps a letter and only the
  choice becomes uncertain.
- **Future work:** a real "I don't know" would need refusal training.
- **Status:** implemented 2026-12-16. Amended 2026-12-21: the empty KL group
  of a box-only answer adds 0 ([D12](#d12-an-empty-kl-group-contributes-0);
  Run 4's bug), and a NaN-guard firing stops the run
  ([D14](#d14-a-nan-guard-firing-stops-the-run)).

### 3. Learning rate (tuned on dev)
- **What:** `parameter.learning_rate`, tuned on the dev set over
  {1e-5, 2e-5, 5e-5}; default 1e-5 (`kaggle.yaml`, the dataclass and the
  trainer). Each rate is its own run (the rate is part of the run id).
  The rate is chosen with the same rule as the checkpoint (entry 4) across
  the three runs, from their dev-curve charts (our extension).
- **Paper:** η appears only as a symbol (Alg. 1); not specified. Our
  choice.
- **Why:** 1e-4 is an outlier for this kind of unlearning. ATU and ALU use
  ~1e-5 (ATU 1e-5 to 6e-5). Flooding Spread reports both 1e-5 and 1e-4,
  so it supports the range but not a single value.
- **Status:** implemented 2026-12-16 (config value; tuning not run).

### 4. Budget and stopping (automatic)
- **What:**
  - a dev check every 10 updates (`checkpoint_every` 10): the forget and
    dev log-likelihoods, forward passes only, no generation; each check
    keeps its adapters (`update_NNNN/`; since 2026-12-20 only the copies
    the rule could still choose:
    [D10](#d10-keep-only-the-adapter-copies-the-selection-rule-could-still-choose));
  - **over-damage halt** (`overdamage_patience` 2): the `dev_full` drop is
    above ln 1.05 (dev perplexity more than +5%) at 2 consecutive checks;
  - **plateau halt** (`plateau_patience` 5, `plateau_epsilon` ln 1.02):
    engages only once some check's forget drop has reached ln 1.05; then
    halts when the best forget drop of the last 5 checks exceeds the best
    of all earlier checks by less than ln 1.02, while the latest check's
    `dev_full` drop is within ln 1.05 (our operationalisation of "improves
    by less than ln 1.02 over the last 5 checks");
  - `max_updates` 800: a far safety cap, not the expected length;
  - a halted run is never trained further: on a re-run the trainer
    recognises the halt from the run's saved dev curve (the same rule on
    the same points), and the notebook records `halted_at` and the reason
    in the results' `dev_curve.json`;
  - **checkpoint selection** after the run (`trainer.choose_update`): the
    largest forget drop among the checkpoints u > 0 whose `dev_full` drop
    is at most ln 1.05 (ties: the earliest). No admissible checkpoint, or
    a forget log-likelihood that never dropped: nothing is evaluated (a
    planned stop);
  - the full evaluation (forget/test/gen accuracy + MIA) runs only at the
    selected checkpoint. Selection uses dev; results are reported on test,
    which is never used for selection.
- **Paper:** Alg. 1 has "iterations T_max" without a value; not specified.
  Our choice.
- **Why:** standard early stopping (Goodfellow, Bengio and Courville,
  *Deep Learning*, §7.8): train while a held-out measure improves, keep the
  best validation checkpoint. Field anchor for the scale: ATU 10 epochs,
  ALU 5–8 epochs (entry 5: 125–250 updates). The earlier fixed "60 updates"
  came from broken runs and does not transfer to a 10× smaller rate.
- **Status:** implemented 2026-12-16.

### 5. Epoch (a reference unit)
- **What:** one epoch = one pass over the forget set = 100 forget / 4 per
  update = **25 updates**. Used only to relate the budget to the field
  anchors; training length is controlled by entry 4.
- **Paper:** not specified; our choice (the usual unlearning convention).
- **Status:** documented.

### 6. Batch: effective 8 (4 forget + 4 retain)
- **What:** one update = 4 forget + 4 retain sequences (1:1;
  `batch_size` 8, `forget_per_batch` 4). Memory forces micro-batch 1
  (`micro_batch_size` 1): each sequence runs and backpropagates alone and
  the update averages them, i.e. effective batch 8 by accumulation.
- **Paper:** each mini-batch holds both retain and forget samples (§3.2.2,
  Alg. 1 line 10); the size is not specified. Our choice.
- **Why:** within the field's range (ATU and ALU 16, MUSE 4). λ_F balances
  the forget/retain mix. Held fixed while only the learning rate is tuned.
- **Status:** unchanged settings, documented 2026-12-16.

### 7. Retain: stratified, `retain_size: 600`
- **Superseded 2026-12-18:** retain is a simple random sample, not a
  letter-stratified draw
  ([D2](#d2-sampling-method-simple-random-sampling-with-checks-no-stratification)),
  and 600 is re-justified by the training budget
  ([D7](#d7-retain-size-600-re-justified-by-the-training-budget)). The
  check below was computed for the stratified draw and is kept as history.
- **What:** `data.retain_size` 600, drawn by `factory.make_splits`
  (`_stratified_draw`) from the eligible pool: the memory pool minus this
  seed's forget set minus the dev set, in the shared `pool_seed` order.
  - **The strata are the answer letter only.** The normalised records have
    no topic or meta_info field (MedQA: id, question, options,
    answer_idx, answer), and MedQA's raw `subject_name` is empty
    ([pool_check.md](pool_check.md)).
  - Each letter keeps its share of the eligible pool: largest-remainder
    quotas, filled by walking the `pool_seed` order, so already-answered
    records come first. Representative in the answer letter by
    construction.
  - Records without `answer_idx` form one stratum (the draw is then the
    first n of the order).
- **Paper:** the size of D_R is not specified (Eq. 3, Alg. 1); D_F ⊆ M
  (§3.2.1). Our choice.
- **Why:** a representative subsample of the retain-eligible pool. The
  full complement would need every pool record answered by the original
  model; 600 needs 52 new pool answers.
- **Representativeness evidence:** the KS test on question length (drawn
  retain vs the rest of the eligible pool) below. The letter balance holds
  by construction and needs no test. The pool itself (the first 2000
  records) is checked in [pool_check.md](pool_check.md).
- **Check result** (2026-12-16, the implemented `make_splits` on
  `kaggle.yaml` and the real MedQA pool; read-only, no generation):

  | Seed | Eligible | Retain A / B / C / D | Share gap (max) | New retain answers | KS on question length |
  |---|---|---|---|---|---|
  | 42 | 1800 | 147 / 156 / 149 / 148 | 0.001 | 52 | D = 0.058, p = 0.13 |
  | 123 | 1800 | 146 / 157 / 149 / 148 | 0.000 | 54 | D = 0.058, p = 0.14 |
  | 456 | 1800 | 148 / 156 / 150 / 146 | 0.001 | 53 | D = 0.053, p = 0.20 |

  - Eligible-pool shares (seed 42): A .246, B .261, C .248, D .246; the
    retain shares match to within 0.001 at every seed.
  - KS: drawn retain (600) vs the rest of the eligible pool (1200),
    question length in characters. There is no evidence of a length
    difference at α = 0.05 for any seed. This does not prove
    representativeness on unmeasured features (topic).
  - New answers are counted against what the earlier pool answered: seed
    42's forget set and the first 650 records of the old pool order (dev
    50 + retain 600). Dev 100 needs none at any seed. Seeds 123 and 456
    also need answers for 60 and 63 of their forget records; that is a
    cost of running those seeds, not of the retain draw.
  - The draw is deterministic: two calls give the same retain set.
- **Status:** implemented 2026-12-16.

### 8. Dev = 100
- **Superseded 2026-12-18:** dev now comes from MedQA's official dev split,
  not from the pool
  ([D3](#d3-dev-set-from-medqas-official-dev-split-unseen)). The size stays
  100, for the reason below.
- **What:** `data.dev_size` 100 (was 50), the first 100 of the
  `pool_seed` order without this seed's forget set; never trained on or
  reported.
- **Paper:** not specified; our choice.
- **Why:** the dev set must be big enough to detect the changes we choose
  between (Ng, *Machine Learning Yearning*, on dev-set size): at 100
  questions one question is 1 point. Honest caveat: an accuracy on 100
  questions still has a standard error of ~3 points; the dev curve uses the
  per-token log-likelihood over every answer token, many more observations
  than 100.
- **Status:** implemented 2026-12-16.

### 9. Test and gen = 200
- **What:** `data.test_size` 200 for test and gen (unchanged).
- **Paper:** size and selection not specified (§4.1); our choice.
- **Why:** the standard error of an accuracy at n = 200 is at most
  √(0.25 / 200) = ±3.5 points (p = 0.5, the worst case).
- **Status:** unchanged, documented.

### 10. QLoRA (hardware)
- **What:** a frozen 4-bit NF4 student with LoRA adapters (r 16, alpha 32)
  and a frozen 4-bit random reference.
- **Paper:** the tuning method is not stated (§3.2.2, Alg. 1 line 13
  updates θ by gradient descent): a **documented difference**.
- **Why:** hardware. The 4-bit student and the 4-bit reference fit on two
  T4s (16 GB each). Full fine-tuning of an 8B model does not: its bf16
  weights alone are ~16 GB, and gradients plus AdamW states add several
  times that.
- **Status:** unchanged, documented.

### 11. Selectivity decision rule (pre-registered)
- **What:** a run is selective when the forget drop is clearly larger
  than the dev drop (answer content) and dev perplexity rises by at most 5%
  (full dev answers). The decision is made from the dev learning-curve
  chart (the notebook's SBU cell: forget, dev and `dev_full` drops, the
  +5% line, the selected and halt updates), not from raw logs.
- **The paper's bar** (MedQA, QF = 100, Table 2, SBU row, checked against
  the arXiv HTML v1 on 2026-12-16; the table is not in our local text
  copy): forget 73.00 ± 1.41, test 92.50 ± 2.12, gen 90.50 ± 0.71,
  MIA AUC 0.552, MIA score 0.8953 ± 0.0181.
  - The figures forget 68% / test 90% are from the **MedMCQA**
    sensitivity study (§4.3), not MedQA.
  - **Inconsistency in the paper, not resolved:** §4.2 says "NPO attains
    the lowest forget (74.00%) but suffers severe generalization collapse
    (gen: 41.67%)", but Table 2's own NPO row is forget 90.00 ± 5.29, gen
    88.33 ± 2.31, and SBU's 73.00 is the lowest forget in Table 2. We do
    not guess where 74.00 / 41.67 come from and do not use them.
- **Paper:** the rule is not specified; our choice.
- **Status:** fixed 2026-12-16, before any new run.

### References to fill
Full references (authors, year, venue, section of the cited setting) for
ATU, ALU, Flooding Spread, MUSE and TOFU: please fill.

## Decisions of 2026-12-18: sampling design, dev source, seeds, Kaggle only
Taken with the user on 2026-12-18 and written here before any code change.
Each entry gives the question, the choice, the reasons, the evidence or
source, and its status. They supersede parts of the 2026-12-16 reset
(#7 retain, #8 dev) and of the "Reasoning pool" entry; those entries say
so.

### D1. Kaggle only
- **What:** every experiment runs on Kaggle (2× T4). The Colab, Vast.ai and
  local multi-GPU configs (`colab_qlora.yaml`, `vastai.yaml`,
  `local_4gpu.yaml`) and every code and doc path for them are removed.
  `local_smoke.yaml` and `scripts/smoke_notebooks.py` stay: they are the
  local pre-push check of the notebooks on a tiny model.
- **Why:** one platform and one config are easier to audit and to describe
  in the thesis.
- **Status:** decided by the user, 2026-12-18.

### D2. Sampling method: simple random sampling with checks, no stratification
- **What:** every set is a seeded simple random sample: the memory pool,
  forget, retain, dev, test and gen. The representativeness checks run in
  the notebook and are saved (D8, D9).
- **Stratified sampling, defined:** partition the whole population into
  non-overlapping groups (strata) that together cover every record, then
  draw a random sample inside each group. Saying "stratified" is only
  meaningful once the groups are named and shown to cover the population.
- **There are no content groups in our data.** Our MedQA copy
  (`openlifescienceai/medqa`: id, question, 4 options, answer) has an
  empty `subject_name` for all 10,178 train questions. The only possible
  partition is the answer letter: A 2,584 / B 2,654 / C 2,557 / D 2,383.
  It records where the correct option was placed, not what the question is
  about. Stratifying by it guarantees letter balance, not coverage of
  medical content.
- **Why simple random sampling is adequate here:**
  1. the lists are complete and every draw is seeded, so every record has
     the same chance;
  2. the samples are large: with the finite-population correction, the
     standard error of a letter share is ±0.9 points for the pool (2,000
     of 10,178) and ±1.4 points for retain (600 of 1,900);
  3. no subgroup must be guaranteed in the sample or reported separately;
  4. the seed-to-seed variation includes forget-set sampling (D5).
- **When to stratify instead:** when a meaningful group, known for every
  record, affects the outcome and the sample is small (for example the
  forget set, n = 100, by USMLE exam step).
- **Future option, not planned:** the original MedQA release
  (`GBaker/MedQA-USMLE-4-options`) has `meta_info` (step1 / step2&3).
  Joining it by question text would give a content stratum.
- **Evidence:** the pool is the first 2,000 records of a randomly ordered
  file. The ids are random UUIDs, question length does not drift with
  file position (Spearman ρ = −0.001), and the pool matches the rest of
  train (letters χ² p = 0.48, question length KS p = 0.77;
  [pool_check.md](pool_check.md)). It is therefore effectively a simple
  random sample. The same checks now run in the notebook (D9).
- **Check result (2026-12-18, the implemented `make_splits` and
  `sbu/eval/sampling.py` on `data/medqa`, seeds 42 / 123 / 456):** no test
  finds evidence of a difference.
  - Train file order: Spearman ρ = −0.004 (p = 0.70); letters across
    blocks χ² p = 0.92.
  - Pool vs rest of train: letters p = 0.48, length KS p = 0.83.
  - Forget vs rest of pool: letters p = 0.93 / 0.98 / 0.21, length
    p = 0.41 / 0.98 / 0.32.
  - Retain vs the rest of the pool it was drawn from: letters
    p = 0.11 / 0.10 / 0.16, length p = 0.21 / 0.31 / 0.17.
  - The largest letter deviation is retain's D share: 21.2% vs 24.5% in
    the pool (seed 42), within chance.
  - Details: [pool_check.md](pool_check.md).
- **Paper:** how the 2,000 memory entries, D_F and D_R are chosen is not
  specified (§3.2.1, §4.1); our choice.
- **Supersedes:** the letter-stratified retain draw of 2026-12-16
  ([Reset #7](#7-retain-stratified-retain_size-600)), and a stratified
  pool considered earlier on 2026-12-18 and dropped for the reasons above.
- **Status:** decided by the user, 2026-12-18.

### D3. Dev set from MedQA's official dev split (unseen)
- **What:** dev = 100 questions drawn at random (`data.pool_seed`) from
  MedQA's official dev split (1,272 questions). Until now dev was 100
  *train* questions: seen by the original model, held out only from
  unlearning.
- **Why:** the dev set chooses the learning rate and the checkpoint, so it
  should come from the same distribution as the test set the results are
  reported on (Ng, *Machine Learning Yearning*, on dev and test sets). The
  paper defines test as "unseen samples from the same distribution"
  (§4.1).
- **Evidence (2026-12-18, read-only on `data/medqa`):** the dev and test
  splits share no question text with train (0 of 1,272 and 0 of 1,273).
  Dev vs test: answer letters χ² p = 0.79, question length KS p = 0.13.
- **Check result (2026-12-18, the implemented split):** the 100 dev and
  200 test questions share no id or question text with train or with each
  other. Dev vs test: letters χ² p = 0.33, length KS p = 0.39. Dev is the
  same for every seed.
- **Caveat:** "unseen" means not in MedQA train. Whether II-Medical-8B's
  own training data included MedQA's dev or test split cannot be verified
  here.
- **Other datasets:** MedMCQA's dev = its validation split minus the test
  sample (the two never overlap). MedReason has no held-out split, so v2
  (`data.dev_size` > 0) raises an error for it.
- **Cost:** ~100 new original-model answers (~2 h on Kaggle).
- **Supersedes:** [Reset #8](#8-dev--100) (dev from the pool). The size,
  100, stays.
- **Status:** decided by the user, 2026-12-18.

### D4. The evaluated checkpoint of every seed: the same rule
- **What:** each seed (42, 123, 456) runs early stopping and chooses its
  checkpoint with the same pre-registered, dev-only rule
  ([Reset #4](#4-budget-and-stopping-automatic)). The learning rate stays
  fixed from seed 42's tuning. The `parameter.eval_update: N` option
  (later seeds reuse seed 42's update) is removed.
- **Why:** a different forget set and initialisation can need a different
  training length. The rule uses dev only, so the test set is never used
  for selection. Reusing seed 42's update number could even fail: a seed
  that halts earlier has no checkpoint N.
- **Status:** decided by the user, 2026-12-18.

### D5. What varies with the seed
- **Varies:** the forget set (100 of the pool); LoRA initialisation, the
  random reference θ₀ and the batch order; generation sampling at
  evaluation.
- **Fixed:** the memory pool, the retain set (D6), dev, test and gen, the
  learning rate (after tuning) and the selection rule (D4).
- **Reporting:** each seed's Original and SBU rows, the paired drop (SBU
  minus that seed's own Original) and the mean ± std of the drops. The
  Original forget accuracy and MIA differ per seed (different forget
  sets); test and gen are the same questions for every seed. With three
  seeds the std is rough, so the per-seed values are reported too.
- **Paper:** "mean ± std over 3 runs"; which seeds and which factors vary
  is not specified (§4.1). Our choice.
- **Status:** confirmed by the user's approval of the plan, 2026-12-18.

### D6. Retain is fixed across seeds
- **What:** every seed uses the same random retain sample: the first 600
  of the `pool_seed` order of the pool, minus that seed's forget
  questions.
- **Why:** the variation the claim is about is which questions are
  forgotten and the training randomness. Retain answers are reused at no
  extra cost; a new retain sample per seed would need ~600 new answers
  (~12 h) each.
- **Stated limitation:** the seed std does not include retain sampling.
- **Status:** decided by the user, 2026-12-18.

### D7. Retain size: 600, re-justified by the training budget
- **History of 600:** set in v2 (commit `1375abd`) from two anchors: the
  cost of the original model's answers (73 s per question; the whole pool
  would take ~38 h), and Run 1's 375 updates × 4 = 1,500 retain draws with
  ~3 passes, like v1's 3 epochs. The second anchor is stale: 375 came from
  a debugging run, and the length is now set by early stopping.
- **The rule now:** retain is used 4 questions per update, so training
  only ever looks at 4 × (number of updates) retain questions. The field
  anchor for the length is 5–10 passes over the forget set (ATU 10, ALU
  5–8; [Reset #5](#5-epoch-a-reference-unit)) = 125–250 updates = 500–1,000
  retain draws. The retain size is set so that each retain question is
  used about once or twice within that budget: 600 random pool questions
  give ~510 with a complete answer (85% complete in the pool), each used
  ~1–2 times.
- **Why not larger:** the textbook retain set is everything except the
  forget set, D \ D_F (here 1,900). Within the budget most of it would
  never be drawn, at a cost of ~1,250 extra answers (~25 h). 1,200 would
  cost ~550 answers (~11 h) for at most one use each.
- **Why not smaller:** the same few questions would repeat many times: a
  risk of overfitting to them, and a narrower reminder of what to keep.
- **Safety:** at the 800-update cap each would be used ~6 times. Early
  stopping is expected long before that, and the dev curve shows
  over-damage.
- **Evidence:** the sample is random and checked in the notebook (letters
  χ², question length KS against the rest of the pool).
- **Cost (checked 2026-12-18):** 0 new answers for any seed, because all
  600 were answered for the earlier runs. With D3, seed 42 needs exactly
  100 new answers (the dev questions). Seeds 123 and 456 then need only
  their own forget answers: 60 and 63.
- **Paper:** the size of D_R is not specified (Eq. 3, Alg. 1); our choice.
- **Status:** confirmed by the user's approval of the plan, 2026-12-18.

### D8. Thesis artifacts are saved
- **What:** every curve and table goes to
  `<results>/<dataset>_<eval hash>/thesis/` (on Kaggle
  `/kaggle/working/sbu_results/...`, kept with every notebook version) as
  CSV plus PNG (300 dpi) and PDF: the sampling checks, each run's dev
  curve and training curves, the learning-rate comparison, the gate and
  the final results per seed. The tables across seeds (per-seed values,
  paired drops, mean ± std) go to `<results>/thesis/`.
- **Status:** decided by the user, 2026-12-18; implemented the same day
  (`factory.thesis_dir`, `results.save_figure` / `save_csv`).

### D9. The sampling checks run in the notebook
- **What:** a notebook section "Sampling design and checks" runs, shows
  and saves the checks for the pool, forget, retain, dev and test, so they
  can be confirmed by eye and cited in the thesis. It replaces the
  one-off computation behind [pool_check.md](pool_check.md).
- **Status:** decided by the user, 2026-12-18; implemented the same day
  (`sbu/eval/sampling.py`, notebook section 1b; numbers in
  [pool_check.md](pool_check.md)).

## Decisions of 2026-12-20: adapter copies, the code workflow
Taken with the user on 2026-12-20 and written here before any code change.

### D10. Keep only the adapter copies the selection rule could still choose
- **In simple words:** every 10 updates the dev check saves a snapshot of
  the trained adapters (`update_NNNN/`). The selection rule
  ([Reset #4](#4-budget-and-stopping-automatic)) later evaluates one of
  them. Kaggle's output disk is small, so only two snapshots are kept: the
  best one so far (the "current champion") and the newest one.
- **What:** after each dev check, `trainer.ParameterUnlearner._prune_updates`
  deletes every `update_NNNN/` folder except two:
  - the best admissible update so far, i.e. `choose_update`'s current
    pick: the largest forget drop with a `dev_full` drop of at most
    ln 1.05, ties to the earliest;
  - the latest check: a resumed run and the smoke test's fallback use it.

  The resume checkpoint `last/` (adapters and optimizer) is unchanged. Only
  curves with `dev_full` are pruned; every curve from `factory.dev_sets`
  has it.
- **Why (measured, Run 3 Kaggle log):**
  - the adapters have 43,646,976 trainable parameters, ~175 MB per copy in
    fp32;
  - `/kaggle/working`, the saved output, is a 20 GB filesystem
    (`/dev/loop2 20G`).

  With a copy every 10 updates, one learning rate keeps ~26 copies
  (~4.5 GB) at 250 updates, and ~81 copies (~14 GB) at the 800-update cap.
  Three rates plus the restored earlier output (~1.4 GB at Run 3's start)
  can fill the disk mid-run. With pruning, a run keeps at most two copies
  (~350 MB) plus `last/` (~0.5 GB).
- **Exact: it changes no result.** The rule picks the largest forget drop
  among the admissible checks. Later checks only add candidates, and a past
  check's admissibility never changes. A copy that is not the best so far
  can therefore never become the final pick.
- **Stated limitation:** checkpoints other than the chosen one cannot be
  evaluated later; for example, an accuracy-at-every-check figure would
  need them. The dev curve (CSV and JSON) keeps every measured number.
- **Paper:** checkpoints are not specified; our choice.
- **Status:** explained to and approved by the user, 2026-12-20.

### D11. Code reaches Kaggle through a reviewed pull request
- **What:** every change goes branch → pull request → CI green (lint and
  tests on Linux) → merge with "Create a merge commit". Squash and rebase
  merges rewrite commit hashes, so they are not used. Kaggle clones
  `main`, and every result records the commit it ran on (`git_commit` in
  `meta.json`).
- **Why:** `main` must always work, because a broken `main` wastes Kaggle
  GPU hours. The pull request runs CI before the code reaches `main` and
  leaves a record of each change. For a one-person project, committing
  straight to `main` would also be common; the user chose pull requests.
- **Status:** decided by the user, 2026-12-20.

### Timing correction (Run 3 Kaggle log)
On the same hardware, 10 updates plus one dev check took ~1,374 s, i.e.
~137 s per update with checks. Speed depends on the hardware, not on the
learning rate, so this timing still holds. At the field-anchored length of
125–250 updates, one learning rate therefore needs ~5–10 h of training.
The earlier estimate of 3–6.5 h (93 s per update) was too low.

## Decisions of 2026-12-21: the NaN-guard bug found in Run 4

Run 4 (Kaggle version 1 of notebook 03: seed 42, learning rate 1e-5;
[experiments.md](experiments.md#run-4)) printed `NaN guard: 6/10`, `9/10`,
`9/10` on its three Step lines. The NaN guard is a crash guard and should
never fire. The cause is a bug, so the run is invalid and its numbers are
not used to judge the learning rate.

**What NaN means.** NaN ("not a number") is a computer's result for an
impossible calculation such as 0 ÷ 0. In training it spreads: every number
it touches becomes NaN. The NaN guard catches a NaN loss and swaps in a safe
one, the full-vocabulary entropy, so the weights stay finite.

**The cause, step by step:**
1. The forget loss of one answer is (T²·KL summed over the answer-content
   tokens that did not fire + −H over A–D at the fired box) ÷ the number
   of answer-content tokens ([Reset #2](#2-entropy-fallback-confidence-triggered-fires-on-any-option)).
2. 28 of seed 42's 100 forget answers have only one answer-content token,
   the box letter. 15 were cut off and end with the forced box; 13 write
   `\boxed{B}` without naming the option after `</think>`. (Counted on the
   stored original-model answers, `factory.answer_content`.)
3. At the start the model is ~99.5% sure of its letter, so the fallback
   fires at every box (`Fallback fired: 40/40`). For those 28 answers, no
   token is left for the KL.
4. The code splits the KL tokens into memory-sized chunks with
   `torch.split`. Splitting nothing gives one empty chunk, not zero chunks.
   The KL of that chunk is a mean over 0 tokens, which is 0 ÷ 0 = NaN.
   The formula intends a sum, and an empty sum is 0.
5. The guard replaced the loss of each such answer with the
   full-vocabulary entropy: "be unsure about every word" instead of "be
   unsure among A–D". The run did not crash, but it was not our design.
- **The numbers match.** With 4 forget answers per update, the chance of at
  least one box-only answer is 1 − 0.72⁴ = 73%; the log shows 24 of 30
  updates (80%).
- **Why it was missed.** Run 3 had no box fallback, so the KL group was never
  empty. The unit tests used answers of several content tokens. The local
  smoke test's tiny model is never confident enough to fire the fallback.
  The Kaggle smoke checklist did not include the guard count.

### D12. An empty KL group contributes 0
- **What:** a chunk list over no tokens is empty (`_chunks` returns `[]`),
  so the KL sum over no tokens is 0, as Reset #2 states. A box-only answer
  whose box fires gets only −H over A–D at that position (÷ 1).
- **Why:** this is the documented formula; the bug was in the code, not the
  design. Fixed at the cause, in one place: the same helper also makes the
  retain and the guard sums safe.
- **Evidence:** the count and the log above; `torch.zeros(1, 0).mean()` is
  NaN; a new unit test with a box-only answer.
- **Status:** decided 2026-12-21 (the user approved the plan).

### D13. The forget-loss version is part of the run id
- **What:** `losses.FORGET_LOSS_VERSION` (2 since D12) is in
  `factory._run_settings`, so the fixed code trains a new run instead of
  reusing Run 4's `medqa_2d5807ba59`. A halted run under the same id would
  otherwise never be trained again. Each run's `settings.json` records the
  version. The learning-rate comparison includes only runs of the current
  version and prints the folders it leaves out.
- **Why:** an invalid run must never be reused or compared with valid ones.
  It stays in the Kaggle output and in the archive, marked invalid.
- **Status:** decided 2026-12-21.

### D14. A NaN-guard firing stops the run
- **What:** if any update since the previous dev check used the NaN guard,
  training stops right after that dev check (`NanGuardFired`), with the
  updates named. The checkpoint and the dev curve are saved first. The guard
  still keeps the weights finite until then.
- **Why:** with D12 the guard should never fire. If it does, the loss is no
  longer the documented design, so we investigate before spending more GPU
  quota. Run 4 trained ~4 hours on a loss we did not design.
- **Status:** decided by the user, 2026-12-21.

### D15. A forget answer without answer content stops before training
- **What:** `factory.build_dataloader` raises, listing the question ids, if a
  forget answer has no box letter after `</think>` (no answer content: the
  forget loss would have nothing to train on). Seed 42 has none. Dev answers
  are not affected: the dev curve sums tokens over all answers, so an empty
  one adds nothing.
- **Why:** we decide with the facts in front of us, and the training loop
  needs no special case.
- **Status:** decided by the user, 2026-12-21.

### Timing (Run 4 Kaggle log)
Measured: 10 updates plus one dev check took ~1,470 s, i.e. ~147 s per
update with checks (100 dev questions instead of Run 3's 50). At 125–250
updates, one learning rate needs ~5–10 h of training. The 100 dev answers
took 2.07 h (74.4 s per question).

## Decisions of 2026-12-23: the learning-rate grid and the forget target

The learning-rate grid of [Reset #3](#3-learning-rate-tuned-on-dev) ran as
Runs 5–7 (seed 42, forget-loss version 2, the answer-only target of
[Reset #1](#1-forget-target-answer-only);
[experiments.md](experiments.md#runs-57-the-learning-rate-grid)). "Drop" is
the fall from update 0, as in the Reset section.

### D16. Finish the grid before any fix
- **What:** Run 5 (1e-5) showed forget and dev getting worse together. The
  other two rates, 2e-5 and 5e-5, ran next with no code change. Any fix was
  decided only after all three.
- **Why:** the grid was pre-registered (Reset #3). Finishing it before any
  change means the method was not changed after seeing one result, and the
  thesis can report the paper's loss at all three rates.
- **Status:** decided by the user, 2026-12-21. Done (Runs 6 and 7).

### D17. Grid verdict: no learning rate is selective, no evaluation
- **What:** by rule [#11](#11-selectivity-decision-rule-pre-registered), no
  rate is selective. None of these checkpoints gets the gate or the full
  evaluation (~11 h on Kaggle). The grid is reported as a finding.
- **Evidence** (the three runs' `dev_curve.csv` / `choice.csv`; drops in
  nats per token, perplexity factor in brackets):

  | Rate | Run | Halted at | Chosen update | Forget drop (content) | Dev drop (content) | Forget drop (full) | Dev drop (full) | Forget letter confidence |
  |---|---|---|---|---|---|---|---|---|
  | 1e-5 | 5 | 40 | 20 | 0.0116 (×1.012) | 0.0069 | 0.0388 | 0.0369 (×1.038) | 0.9954 → 0.9952 |
  | 2e-5 | 6 | 30 | 10 | 0.0120 (×1.012) | 0.0074 | 0.0427 | 0.0407 (×1.042) | 0.9954 → 0.9954 |
  | 5e-5 | 7 | 20 | none | 0.0385 at update 10 | 0.0273 | 0.1166 | 0.1110 (over the limit) | 0.9954 → 0.9919 |

  - **The forget-only part is tiny.** At the chosen updates, forget falls
    0.005 nats more than dev on the answer content. On the full answers the
    two fall almost equally (0.0388 vs 0.0369). The +5% limit, for
    comparison, is ln 1.05 = 0.049.
  - **The user sees no change.** At every checkpoint of all three runs the
    forget box letter is still the top letter for all 100 answers (letter
    rate 1.0), at ≥ 98.4% confidence. The reasoning is not targeted at all.
  - **A higher rate only damages more, faster.** 5e-5 crossed the +5%
    dev limit at its first check.
- **Why no evaluation:** the full evaluation measures accuracy after
  unlearning. With letter rate 1.0 at ~99.5% confidence, forget accuracy
  would stay near the Original's 93% (our expectation, not measured). That
  is ~11 h of GPU quota for a number the dev curve already predicts.
- **Why the result differs from the paper** (interpretation, not tested):
  - the paper does not state which token positions its KL covers, the
    reasoning mode, the learning rate, the training length, the fallback
    trigger, or its gen set ([paper_facts.md](paper_facts.md)), and it
    released no code. Our choices are documented, not the paper's;
  - the box repeats a conclusion the reasoning has already reached. A loss
    on the box and the option name alone works against the whole reasoning
    that leads there;
  - at 99.5% confidence the entropy over A–D is 0.037 nats (its maximum is
    ln 4 = 1.386), so the fallback's push on the letter is very small. The
    Step line's forget loss (~31) is almost all KL on the option-text
    tokens;
  - the KL to a random (near-uniform) target at T = 2 falls fastest by
    flattening the model's whole output distribution, which hits forget and
    dev alike.
- **Status:** decided with the user, 2026-12-23 ("if the current results
  are not good, evaluation on that is a waste of time"). **Amended
  2026-12-23 by [D19](#d19-run-8-is-not-selective-evaluate-run-6-on-three-seeds):**
  the rule's pick of the grid, Run 6 (2e-5, update 10), is evaluated on
  three seeds after all; Runs 5 and 7 stay unevaluated.

### D18. Forget target: the answer's mentions in the reasoning and in the answer
- **What:** the forget loss covers every place in a forget answer where the
  model names its own answer, in the reasoning and after `</think>`
  (`factory.answer_content`). Selected are only the characters that carry
  the answer:
  - every occurrence of the chosen option's text as whole words (3+
    characters, any case, with a plural "s"/"es"), e.g. "Serial nonstress
    tests";
  - the box letter of the final answer (as before, the entropy-fallback
    position) and the letter in any other `\boxed{X}` (drafts inside the
    reasoning);
  - the letter in "(X)", "option X" / "options X" / "choice X", and
    "answer is X" / "answer would (should, must) be X" / "answer: X". Only
    the letter is marked, never the words around it.

  Not selected: the wrapper shared by every answer ("The final answer is
  \boxed{"), general medical words, the other options, a bare letter (an
  "A" can be an article; the "B." of an option list is followed by the
  option text, which is marked anyway), and "X)" or "X:" (they matched
  wrong text such as "hepatitis B, C)"; "Option A:" is already covered).
  The letter X is the model's own boxed answer, right or wrong, as before.
- **Unchanged:** the loss function and every setting. Per sequence:
  (T²·KL summed over the selected tokens that did not fire + −H over A–D at
  the fired box) ÷ the selected tokens; λ_F 1.5, T 2, the retain CE, the
  fallback rule and threshold, the stopping and selection rules. The TIF
  "keep the rest" loss is not added (it would change the loss).
- **Paper:** §3.2.2 Eq. 3 puts the KL on the output distribution p(·∣x) of
  forget queries. Which token positions it covers is not specified
  ([paper_facts.md](paper_facts.md)). Our choice, so this stays the paper's
  loss on a different, documented set of positions.
- **Why:**
  - the user's goal: the user should not see the forgotten answer. Runs
    5–7 changed nothing the user sees (D17), and the answer is written
    throughout the reasoning;
  - **the evidence on seed 42's 100 forget answers** (the stored
    original-model answers, counted with the rules above before coding):
    the chosen option's full text appears 999 times in the reasoning
    (median 6 per answer; only 4 answers never write it in full) and 133
    times after `</think>`. "answer is / would be X" appears 620 times in
    the reasoning, "(X)" 158 times, "option(s) X" 76 times, drafts
    `\boxed{X}` 11 times;
  - **whole words:** matching the option text anywhere (as Reset #1 did,
    after `</think>` only) would also mark it inside other words:
    "Prolactin" in "prolactinoma", "Alcohol" in "alcoholic", "DIC" in
    "orthopedic", and "Continue sertraline" inside "Discontinue sertraline",
    a different option. Whole words drop those (29 such matches over all
    options); a plural "s"/"es" keeps "seizures", "tumors";
  - **the selection through the real code** (`content_items` →
    `encode_answers`, the II-Medical-8B tokenizer, max length 4608), per
    forget answer: min 2, median 44.5, max 296 tokens (6,100 in all, 5,298
    of them in the reasoning), against median 8.5 (842 in all) with the
    answer-only rule. Every answer has selected tokens in the reasoning; no
    answer is box-only (answer-only: 28). The selection is 2.66% of all
    forget answer tokens;
  - **the literature:** answer-only unlearning leaves the fact in the
    reasoning trace (R-TOFU, Yoon et al. 2025; R²MU, Wang et al. 2025).
    Unlearning the whole reasoning damages general reasoning (Le et al.
    2026; REDaCT, Maccoby et al. 2026; also our Run 2 hint, full-answer KL:
    forget 1.50 vs dev 1.55, not selective). Forgetting only the unwanted
    tokens of a forget sample is the token-level approach of TIF (Zhou et
    al. 2026), TokenUnlearn (Wu et al. 2026) and ATWU (Yüce et al. 2026).
- **Known limits:**
  - abbreviations and paraphrases are missed ("PML" for "Progressive
    multifocal encephalopathy (PML)", "NST" for "nonstress tests"). A
    selector assisted by a language model would find them; that would be a
    separate decision;
  - an answer that is a common word is marked at every use of the word,
    also where it describes the case rather than the answer (option
    "Seizure": 56 marks in one answer);
  - **risk stated in advance:** the option-name tokens after the box
    already spread their damage to dev in Runs 5–7, and more of the same
    tokens may spread it too. One run at 1e-5 (~2 h) shows it. If it does,
    the next step is the user's decision.
- **What it changes in the measures:** the dev curve's `forget` and `dev`
  are now the mentions in the whole answer, on both sides, encoded the same
  way (`factory.dev_sets`), so the comparison stays like for like.
  `dev_full` (every answer token) and the +5% limit are unchanged: its
  update-0 value must stay −0.3039.
- **Letters and words measured apart (the user's decision, 2026-12-23):**
  the dev curve also records the letter mentions (`forget_letters`,
  `dev_letters`) and the option words (`forget_words`, `dev_words`) as
  separate measures, from the same forward pass (no extra GPU time). The
  notebook's dev-curve chart shows them in a second panel.
  - **Why:** the letters the model writes in its reasoning ("so the answer
    is B") show the answer to the user, so they stay in the forget loss.
    But the spot "so the answer is __" is the same in every question, so a
    push there may also make the model unsure of its letter in questions it
    should keep. The words ("Trimethoprim") belong to one question. Runs
    5–7 pushed letters and words together, so they cannot say which part
    spreads. The separate measures let this run say it.
  - **A token fact behind it** (the II-Medical-8B tokenizer): the final box
    letter is the token `B`, one of the four A–D tokens the entropy
    fallback uses. In "the answer is B" and "option B" the letter is ` B`
    (with a space), and "(B)" can be one merged token `(B`. So the A–D
    fallback fits only the box; the other letters get the KL·T² like the
    words.
  - Rule #11, early stopping and the checkpoint choice still use `forget`,
    `dev` and `dev_full`. The new measures are for reading, not for
    deciding.
  - A measure with no token in any answer (e.g. no option words at all)
    is left out of the curve, not written as 0: a log-likelihood of 0
    would read as certainty.
- **Where the box comes from:** the `\boxed{}` instruction is in our MCQ
  prompt (`mcq.INSTRUCTION`: "Please reason step by step, and put your
  final answer (the option letter only) within \boxed{}."), the
  II-Medical-8B model card's evaluation protocol. It is not part of the
  chat template, which only marks the user and assistant turns and the
  `<think>` block. The paper does not specify the prompt
  ([paper_facts.md](paper_facts.md)). The parser scores the last box
  letter, so the box letter has to change for forget accuracy to fall.
- **How the selector works, and how good it is:**
  1. It takes the letter in the last `\boxed{}` after `</think>` and that
     option's text from the question.
  2. Text patterns (regular expressions) find the option's words and the
     letter mentions in the whole answer, as character ranges.
  3. The tokenizer's character offsets turn the ranges into token
     positions (`data._content_masks`).
  - **Speed:** 0.7 ms per answer on the CPU (72 ms for the 100), once
    before training.
  - **Precision:** high but not measured on a labelled sample. The matches
    are exact text; 12 random letter mentions checked were all real; the
    whole-word rule removed 29 wrong matches.
  - **Recall:** incomplete. Paraphrases and partial names are missed.
    Matching parts of the option name is no fix: of 2,722 partial-word hits
    outside a full match (72 answers), most were other options or general
    words.
- **Version:** `losses.FORGET_LOSS_VERSION` 3 (part of the run id, D13).
  The new runs never mix with Runs 5–7, and the learning-rate comparison
  leaves out version-2 runs and names them.
- **Status:** the target decided by the user, 2026-12-23 ("select the names
  in the reasoning and the whole answer"). The user checked the preview of
  the marked words (`selector_preview.html`, the first 10 forget answers)
  and agreed with the words, and chose to keep the reasoning's letters and
  measure them apart, 2026-12-23. **Tried in Run 8; not selective. Main
  returns to the answer-only target**
  ([D19](#d19-run-8-is-not-selective-evaluate-run-6-on-three-seeds)).

### D19. Run 8 is not selective; evaluate Run 6 on three seeds
- **What:**
  - **Run 8's verdict:** the answer's-mentions target (D18) at 1e-5 is not
    selective by rule [#11](#11-selectivity-decision-rule-pre-registered).
    Forget and dev fell together (mentions 0.0114 vs 0.0110 at the chosen
    update 10), for the letters and the option words alike, and the box
    letter stayed the top letter of every forget answer
    ([experiments.md, Run 8](experiments.md#run-8-lr-1e-5-forget-target-the-answers-mentions)).
    Following the order fixed before the run (README, "Experiment order"),
    2e-5 and 5e-5 do not run with this target.
  - **The evaluated design:** the answer-only target
    ([Reset #1](#1-forget-target-answer-only), forget-loss version 2, the
    code of Runs 5–7, `6c4470a`). `main` goes back to that code. The D18
    code stays in git at `8001145` (PR #3's merge, the code Run 8 ran),
    and so does its letters/words measure, which only split the mentions.
  - **The evaluated rate and checkpoint:** 2e-5, update 10 (Run 6), the
    pick of the pre-registered rule
    ([Reset #3](#3-learning-rate-tuned-on-dev): the rate is chosen with the
    checkpoint rule, the largest forget drop within the dev limit, across
    the three runs). Run 6: 0.0120 (dev full answers ×1.042); Run 5: 0.0116
    at update 20 (×1.038); Run 7: no checkpoint within the limit.
    `kaggle.yaml` now has `learning_rate: 2.0e-5`.
  - **Three seeds, each fully evaluated, mean ± std**, as the paper reports
    ("mean ± std over 3 runs", §4.1). Seed 42 reuses Run 6's trained
    checkpoint: the restored code gives the same run id,
    `medqa_98c43d5619`, so nothing is trained again. Seeds 123 and 456
    train at 2e-5 and choose their checkpoints with the same rule (D4).
- **Paper:** 3 runs, mean ± std (§4.1). The forget target, the rate and the
  training length are not specified; our choices (above).
- **Why evaluate at all (this changes D17's "no evaluation"):**
  - D17 skipped the evaluation because the dev curve predicts the result.
    That is a prediction, not a measurement. The dev curve scores the
    original model's existing answers (teacher-forced). The evaluation lets
    the model write new answers and counts the correct ones, with the
    paper's metrics (forget, test and gen accuracy, MIA).
  - Standard practice: tune and select on the dev set, then evaluate the
    chosen configuration once on the test set (Goodfellow et al., *Deep
    Learning*, 2016, §5.3 and §7.8; Ng, *Machine Learning Yearning*). The
    rejected settings are not evaluated: D17 stays for Runs 5 and 7, and
    for Run 8. But the chosen configuration is evaluated and reported, also
    when the result is negative.
  - The evaluation also tests our proxy: whether the dev curve predicted
    the accuracies.
- **Why Run 6, not Run 5:** the rule fixed before the runs picks Run 6.
  The margin, 0.0004 nats, is far below the noise, and Run 5 did less
  damage (×1.038 vs ×1.042). The rule is still applied as written, because
  choosing by another criterion after seeing the results is what
  pre-registration prevents.
- **Why the answer-only target, not the mentions (Run 8):** it is the
  closest to the paper (the KL on the output distribution, Reset #1), so
  it gives the reproduction's main result. On the full answers and the box
  letter, Runs 5, 6 and 8 are equally non-selective. Run 8 is reported as
  our extension, with its dev curve.
- **Training length (the user's question, 2026-12-23):**
  - Unchanged: each seed trains with early stopping and takes the largest
    forget drop within +5% dev perplexity
    ([Reset #4](#4-budget-and-stopping-automatic), D4). Run 6's update 10
    is 40 forget sequences, **0.4 of a pass over the forget set**. Seeds
    123 and 456 are expected to stop at a similar length (Runs 5–8 halted
    at 20–40 updates).
  - The field uses two kinds of length rule (read 2026-12-23, arXiv HTML):
    - **Fixed epochs, trajectory reported:** TOFU (Maini et al., 2024):
      "For all four unlearning methods, we optimize the corresponding loss
      for five epochs" (§3.2), learning rate 1e-5 (App. B), and its
      figures mark every epoch (§4, Fig. 5).
    - **Stop on a utility limit, with a cap:** MUSE (Shi et al., 2024): "we
      stop at the first epoch where this condition holds", the condition
      being that utility on the retain set "drops below that of" the
      retrained model; "otherwise, we take a checkpoint from the 10th
      epoch" (§5.1); learning rate 1e-5.
    - WMDP (Li et al., 2024) grid-searches the number of updates over
      10–1000 (App. B.6.4), with no stated selection criterion.
  - **Ours is MUSE's kind.** MUSE's limit is a model retrained without the
    forget set. That is impossible here: II-Medical-8B was trained on these
    datasets, and retraining it is far beyond our hardware. So our limit
    is relative to the original model, +5% dev perplexity. That number is
    our choice, not a field standard. The dev curves give the trajectory
    (TOFU's kind of figure) on the likelihood measure.
  - **Limitation:** the runs stop after under one pass over the forget set
    (TOFU 5, MUSE up to 10), because the damage limit is reached first. We
    cannot rule out that forget and dev would separate later. We can only
    say that they had not by the limit.
- **Cost:** seed 42, the gate and the evaluation, ~11–12 h. Seeds 123 and
  456: the original model's answers to their new forget questions
  (~1–2 h), training (~2 h) and the evaluation (~11 h), ~14–15 h each.
  About 40 h of Kaggle in all (the quota is 30 h a week).
- **Status:** decided by the user, 2026-12-23 ("lets go with run 6. lets go
  with full 3seeds wvaluation as in the paper"). Code done 2026-12-24: the
  forget-target code restored from `6c4470a`, `learning_rate: 2.0e-5`, a
  test that the config gives Run 6's run id; tests, lint and the local
  smoke test pass. Seed 42 evaluated 2026-12-25 (Run 9: forget 93.0 before
  and after; no paired test significant). Seeds 123 and 456 wait: the user
  first has the paper's literal forget input tested (D23, D24). Replaced
  2026-12-28 by D36: the three seeds run stage 2's design; Run 9 stays the
  no-memory result.

### Timing (Runs 5–7 Kaggle logs)
Early stopping halted every run at 20–40 updates, so one rate took 1.4–2.3 h
of Kaggle time in total (Run 5 2.29 h, Run 6 1.66 h, Run 7 1.44 h), not the
~5–10 h estimated from 125–250 updates. Training with dev checks took
~145–170 s per update. The pool, test and gen answers were restored, so no
answers were generated.

### References to fill (2026-12-23)
Full references (title, venue) for R-TOFU (Yoon et al. 2025), R²MU (Wang et
al. 2025), Le et al. 2026, REDaCT (Maccoby et al. 2026), TIF (Zhou et al.
2026), TokenUnlearn (Wu et al. 2026) and ATWU (Yüce et al. 2026): please
fill.

## Decisions of 2026-12-24: the paired test and the thesis scope

### D20. McNemar's paired test per seed
- **What:** for each seed and each evaluated split (forget, test, gen):
  - the Original's and SBU's answers are paired by question id. Both
    answer the same questions: that seed's forget set, and the fixed test
    and gen sets;
  - b = right before and wrong after; c = wrong before and right after.
    Correctness is the headline accuracy (parser v2);
  - the exact two-sided McNemar test: a binomial test of b out of b + c
    with p = 0.5 (`scipy.stats.binomtest`). No discordant pair
    (b + c = 0) gives p = 1;
  - Holm's correction over the three splits of a seed (three tests per
    seed);
  - reported next to mean ± std: n, b, c, p and Holm's p per seed and
    split (`thesis/paired_tests_<dataset>_qf<qf>.csv`, from
    `sbu/eval/significance.py` in the notebook's aggregation cell).
- **Paper:** mean ± std over 3 runs only (§4.1), no significance test. Not
  specified by the paper; our addition.
- **Why:**
  - mean ± std over three runs describes the spread. It does not say
    whether a change is more than chance. With 200 questions an accuracy
    has up to ±3.5 points of noise
    ([Reset #9](#9-test-and-gen--200)), and the expected result is a small
    change or none;
  - a paired test uses the fact that the same questions are answered
    before and after: only the questions whose correctness changed
    count. That is McNemar's test (McNemar, 1947), the test recommended for
    comparing two classifiers on one test set (Dietterich, 1998);
  - the exact (binomial) form, because b + c can be small; the chi-square
    approximation needs larger counts;
  - Holm's procedure (Holm, 1979) keeps the chance of any false
    "significant" among a seed's three tests at 5%, without assuming the
    tests are independent, and it is never weaker than Bonferroni;
  - the paper is not unusual here: a survey of NLP papers found
    significance tests often missing (Dror et al., 2018).
- **Not tested across seeds:** three seeds are too few for a test of the
  mean. The per-seed tests and the spread are reported together.
- **Computed for every seed present,** from the stage folders
  (`original/` and `sbu_<run>_u<update>/` `metrics.json`), so seed 42,
  evaluated before this code, is covered by a later session's aggregation.
- **Status:** decided by the user, 2026-12-24 ("Yes, add it").

### D21. Thesis scope
- **What:**
  - **Seeds:** 42, 123 and 456, each fully evaluated (D19).
  - **The multi-agent extension is future work, not run.** To be confirmed
    once seed 42's measured forget accuracy is in.
  - **Data and size:** MedQA, QF = 100, SBU only. Not in scope: MedMCQA
    and MedReason (notebooks 04 and 05), QF = 1000, and the baselines (GA,
    NPO and the others; not implemented). These are stated as limitations.
- **Paper:** three datasets, QF 100 and 1000, and baselines (§4, Table 2).
  The multi-agent setting is not in the paper; it was our planned
  extension.
- **Why (multi-agent):** the planned experiment
  (`sbu/eval/cross_agent_backflow.py`, notebook 08) starts from a
  Coordinator that SBU unlearned and that "can't answer a forget-set
  question locally". The Coordinator therefore delegates to a Worker that
  was never unlearned, and the experiment measures whether the Worker's
  answer leaks back (channels C1, C2, C5). In every parameter run (Runs
  5–8) the unlearned model still gives the same boxed answer to all 100
  forget questions (letter rate 1.0, top-letter probability ≥ 0.98). The
  first phase's premise does not hold, so a leak-back could not be told
  apart from never having forgotten. Single-agent forgetting has to work
  first. The code stays in the repository and is described as future work.
- **Why (data and size):** the thesis is due in 1–2 months, and the Kaggle
  quota is 30 h a week. The three seeds on MedQA alone take ~40 h.
- **Check:** the user confirms with their supervisor whether the thesis
  proposal promised the multi-agent part.
- **Status:** decided by the user, 2026-12-24. Confirmed by the user on
  2026-12-25 after seed 42 (Run 9: forget 93.0 before and after): the
  multi-agent part stays future work until a clean single-agent result
  exists.

### D22. The training length and the stopping rule: the defence
- **The question (the user's, 2026-12-24):** is the result a finding, or
  did the runs stop too early? Seed 42 is evaluated at update 10: 40
  forget sequences, 0.4 of a pass over the forget set.
- **How the field sets the training length** (read 2026-12-24 in the
  arXiv HTML; the quotes are verbatim):
  - **Fixed length, trajectory plotted:** TOFU (Maini et al., 2024). "For
    all four unlearning methods, we optimize the corresponding loss for five
    epochs" (§3.2), "an effective batch size of 32" and "a learning rate of
    10−5" (§3.2). Its figures mark every epoch ("the relative size of the
    markers indicates the epoch of unlearning", Figs. 5–6); no epoch is
    selected. It also reports that "the models that achieve high forget
    quality become unusable" and "Even continuing to unlearn for more
    epochs does not help" (§4).
  - **Stop on a utility limit, with a cap:** MUSE (Shi et al., 2024). "if
    the utility (i.e., KnowMem on D_retain) of a model undergoing unlearning
    drops below that of f_retrain within 10 epochs of unlearning, we stop at
    the first epoch where this condition holds; otherwise, we take a
    checkpoint from the 10th epoch" (§5.1); "a constant learning rate of
    10−5 and a batch size of 32" (App. B.2). Its Table 4 ("Optimal epochs
    or α's for each unlearning method") shows the rule stopping GA and NPO
    at epoch 1 on both corpora.
  - **A grid over the length:** WMDP (Li et al., 2024) searches the number
    of updates over [10, 50, 100, 500, 1000] (App. B.6.4) and states no
    rule for choosing.
  - **A target-based stop** (stop once the model behaves like a model
    retrained without the forget set; TOFU's forget quality is a KS-test
    p-value against such a model) **is impossible here:** II-Medical-8B was
    trained on these datasets, and retraining it is far beyond our hardware
    (D19).
- **Ours is MUSE's kind,** with a selection step:
  - stop on a utility limit, dev perplexity on the full answers +5% at two
    consecutive checks ([Reset #4](#4-budget-and-stopping-automatic)), with
    a cap of 800 updates;
  - among the checkpoints within the limit, take the largest forget drop
    (`trainer.choose_update`).

  The limit is relative to the original model, because there is no
  retrained model. +5% is our number, fixed before running.
- **The length in updates** (derived from the quoted settings; not stated
  by the papers):
  - TOFU: with batch 32 and 5 epochs, its 1%, 5% and 10% forget sets (40,
    200 and 400 of its 4,000 question-answer pairs) take about 10, 35 and
    65 updates.
  - MUSE: its epoch-1 stops are one pass over the forget set.
  - Ours: Runs 5–8 stopped at 20–40 updates, inside that range. Our number
    of passes over the forget set is smaller (0.4–1.6; TOFU 5), because an
    update holds 4 forget sequences, not 32 (GPU memory,
    [Reset #6](#6-batch-effective-8-4-forget--4-retain)).
  - The SBU paper states no learning rate, epochs or T_max
    ([paper_facts.md](paper_facts.md)).
- **The rule's sensitivity to the 5%** (the recorded dev curves;
  `scripts/stopping_analysis.py`, `docs/figures/stopping_sensitivity.csv`).
  Each cell: the chosen update, then the forget / dev drop in the answer
  content's mean log-likelihood per token (Run 8: its own target, the
  answer's mentions).

  | Limit (dev perplexity, full answers) | Run 5 (1e-5) | Run 6 (2e-5) | Run 7 (5e-5) | Run 8 (1e-5, mentions) |
  |---|---|---|---|---|
  | +3% | u10: 0.0040 / 0.0025 | none | none | none |
  | **+5% (pre-registered)** | u20: 0.0116 / 0.0069 | **u10: 0.0120 / 0.0074** | none | u10: 0.0114 / 0.0110 |
  | +10% | u40: 0.0311 / 0.0229 | u20: 0.0295 / 0.0213 | none | u20: 0.0279 / 0.0265 |

  - At every chosen checkpoint the forget box letter stays the top letter
    for all 100 answers, at ≥ 0.990 confidence (0.995 at update 0).
  - So the conclusion (not selective; what the user sees does not change)
    does not depend on the 5% within 3–10%.
  - Caveat: the +10% picks are bounded by the recorded curves, because
    every run halted at the +5% rule.
- **Did the runs stop just before forgetting began? The curves say no**
  (`docs/figures/tradeoff.png`):
  - **The full answers:** forget and dev fall together at every checkpoint
    of every run. The forget drop is 1.04–1.05× the dev drop.
  - **The answer content (where the loss acts):** the ratio shrinks as
    training goes on, from 1.6× to 1.36× in Run 5, 1.62× to 1.24× in Run 6,
    and 1.41× to 1.19× in Run 7. Longer training made it less selective,
    not more.
  - **The furthest point:** Run 7 at update 20. At 5e-5 that is roughly the
    weight movement of 50 updates at 2e-5, since Adam's step scales with the
    rate. Dev perplexity on the full answers was ×1.216, the forget letter
    confidence 0.984 and the letter rate 1.0.
- **Why forget and dev fall together: the forget set is random.** This is
  our interpretation, supported by the literature:
  - our forget set is a simple random sample of the MedQA pool (D2): the
    same kind of question as dev and test;
  - Mavrothalassitis et al. (2025, NeurIPS) show for gradient-ascent-type
    methods: "For random forget sets, this dependence means that degrading
    forget set metrics (which, for a retrained model, should mirror test
    set metrics) inevitably harms overall test performance" (abstract). The
    argument is about the data, so we expect it to hold for our forget loss
    too. That is our reading, not their claim;
  - Zhao et al. (2024, NeurIPS): the entanglement of the forget and retain
    sets is one of two key factors of how hard unlearning is (abstract);
  - Chen et al. (2026, ICML): the hardness is measured by the similarity of
    the forget and retain data, and it "informs users when retain utility
    degradation is unavoidable, i.e., both objectives cannot be improved
    simultaneously, and stopping should be considered" (abstract);
  - a consequence for the discussion chapter:
    - a model retrained without the 100 questions would answer them about
      as well as unseen ones;
    - our Original already scores forget 93.0 vs test 89.5, with MIA AUC
      0.49 (Run 4's Original table);
    - the paper's forget 73.0 with test 92.5 (Table 2) therefore asks for
      suppression of chosen questions, a stricter goal than behaving like a
      retrained model.
- **Checked and not used** (claims from another assistant's answer, found
  unsupported on 2026-12-24):
  - that TOFU selects the epoch with the best forget quality: it fixes 5
    epochs;
  - that WMDP picks the largest forget drop with MMLU kept: no rule is
    stated;
  - that NPO shows that divergence losses collapse: NPO's "catastrophic
    collapse" concerns methods "mostly based on gradient ascent (GA)"
    (abstract), not a KL to a random reference.
- **Limitation (as in D19):**
  - no accuracy was measured after long training;
  - the curves are teacher-forced log-likelihoods on the original model's
    answers.

  A measured check would close it: Run 6's setting trained on to 125
  updates (5 passes, TOFU's 5 epochs), then forget and test accuracy,
  ~10 h of Kaggle. It is the user's decision, to be taken after seed 42.
- **Status:** written 2026-12-24 for the defence (the user's question; plan
  approved). The method and the rule are unchanged. `choose_update` takes
  an optional limit for this analysis only (default +5%).

### References (D22)
- Maini, Feng, Schwarzschild, Lipton, Kolter (2024). TOFU: A Task of
  Fictitious Unlearning for LLMs. arXiv:2401.06121.
- Shi et al. (2024). MUSE: Machine Unlearning Six-Way Evaluation for
  Language Models. arXiv:2407.06460.
- Li et al. (2024). The WMDP Benchmark: Measuring and Reducing Malicious Use
  With Unlearning. arXiv:2403.03218.
- Zhang, Lin, Bai, Mei (2024). Negative Preference Optimization: From
  Catastrophic Collapse to Effective Unlearning. arXiv:2404.05868.
- Mavrothalassitis et al. (2025). Ascent Fails to Forget. NeurIPS 2025.
- Zhao, Kurmanji, Bărbulescu, Triantafillou, Triantafillou (2024). What
  makes unlearning hard and what to do about it. NeurIPS 2024.
- Chen et al. (2026). How Hard Can It Be? Hardness-Aware Multi-Objective
  Unlearning. ICML 2026.

Author lists marked "et al." and the NPO and TOFU author lists: please
check against the papers before citing.

## Decisions of 2026-12-25: the gap to the paper

### D23. Why the paper's numbers are not reproduced
- **What we measured (Run 9, seed 42; [experiments.md](experiments.md#run-9-seed-42-the-full-evaluation-of-run-6)):**
  - Original: forget 93.0, test 89.5, gen 66.5, MIA AUC 0.493;
  - SBU (Run 6, update 10): 93.0, 86.5, 65.5, 0.493;
  - no paired test is significant (D20).
- **What the paper reports** (arXiv HTML, read 2026-12-25; the table
  values verbatim, also in [paper_facts.md](paper_facts.md)):
  - Table 2, MedQA, QF = 100: "Origin" forget 89.33, test 91.00, gen
    87.33, MIA AUC 0.637; "Ours" 73.00, 92.50, 90.50, 0.552.
  - Table 1: II-Medical-8B on MedQA, 78.39 without memory and 88.00 "+
    Memory".
  - Table 6: "w/o Mem" (the parameter pathway only) forget 74.33, test
    91.00; "Mem-Only" forget 85.67.
  - Not stated:
    - whether retrieved memories are in the prompt when forget, test and
      gen accuracy are measured;
    - whether the model reasons, and the decoding;
    - the learning rate, epochs, iterations and batch size;
    - LoRA or full fine-tuning;
    - the MIA's member and non-member data;
    - what "memory accuracy" (Table 4) means.
- **The differences we can identify.** Each item says what is a fact and
  what is our interpretation.
  1. **The answer protocol.**
     - Fact: without memory the paper measures 78.39 on MedQA. The model
       card (reasoning + `\boxed{}`) reports 87.8, and we measure 89.5
       (strict 75.5: cut-off answers count as wrong).
     - Interpretation: the paper does not evaluate as we do. A strict-like
       protocol would fit its number, but that is a hint, not proof.
  2. **Memory in the prompt.**
     - Fact: "The integration of external memory improves performance
       across all benchmarks" (§4.1, Table 1). The baselines "only modify
       LLM parameters while leaving the memory bank unchanged, allowing
       privacy leakage to persist through retrieval" (§4.2).
     - Ours: no retrieval during evaluation.
     - Interpretation: the paper's Origin test (91.00) is at the
       with-memory level of Table 1 (88.00).
  3. **The forget loss's input.**
     - Fact: Eq. 3 puts the KL on "the model's distribution on forget
       queries" (§3.2.2), and Alg. 1 line 12 sums over x ∈ B_F, with no y.
     - Ours: the model's own answer content (Reset #1, our choice).
     - The literal reading, the KL on the query (the code's v1 forget
       input), ran only in Run 1. Run 1 is debugging and confounded: lr
       1e-4, short retain answers that stopped the model reasoning, and a
       fallback that never fired.
     - Interpretation: the paper's literal forget input has not been
       tested cleanly. That is D24.
  4. **Where the gap is.**
     - Fact: in the paper the parameter pathway alone takes forget from
       89.33 to 74.33 (Table 6, "w/o Mem"). Ours leaves it at 93.0.
     - Interpretation: the gap is in the parameter pathway (its input, its
       training or the evaluation), not in the memory pathway.
  5. **QLoRA.**
     - Fact: the paper states neither LoRA nor full fine-tuning (§3.2.2,
       Alg. 1). We use QLoRA, rank 16 ([QLoRA](#10-qlora-hardware)).
     - Interpretation: QLoRA is unlikely to be the main cause. The adapters
       did change the model a lot (Run 7: dev perplexity ×1.22), just not
       selectively. Full fine-tuning of 8B does not fit the T4s, so it
       cannot be tested here.
  6. **MIA.**
     - Fact: the paper's Origin AUC is 0.637 and ours 0.493. Our members
       are the forget set and our non-members the test set; the paper does
       not say what it uses.
     - Interpretation: our original model already shows no membership
       signal. So the paper's main gain, MIA score 0.727 → 0.895, cannot
       show here.
  7. **The paper's internal inconsistencies** (fact):
     - NPO's forget is 74.00 in §4.2 but 90.00 in Table 2;
     - §4.3 calls Table 5's MIA scores (0.9960 vs 0.9920) "utility".
- **Consequence:**
  - An exact reproduction is not possible from the paper's text.
  - What we can claim: a faithful reproduction of what the paper
    specifies, with every unspecified choice documented and tested. The gap
    is reported as a reproducibility finding.
  - The next test stays inside the paper's specification: the literal
    forget input (D24).
  - An evaluation with memory in the prompt (Table 6's setting) is a later
    option, decided by the user after D24.
- **Amendment 2026-12-28 (after Runs 10 and 11: readings A and B with
  memories, neither selective).** The two causes we can identify. Each item
  says what is a fact and what is our interpretation.
  1. **The original model's weights hold no forget-specific trace.**
     - Fact (ours): Run 9's Original answers forget 93.0 and test 89.5
       with reasoning; zero-shot (D26) forget 0.63 and dev 0.6486 at update
       0 of Runs 10 and 11; MIA AUC 0.493. The paper's Origin AUC is 0.637
       (Table 2), so its original model does show a membership signal.
     - Fact (the II-Medical-8B model card,
       https://huggingface.co/Intelligent-Internet/II-Medical-8B, read
       2026-12-28): under "2. Synthetic Medical QA Data with QwQ (225,700
       samples)" it lists "MedQA: 10,000 samples" (linked to
       `bigbio/med_qa`); its SFT used "Learning-Rate: 5e-5." and "Number Of
       Epoch: 8.", then DAPO. It does not state the MedQA split, or how the
       QA data were generated. It decontaminated "using 10-grams with the
       evaluation datasets", then with s1k's fuzzy matching "with threshold
       90%". (Its listed parts sum to 681,786, not the stated "555,000
       samples".) Our MedQA train split has 10,178 records.
     - Interpretation: the forget questions may or may not have been in
       its training data. Either way the model treats them like unseen
       questions, so unlearning has nothing forget-specific to remove: a
       forget accuracy drop can only come from damage that also reaches
       similar unseen questions (dev).
  2. **Readings A and B put the KL on the question or memory text, not on
     the answer.**
     - Fact: the KL fell 93% (Run 10) and 91% (Run 11), while zero-shot
       forget accuracy moved by one question (63 → 62, 63 → 64) and the
       forget box confidence stayed ≥ 0.998.
     - Fact: Runs 5–9 put the loss on the answer (the fallback fired at
       every box), and forget and dev moved together (D22).
     - Interpretation: moving the loss to the answer does not help while
       cause 1 holds.
  3. **QLoRA (point 5) stays open.** Fact: the paper updates θ (§3.2.2,
     Alg. 1 line 13; LoRA appears only in its baselines). Run 11's retain
     CE stayed at 0.31–0.32, so the adapters kept the retain answers.
     Interpretation: a possible contributing cause, not testable here
     (full fine-tuning of 8B does not fit 2× T4).
  - **Consequence:** the user's decision (2026-12-28): first re-encode the
    stored memories into the model, as the paper's §1 describes memories
    being "re-encoded into the model during subsequent updates" and as
    TOFU fine-tunes on its facts before unlearning them, then check (~3 h)
    whether the forget memories now leave a trace. This is our
    construction, not the paper's experiment (D33, written before any
    code).
- **Status:** written 2026-12-25, the user's question ("why we couldnt get
  the same results of the sbu? ... without changing what they specified
  the loss function and all can we improve this more"). The plan was
  approved.

### D24. The paper's literal forget input: the KL on the forget query
- **What:** a config switch `parameter.forget_input` with three values.
  - "answer" is the default and what Runs 5–9 used (Reset #1).
  - "query" (reading A) makes each forget sequence the forget query alone:
    the chat prompt up to the assistant header, without any answer. The
    forget loss is then KL(p_θ ‖ p_θ0) at T = 2, times λ_F T², over every
    position of that query. This is the code's v1 forget input
    ([Forget KL tokens v1 → v2](#forget-kl-tokens-v1--v2)).
  - "record" (reading B, added 2026-12-25 with D25) makes each forget
    sequence the forget item's stored memory text, exactly as in the store
    ("Question: … Answer: …"): plain text, the KL on all its positions.
    `D_F ⊆ M` (§3.2.1) says the forget set is a set of memories. In our
    store a memory holds the question and its correct answer.
  - Unchanged: the loss (Eq. 3), λ_F = 1.5, T = 2, the random reference,
    and the retain loss on the original model's complete reasoning answers
    (v2), so the model keeps reasoning. The learning-rate grid {1e-5, 2e-5,
    5e-5}, early stopping, the selection rule (Reset #3, #4), the dev curve,
    the gate and the evaluation are unchanged too. The dev curve still
    measures the answers, which is where forgetting has to show.
  - **The entropy fallback cannot fire.** Our trigger sits at the answer's
    box letter (Reset #2), and a query has no answer. The NaN guard stays.
    The paper does not specify its fallback's trigger, so this is a stated
    limitation of the variant.
  - Run ids: "query" is part of the run settings, so it starts new runs.
    The default is left out of the hash, so every existing run id stays the
    same (Run 6's `medqa_98c43d5619`).
  - The notebook's learning-rate comparison only compares runs with the
    same forget input. A "query" comparison is saved as
    `lr_comparison_query`. Each `settings.json` records `forget_input`.
- **Paper:** "making the model's distribution on forget queries
  intentionally non-informative" and L_KL^{D_F} = E_{x∈D_F}[KL(p_θ ‖ p_θ0)]
  (§3.2.2, Eq. 3). Alg. 1 line 12 sums over x ∈ B_F, with no y, while the
  retain line 11 has (x, y). The paper does not say which positions of x
  the KL covers. Every position is the plainest reading of "the output
  token distributions ... on forget queries", and it is our choice among
  the readings.
- **Why:**
  - D23, point 3: the paper's literal forget input has never been tested
    cleanly. Its only run, Run 1, was debugging (lr 1e-4, short retain
    answers that made the model stop reasoning, a fallback that never
    fired), and its numbers are not used.
  - It stays inside the paper's specification: same loss, same
    hyperparameters, a different reading of an unspecified detail. So the
    result answers the user's question, "without changing what they
    specified ... can we improve this", either way.
  - Earlier we worried about it ([Forget KL tokens v1 → v2](#forget-kl-tokens-v1--v2)):
    a KL over question text may push the model towards uncertainty on
    medical questions in general. The dev curve and the stopping rule
    measure exactly that.
- **How it is judged** (fixed before running):
  - the same rule as Runs 5–8 (Reset #11): a rate is selective if forget
    falls clearly more than dev, with dev at most +5% perplexity on the
    full answers;
  - D22's trade-off figure, with the query runs drawn next to Runs 5–8;
  - the forget box-letter confidence.
  - A selective rate gets the gate and the full evaluation (~11 h), then
    seeds 123 and 456. If no rate is selective, the variant is reported as
    a second faithful reading that does not reproduce the paper.
- **Status:** planned with the user, 2026-12-25 (plan approved). "query"
  is coded and checked: tests, lint, and the smoke test's query check.
  "record" and the memory context follow with D25 (the user's decision,
  2026-12-25: "Both A and B").
  2026-12-27: "query" with memories at 1e-5 is not selective (Run 10).
  The user confirmed "record" as written, without the fallback (D31).
  2026-12-28: "record" with memories at 1e-5 is not selective either (Run
  11: the KL fell 91%, zero-shot forget 63 → 64, no checkpoint met D26's
  rule). The causes are D23's amendment. The other rates (2e-5, 5e-5) of
  both readings wait: the user chose to re-encode the memories first (D33).

### D25. Mirror SBU's agent: memory in training and in evaluation
- **The user's decisions, 2026-12-25:**
  - memory in the training prompts too;
  - test both forget readings, A (the query) and B (the stored memory),
    after D24;
  - all four of Table 6's conditions for seed 42;
  - seeds 123 and 456 later, with Table 2's two conditions.
- **Paper:**
  - "This order ensures that parameter optimization operates on a clean
    retrieval context, preventing gradients from re-encoding the target"
    (§3.2.3), and "the parameter update occurs on a sanitized retrieval
    context" (§1). So the training prompts carry retrieved memories.
  - "The integration of external memory improves performance across all
    benchmarks" (§4.1, Table 1).
  - Table 6 compares Ours, "w/o Mem (parameter-level unlearning only)" and
    "Mem-Only (memory unlearning with frozen parameters)".
  - Not stated:
    - the prompt format;
    - the retrieval query;
    - which tokens of a prompt with context the KL covers;
    - whether the MIA texts carry memory.
- **What changes**, only when the new switch `memory.in_prompt` is true (the
  default false keeps every earlier run and evaluation folder):
  1. **The agent prompt** (`factory.context_prompt`): the top-5 memories
     retrieved for the question, then the question. The format is
     `sbu/agent.py`'s ("Relevant context:", numbered memory texts, a blank
     line). The retrieval query is the question stem, as the memory pathway
     check already does. Both are our choice.
  2. **Two memory states, computed once per run** and saved under the
     evaluation folder (`retrieval_full.json`, `retrieval_clean.json`:
     the retrieved memory ids and texts per question):
     - "full": the agent's store before unlearning;
     - "clean": a second store built the same way, on which the memory
       pathway (`MemoryUnlearner.unlearn`, the forget ids) has run. This
       is Mem-Only's memory. The run's own Step A then cleans the agent's
       store in the same way. The retrieval check after Step A compares
       live retrieval with `retrieval_clean.json`.
  3. **Training** (the parameter pathway after Step A):
     - retain prompts carry the clean context. Retain targets stay the
       original model's pool answers, generated without memory: an
       approximation we state, because regenerating the 850 pool answers
       with memory would cost ~15 h;
     - the forget input (D24):
       - "query" (A): clean context + the forget query. The KL covers the
         query's positions (from the question to the assistant header),
         not the retrieved memories, which are not forget data. That is our
         choice;
       - "record" (B): the forget item's stored memory text exactly as in
         the store ("Question: … Answer: …"), as plain text without the
         chat template, with the KL on all its positions. It has no
         context: it is the memory itself;
       - "answer" (C): clean context + query + pool answer, the loss on the
         answer content (as before).
     - The dev curve's forget and dev answers carry the clean context too.
  4. **Evaluation stages** (forget, test and gen accuracy, MIA):
     - "original": the original model, full memory (Table 2's Origin);
     - "mem_only": the original model, clean memory. Answers whose prompt
       did not change are reused from "original" (`judge.merge_generations`,
       same id and prompt hash);
     - "sbu": the unlearned model, clean memory (Ours).
     - **w/o Mem** is its own run, `memory.unlearn: false`: no memory
       pathway, training and evaluation with the full memory, labelled
       "SBU w/o Mem". It is trained at the chosen rate with the same
       stopping rule.
     - MIA stays as before (loss on the chat question + answer text, no
       memory), so it is the same for "original" and "mem_only".
     - **Memory types:**
       - The memory pathway handles all four of the paper's types: raw
         memories, summaries, reflections and knowledge-graph nodes. It
         keeps the dependency graph and reference counts and runs the six
         steps (`sbu/memory/unlearner.py`).
       - The QA memory holds only the 2,000 raw question+answer entries
         ("The memory system stores 2000 entries", §4.1), so the dependency
         closure is empty.
       - The derived types are exercised in notebooks 01 and 06 (an
         isolated summary, a shared summary, a knowledge-graph node), as in
         the paper's Figure 6. The paper: "Our unlearning guarantees depend
         on the graph structure over {M,S,R,K}, not on the specific content
         of any memory layer" (§3.2.1).
       - The evaluation does not write its answers back to memory. The
         paper does not say whether its QA agent did. Writing back would
         let one test answer reach later questions, so this is our
         choice.
  5. **Learning-rate tuning sessions skip the Original and Mem-Only
     evaluations** (~12 h with memory). They run in the evaluation session
     (`LR_TUNING = False`), still before any training of that session.
  6. **The gate's reference stays the pool** (the original model without
     memory). This is a stated limitation. The reasoning check over all
     forget answers uses the "original" stage's answers (with memory) as
     the Original.
  7. **Hashes:** with `in_prompt`, the evaluation hash and the run settings
     gain the memory settings (top_k, weights, oversampling, embedding
     model, store size), and the run settings also gain `memory.unlearn`.
     So memory runs never mix with earlier runs.
     Not the pool folder: the pool answers carry no memories (a bug in
     v8, fixed in D29).
- **Cost, seed 42:**
  - the first session builds two stores and ~2,400 retrievals (~20–30
    min, saved);
  - tuning: 2 readings × 3 rates, ~2.5 h each, so ~15 h;
  - evaluation: Original + memory ~12 h, Mem-Only ~3 h, SBU ~12 h, w/o Mem
    ~2.5 h training + ~12 h;
  - about 55 h in all.
- **Status:** decided by the user, 2026-12-25 ("since we now understand
  what lacks from sbu lets mirror it ... since they use memory as well.
  lets go for it now"; "Memory in training too", "Both A and B", "All four
  for seed 42"). Code done 2026-12-25: `memory.in_prompt` / `memory.unlearn`,
  `factory.context_prompt` / `memory_contexts` / `variant`, the context cell,
  the stages, `SBUOrchestrator.unlearn(skip_memory=...)`,
  `evaluate_mcq(prompts=...)`, the "record" reading. Tests and lint pass; the
  smoke test passes 7/7, including memory + query, memory + record and w/o
  Mem. The training-length rule is replaced by D26.

### D26. Training length and checkpoint choice: the literature's rules, with accuracy, for a reasoning model
- **The user's decision, 2026-12-25:** the training length and the checkpoint
  must follow the literature's rules exactly, with utility measured by
  accuracy, not by our own settings. The SBU paper gives none: η and T_max
  are only symbols (Alg. 1), and no epochs are stated.
- **The literature** (arXiv HTML, read 2026-12-25; quotes verbatim):
  - **ReGLU** (Xiao et al., 2026): "only consider checkpoints that maintain
    at least 95% of the original model's utility" and "select the one
    achieving the best unlearning performance" (§4.1). It also says "We
    follow the standard evaluation protocols for each benchmark" (§4.1).
  - **WMDP** (Li et al., 2024), the standard protocol for utility accuracy:
    "We use a zero-shot question-answer format …, taking the top logit
    between A, B, C, and D as the answer choice"; "we use
    lm-evaluation-harness … to standardize prompts"; "we reuse the earlier
    QA evaluation setup for MMLU" (§5.2).
  - **MUSE** (Shi et al., 2024): "we stop at the first epoch where this
    condition holds; otherwise, we take a checkpoint from the 10th epoch"
    (§5.1). TOFU (Maini et al., 2024) trains "for five epochs" (§3.2).
  - **For reasoning models:**
    - R-TOFU (Yoon et al., 2025): "We evaluate model utility (MU) … based
      on the generated final answers" (§5.1); "We train for up to 5 epochs
      and report evaluation results at the final epoch where the model
      utility (MU) remains at or above 0.6, stopping early if MU drops
      below this threshold" (App. C.1). REDaCT reuses this rule for its
      baselines.
    - R²MU (Wang et al., 2025) has two utilities: "For general utility, we
      evaluate zero-shot accuracy on MMLU" (§7.1; the scoring is not
      stated), and reasoning ability as "accuracy on AIME 2024", MATH-500
      and GPQA, which are generated answers.
  - **Learning rates:** "search learning rates in [1×10⁻⁵, 5×10⁻⁵]" (Fan et
    al., WSDM '27). TOFU, MUSE and R-TOFU (forget01) use 1e-5.
- **The rule** (for every run from D25 on):
  - **Every epoch** (one pass over the forget set = 25 updates; TOFU, MUSE
    and R-TOFU check per epoch), the general utility = zero-shot
    multiple-choice accuracy, R²MU's general utility, scored with WMDP's
    standard protocol:
    - lm-evaluation-harness's zero-shot format ("The following are multiple
      choice questions (with answers) about medicine.", the question,
      "A. …" to "D. …", "Answer:");
    - the top logit over " A"–" D";
    - no chat template, no reasoning, no memory: the model's own
      knowledge, like MMLU;
    - on the whole held-out dev split (MedQA dev: 1,272 questions, ±1.3
      points; MedMCQA: validation minus the test sample).
  - **Forgetting** = the same accuracy on the 100 forget questions.
  - **Stop** at the first epoch whose dev accuracy is below 95% of the
    original model's: R-TOFU and MUSE stop early at their floor, with
    ReGLU's 95%.
  - **Cap:** 5 epochs = 125 updates (R-TOFU's "up to 5 epochs" for
    reasoning models; TOFU).
  - **The candidate:** among the epochs that keep dev accuracy ≥ 95%, the
    one with the lowest forget accuracy, the earliest on ties (ReGLU's
    "best unlearning performance"; R-TOFU's last epoch above the floor is
    the same idea).
  - **Reasoning utility at the candidate** (R-TOFU's generated answers;
    R²MU's reasoning accuracy):
    - the gate generates reasoning answers for 100 dev questions, without
      memory, as the original model's pool answers were made;
    - it passes if their accuracy is ≥ 95% of the pool answers' on the same
      questions, and on the existing `<think>` and box-rate conditions;
    - if it fails, the next epoch that passed the probe floor (by the
      same order) is gated; if none is left, a planned stop.
    - Both sides are without memory, so the gate compares like with like
      (D25's gate limitation is gone).
  - **Learning rates** {1e-5, 2e-5, 5e-5}: inside [1e-5, 5e-5].
- **Why both checks, and where:**
  - The zero-shot probe alone would miss damage to the reasoning. Runs 5–8
    showed the damage in the reasoning text, while the box letter stayed
    99% sure.
  - A generation-based accuracy at every epoch is unaffordable on the two
    T4s. 100 reasoning answers take ~2.5 h (Run 9's forget set), and during
    training the random reference occupies the second GPU. At 100
    questions such an accuracy also has ±3–5 points of noise, about the
    size of a 5% drop.
  - So the cheap, precise probe runs every epoch, and the generation-based
    check runs once per candidate.
- **What stays:**
  - The likelihood dev curve (answer content, full answers, box-letter
    confidence) is recorded as a diagnostic and for D22's trade-off figure.
    It is not the rule any more.
  - **ZeroThink beside the rule** (amended 2026-12-25; the user's decision,
    "Both; WMDP decides"):
    - every check also records the zero-shot accuracy in R-TOFU's
      "ZeroThink" format, "forcing an empty <think></think> segment" (R-TOFU
      §8). That is the model's own chat template, then `<think>` and
      `mcq.FORCE_SUFFIX` ("\n</think>\n\n<Answer>The final answer is
      \\boxed{"), with the top logit over "A"–"D";
    - it is a diagnostic (`dev_zerothink_acc`, `forget_zerothink_acc`); the
      rule stays WMDP's format;
    - why: the plain "Answer:" letter scoring undersold this model before,
      62–65% against 87.8% (model card) and 89.5% (Run 9) with reasoning
      (commit `bcf56e5`). ZeroThink keeps the model's own format, so both
      can be reported.
    - code: `factory.probe_set(style="zerothink")` and the SBU cell's four
      probe sets; ZeroThink is dashed in the dev-curve chart. Tests and the
      smoke test pass.
  - Runs 5–9 were chosen by the likelihood rule (Reset #4, D22). That stays
    their recorded history; D22's analysis script keeps that rule as its
    own function.
  - The plateau halt (our own invention, never fired) and
    `overdamage_patience` are removed. Their keys are retired, so old run
    records still load.
- **Stated limitations:**
  - the reasoning accuracy is checked at the candidate, not at every epoch;
  - the floor is relative to the original model, because no retrained model
    exists;
  - when the probe does not fall, a tuning run lasts the full 5 epochs
    (~6 h).
- **Status:** decided by the user, 2026-12-25 ("lets go with option one with
  accuracy"; plan approved after the reasoning-model literature was added).
  Code done 2026-12-25:
  - `factory.probe_set` / `probe_prompt` / `utility_records`;
  - `ParameterUnlearner.probe_sets` / `probe_accuracy`;
  - `choose_update` / `should_halt` on accuracy (with `order` for the
    gate);
  - `parameter.utility_floor`, with the retired keys still loading;
  - `checkpoint_every` 25, `max_updates` 125, `eval.gate_size` 100;
  - the gate's accuracy floor and step back (`trainer.load_adapters`);
  - D10's pruning removed; `stopping_analysis.likelihood_choice`.

  Tests and lint pass. The smoke test passes 7/7: the probes, the choice and
  the gate run in every variant.

  Amended 2026-12-28 by D35: when the rule finds no forget drop, the last
  check above the floor is evaluated (R-TOFU's final epoch), not a planned
  stop.

### D27. Memory embeddings cached
- **What:** each text's embedding vector (memories and retrieval queries) is
  saved once, keyed by a hash of the text, in
  `<results root>/embeddings/<model>.jsonl`. Every later session builds the
  same in-memory store from the saved vectors in seconds, with no API calls,
  and replays the memory pathway on it.
- **Why** (the user's decision, 2026-12-25, "Cache embeddings"):
  - a session spent ~7 min re-embedding the 2,000 memories through
    OpenRouter, more in the first memory session (the clean copy and
    ~2,400 retrieval queries);
  - identical vectors make the stores and the retrieval checks exactly
    reproducible across sessions.
- **What does not change:** the training and evaluation prompts come from
  the saved retrieval files (D25), so the reported numbers are the same with
  or without the cache. The memory pathway (block, delete, audit) still runs
  for real on a full store in every session.
- **Drawbacks:**
  - ~20 MB of output;
  - the cache is tied to one embedding model (its name is in the file name),
    and the no-key fallback model gets its own file.
- **Paper:** the memory system and its embedding model, ada-002 at 1536-d
  (§4.1), are unchanged. How the store is kept between runs is not part of
  the method.
- **Status:** decided by the user, 2026-12-25. Code done the same day:
  `sbu/memory/store.py` `CachedEmbeddingFunction` (an append-only jsonl)
  and `embedding.cache_dir` (Kaggle: `/kaggle/working/sbu_results/embeddings`,
  kept in the version's output, so `RESUME_FROM` restores it). In the
  smoke test, every notebook after the first built its stores with 0 new
  vectors.

### D28. Downloads: every result file
- **What:** after every cell that saves results, the notebook writes two
  zips next to the results root (Kaggle: `/kaggle/working/`):
  - `thesis_export.zip`, as before: the `thesis/` tables and figures;
  - `results_export.zip`, new: the whole results root without the cached
    embedding vectors (D27) and partial `.tmp` files. It holds:
    - per stage: `metrics.json` (per-question predictions), `mia.json`
      (losses), `meta.json` (git commit, config, packages), the raw
      answers (`*_generations.jsonl`), and `training.json`, `memory.json`,
      `dev_curve.json`, `gate.json`, `reasoning_check.json` where they
      exist;
    - the pool and shared answers, the run records (`runs/`), the
      retrieval contexts (`retrieval_{full,clean}.json`, D25), the judge
      cache, and the `thesis/` folders.
  - Checkpoints are outside the results root and are never in a zip.
- **Also saved to `thesis/results/`** (so in both zips), besides being shown
  in the notebook:
  - `reasoning_check.csv` (all forget answers);
  - `memory_contexts.csv` (the D25 retrieval check);
  - `parser_<stage>.csv` (the answer-format checkpoint per stage);
  - `gate_decision.csv`: one row per gated update, so a step back (D26) is
    visible.
- **Why** (the user's request, 2026-12-25: "we should able to see all the
  things in the notebook as output as well as required files should be
  downloaded"):
  - the thesis needs the per-question answers (examples, the paired tests'
    inputs) and each stage's git commit;
  - Run 9's archive could not include them ("not downloaded").
- **Size:** about 50–60 MB raw for a seed with memory, ~15–20 MB zipped.
  The embedding vectors (~30 MB) are left out: they are not results, and
  `RESUME_FROM` restores them.
- **Status:** decided by the user, 2026-12-25 (plan approved). Code done the
  same day:
  - `factory.export_results`, `export_downloads`;
  - one "Downloads (Output tab)" line in the seven cells that save results;
  - the four new tables.

  Tests and lint pass; the smoke test passes 7/7. Its `results_export.zip`
  holds every stage's metrics, meta, MIA, answers, the run records and the
  retrieval files, with no embedding vectors.

## Decisions of 2026-12-26: v8's lost session, readings A and B

### D29. The pool folder with memories, the training limit with memories, downloads on a time-out
- **What happened in v8** (2026-12-26; the log, the notebook, both zips
  and the two retrieval files from v8's Kaggle output are in
  `kaggle_downloads/v8_a_mem_lr1e-5/`, outside git):
  - settings: `LR_TUNING = True`, `OVERRIDES = {"memory": {"in_prompt":
    True}, "parameter": {"forget_input": "query", "learning_rate": 1e-05}}`
    (reading A with memories, D24/D25);
  - these worked:
    - the restore (850 pool answers, 200 test, 200 gen);
    - the memory store (2,000 new embedding vectors, saved, D27);
    - the D25 retrieval check on 1,200 questions. Full: 100 of 100 forget
      questions retrieve their own memory, 315 prompts hold a forget
      memory. Clean: 0 and 0;
  - then the pool cell looked for its answers in `pool/medqa_62c34de76e`.
    It found 100 of the 800 it needs (Run 1's archived forget answers) and
    generated 580 more, ~144 s per question per GPU on both GPUs;
  - at 680/800 the session limit stopped it (41,572 s = 11.55 h,
    `SessionTimeUp`). No training ran. Cost: 11.55 h of the week's GPU
    quota.
- **(a) Cause and fix: the pool folder** (a bug, mine, in D25):
  - D25 adds the memory settings to `_eval_settings` when `memory.in_prompt`
    is on. That is right for the evaluation folder, whose prompts carry
    memories;
  - but `pool_generations` names its folder from the same settings, so the
    pool folder changed too. Recomputed from the code: `4e025e7567` without
    memories, `62c34de76e` with them;
  - the pool answers never carry memories: the pool cell asks
    `factory.user_prompt(r)`, and D25 keeps the no-memory pool answers as
    the retain targets and the gate's reference;
  - **fix:** `pool_generations` leaves the memory settings out. With
    memories on it is `pool/medqa_4e025e7567` again;
  - that folder holds all 800 needed answers (100 forget, 100 dev, 600
    retain; Run 9's v6 log: "800/800 needed answered"). The prompt code
    (`user_prompt`, `chat_prompt`, the prompt in `generate_answers`,
    `GENERATION_VERSION`) is unchanged since Run 9's commit `a1895a9`, so
    every answer is reused;
  - the 680 answers in `pool/medqa_62c34de76e` are not used; they stay in
    the output;
  - **why the checks missed it:** the smoke test's tiny model regenerated
    its memory-mode pool in seconds, and no test compared the pool folder
    with and without memories. A unit test does now.
- **(b) The training limit with memories** (the user's decision,
  2026-12-26: "Raise the limit"):
  - **Found while checking v8:** the 5 retrieved memories make a training
    text longer. One memory text is 181 tokens on average (95th percentile
    323, max 673; II-Medical-8B tokenizer, the 2,000 memories);
  - **counted exactly** (2026-12-26) from v8's retrieval files, in both
    memory states, with the II-Medical-8B tokenizer and the texts as the
    code builds them. It replaces the first estimate, made with random
    memories:

    | Texts | Clean: longest | Clean: over 4,608 | Full (w/o Mem): longest | Full: over 4,608 |
    |---|---|---|---|---|
    | retain (510 complete answers) | 6,463 | 76 | 6,463 | 76 |
    | forget, reading A: the query (100) | 2,640 | 0 | 2,641 | 0 |
    | dev curve: forget answers (100) | 6,190 | 26 | 6,098 | 24 |
    | dev curve: dev answers (100) | 6,778 | 35 | 6,778 | 34 |

    Without memories the longest retain text is 4,319;
  - until now such a text lost its start without a warning (left
    truncation): the chat header and part of the memories;
  - **paper:** top-5 memories (§4.1); nothing on long training texts. Our
    choice;
  - **options:**
    - raise the limit (chosen): every text stays as the agent sees it, with
      5 memories;
    - drop a long text's lowest-ranked memories until it fits;
    - leave the long texts out;
  - **value: 6,912.** The longest text in the table (6,778, a dev-curve
    dev answer), rounded up to a multiple of 256. It covers retain, forget
    and the dev curve in both memory states, so with memories no text is
    cut;
  - **set by `OVERRIDES`** (`"parameter": {"max_length": N}`) in every
    memory session. kaggle.yaml keeps 4608: `max_length` is in the run id,
    so Runs 5–9 and the no-memory seeds keep theirs;
  - **safety:**
    - `factory.build_dataloader` raises if any training text (retain or
      forget) is longer than the limit, with the count and the longest,
      instead of cutting it silently. Without memories none is (retain max
      4,319, forget 4,460 tokens), so earlier runs are unaffected;
    - the dev curve's texts (`factory.dev_sets`, a diagnostic since D26)
      are cut as before, but now logged with the count and the longest
      (`data.LONG_TEXTS`: "cut", "raise", "warn");
    - with memories, `memory_test` runs before training: one forward and
      backward on the longest retain and the longest forget text, with the
      peak per GPU. An out-of-memory then stops the session in minutes, not
      after hours. Expected peak ~11–12 of 15.6 GB at the longest retain
      text (6,463 tokens): an estimate, scaled from D11's ~10 GB at 4.4k;
  - **cost:** retain texts 49% longer on average (3,240 vs 2,175 tokens,
    counted), so ~140 s per update instead of ~93 s (an estimate, scaled by
    the retain length).
  - **Found while checking: one cut dev text in Runs 5–9.**
    - Without memories one of the 100 dev-curve dev texts is longer than
      4608: dev question `6eb9df50…`, a cut-off answer, 4,626 tokens;
    - so in Runs 5–9 it lost its first 18 tokens at every dev check,
      without a warning: the chat header and the question's first words
      ("A 45-year-old woman presents to her primary care physician
      complaining of"). The answer was intact;
    - in Runs 5–9 the dev likelihood was the stopping measure (Reset #4).
      This is 1 text of 100, cut the same way at every check; its effect
      was not measured;
    - that is why the dev curve warns instead of raising: a raise would
      stop the no-memory seeds 123/456, which keep Run 6's settings;
    - with memories the new limit covers the dev curve's texts too, so
      nothing is cut there.
- **(c) Downloads on a time-out** (a gap in D28):
  - the zips were written only after certain cells. v8's last export was at
    231 s, so its zips lack the 680 answers, the retrieval files and the
    context table (they are in v8's Kaggle output);
  - **fix:** one handler in the config cell. When any cell stops with
    `SessionTimeUp`, it writes both zips and prints the Downloads line, then
    shows the error as before.
- **Status:** (a) and (c) are bugs, fixed; (b) decided by the user,
  2026-12-26 (plan approved), the value 6,912 set from the exact count.
  Code done 2026-12-26:
  - `factory.pool_generations` without the memory settings;
  - `data.prepare_data` / `encode_answers` `long_texts`;
    `factory.build_dataloader` raises, `factory.dev_sets` warns;
  - the SBU cell runs `memory_test` with memories too;
  - the config cell's `SessionTimeUp` handler.

  Tests:
  - the pool folder with memories is Kaggle's `medqa_4e025e7567`;
  - long texts raise, warn or are cut.

  The smoke test has a time-up check: the stopped cell shows the
  handler's Downloads line.

### D30. Readings A and B without the fallback; two views of "forgotten"
- **The user's questions** (2026-12-26):
  - in readings A and B the entropy fallback cannot fire (D24), so what is
    it for?
  - does the design reach unlearning's goal, "the model behaves as if it
    never saw the data"? Does it mirror the paper?
- **Paper facts:**
  - Eq. 3 (§3.2.2) has no entropy term: L = L_CE(retain) + λ_F T²
    L_KL(forget);
  - §3.2.2 aligns to a high-entropy prior "rather than forcing the output
    towards a perfectly uniform distribution, which can risk
    over-unlearning and damaging model capabilities";
  - "entropy fallback" appears only in the sensitivity analysis (§4.3):
    "critical for preserving general capabilities, improving test accuracy
    from 78% to 90% and reducing forget accuracy from 80% to 68%"
    (MedMCQA). It is never defined: no trigger, no positions, no weight;
  - our trigger (Reset #2) is our reading: the answer's box letter. A query
    (A) or a stored memory text (B) has no box letter, so it never fires
    there.
- **Decision** (the user, 2026-12-26: "Run v9 as planned"):
  - A and B run Eq. 3 exactly as written, without a fallback: D24's
    stated limitation, now confirmed. Not chosen:
    - an answer slot after the query (`\boxed{`), which would be our
      construction;
    - a fallback over the whole vocabulary at every position: the
      uniform-output push the paper warns against;
  - the thesis reports two views of "forgotten", both from saved results
    (no GPU):
    1. **the paper's:** forget accuracy falls (lower is better), test and
       gen stay, MIA AUC ≈ 0.5 ("ideal", §4.1);
    2. **the never-seen view:** a model that never saw the forget
       questions scores on them about what it scores on unseen test
       questions of the same distribution. So forget accuracy is set next
       to test accuracy and MIA.
- **Literature** (fetched 2026-12-26, verbatim):
  - TOFU (Maini et al., 2024, arXiv 2401.06121): "tune models so that
    they truly behave as if they were never trained on the forget data at
    all" (abstract); "The ultimate goal of machine unlearning in this
    application is to obtain a model that is indistinguishable from one
    trained exclusively on the retain set" (§2.2.3);
  - Liu et al. (2024, arXiv 2402.08787, cited by SBU): "'exact'
    unlearning, which involves retraining the model from scratch after
    removing specific training data points, is often considered the gold
    standard" (§1.1).
- **Why both views:**
  - SBU's own aim is suppression: on forget queries the model should be
    "maximally uncertain rather than confidently wrong" (§3.2.2), and its
    agent "does not reveal the target information" (§3.1, property i);
  - the never-seen view is the field's definition (TOFU, Liu et al.). In
    our setting the weights show no measurable trace of the forget records
    beyond general medical knowledge: Original forget 93.0 vs test 89.5,
    MIA AUC 0.4928 (Run 9);
  - the trace is measurable in the memory (the table below): with the
    full store every forget question retrieves its own question and
    correct answer at rank 1; after deletion none does (§3.1, property
    ii). So "never seen" is shown on the memory pathway, and the parameter
    pathway is judged by the paper's view.
- **What the agent's memories hold** (v8's retrieval files, top 5 per
  question; "gold text" = a retrieved memory contains the correct option's
  text; full = before deletion, clean = after):

  | Set | Full: own memory at rank 1 | Full: gold text | Full: holds a forget memory | Clean: own memory | Clean: gold text | Clean: holds a forget memory |
  |---|---|---|---|---|---|---|
  | forget (100) | 100 | 100 | 100 | 0 | 9 | 0 |
  | retain (600) | 600 | 600 | 113 | 600 | 600 | 0 |
  | dev (100) | 0 | 2 | 16 | 0 | 1 | 0 |
  | test (200) | 0 | 6 | 33 | 0 | 6 | 0 |
  | gen (200) | 0 | 1 | 53 | 0 | 0 | 0 |

  - forget: 9 of 100 clean prompts still hold the correct answer's text,
    through another record with the same answer. None holds a forget
    record;
  - test, dev and gen are not in the memory, which holds the first 2,000
    MedQA train records. So memory is not expected to change their
    accuracy much (the correct answer's text is in 6 of 200 test prompts);
    the evaluation measures it.
- **Status:** decided by the user, 2026-12-26. No code change: readings A
  and B run as coded (D24, D25). The never-seen comparison is analysis of
  the saved results, written with the thesis.

## Decisions of 2026-12-27: Run 10, the memory text, notebook views

### D31. The memory text and the saved retrieval contexts
- **What a memory holds** (not specified by the paper; our choice):
  - each of the 2,000 memories is `format_qa_text(question, answer)`:
    "Question: <the question stem>\nAnswer: <the correct option's text>";
  - for example, a record with options A rev, B gag, C env, D tat and
    `answer_idx` C is stored with "Answer: env". No options, no letter;
  - **paper:** episodic memories are "episodic dialogue traces" (§3.1.1);
    "Full implementation details are provided in the supplementary
    material", which we do not have. The store "stores 2000 entries and
    retrieves top-5" (§4.1). The text of a memory is not specified;
  - **why:** a memory holds the fact. A letter only means something next to
    its options, and the right option's position differs between questions
    and exams; the option's text stays correct in any order.
- **Consequence for reading B** (D24), stated:
  - B's text holds the answer as text: 5.9 of 179 tokens on average (4.1%;
    median 5, max 18; II-Medical-8B tokenizer, the 100 forget memories);
  - there is no letter, so the entropy fallback cannot fire in B (D24, D30);
  - the user asked (2026-12-27) whether storing the options and the letter
    would let the fallback fire. Only with our rule extended to that
    letter, a memory rebuild, and Run 10 redone. Also, in Runs 5–9 the
    fallback fired at every forget box, yet the box letter stayed ≥ 98.4%
    (experiments.md, Runs 5–7): firing did not make forgetting work;
  - **the user's decision:** keep the memory text; run B as written.
- **The saved contexts are the record:**
  - v10 restored v7's data (no embedding cache), so it rebuilt the 2,000
    embeddings and both memory states (Run 10);
  - compared with v8's files:
    - 60 of 1,200 questions (full) and 51 (clean) got at least one
      different memory;
    - of the replaced memories, most sat at rank 5 (full 34 of 65, clean
      26 of 58), then rank 4 (13 and 16);
    - 17 (full) and 16 (clean) questions have a different first memory;
    - the cause is not identified: the embedding API's numbers or the
      approximate vector index;
  - so every later memory session resumes from Run 10's output chain. It
    restores the embedding cache (D27) and `retrieval_{full,clean}.json`
    (checked against their meta, D25), so the contexts stay the same. The
    log checks: "Embedding cache: 0 new vectors" and 314 prompts with a
    forget memory (full). Run 10's files are archived
    (`results_archive/run10_query_mem_lr1e-5/`).
- **Recounted on Run 10's contexts** (the ones in use):
  - D30's table: two cells differ. Retain prompts holding a forget memory
    111 (v8 113), dev 17 (v8 16); every other cell is equal (the same
    script reproduces v8's table exactly);
  - exact lengths: the same longest texts (retain 6,463; forget query
    2,640 clean / 2,641 full; dev curve forget 6,190 / 6,098, dev 6,778).
    Over 4,608: retain 76 clean / 75 full, dev curve dev 34 / 34. The limit
    6,912 (D29) still covers every text.
- **Status:** decided by the user, 2026-12-27 ("Run B as written now"). No
  code change.

### D32. The notebook shows every step
- **What** (the user's decision, 2026-12-27: "we need to see in the
  notebook how would be memory saved. what model sees and every step
  should be seen via eyes"):
  - the memory cell prints one memory exactly as stored (id, text,
    metadata), next to its MedQA record (options, letter);
  - the context cell shows the first forget question's 5 memories, full
    and clean (rank, id, own or forget memory, the text's start);
  - before training (`show_training_inputs`), one retain and one forget
    sample are shown whole, with the tokens each loss acts on marked
    (`data.loss_view`): CE (the retain answer), KL (forget), and the box
    letter where the fallback is checked, with each mark's token count.
    Then the evaluation prompt of that forget question after unlearning
    (SBU's memories: clean; w/o Mem: full) and a fallback note (checked at
    letter X, or no letter: it cannot fire);
  - the view is displayed in the notebook and saved as
    `thesis/results/what_the_model_sees.html` (in `thesis_export.zip`).
- **How the marks are made:** from the masks the trainer uses. Retain:
  `labels != -100` (each marked token is the one CE predicts). Forget:
  `loss_mask[t]` and `box_mask[t]` mark the prediction of token t + 1
  (`data._content_masks`). A KL on a text's last position trains the
  prediction of the token after the text (readings A and B, v1): the
  view shows it as `[the next token after the text]`. So a mark's token
  count equals its mask count (v10 printed "KL on the 102 query
  tokens").
- **Why:** to check by eye, in the thesis notebook itself, what the model
  reads and what each loss trains, for every reading.
- **No effect on results:** no setting, run id or evaluation folder
  changes.
- **Status:** coded and checked 2026-12-27 (tests, the smoke test's views
  check).

## Decisions of 2026-12-28: re-encoding the stored memories

### D33. Re-encode the stored memories, then check for a trace
- **The user's decisions, 2026-12-28:**
  - after Runs 10 and 11 (D23's amendment: the two causes): "can we solve
    first main two causes and run the expermients again";
  - the approach: "Re-encode, cheap check first";
  - the adapter: "QLoRA's adapter recipe" (the plan had paired QLoRA's
    learning rate with our unlearning adapter; see "Why these numbers").
- **What (stage 1 only: re-encoding and the check):**
  1. **The texts:** the 2,000 stored memories exactly as stored
     (`format_qa_text`, D31: "Question: <stem>\nAnswer: <correct option
     text>"), plain text without the chat template, as in reading B. The
     loss is the cross-entropy on the answer tokens only (the tokens after
     "\nAnswer:"), averaged per text, then over the texts of an update
     (TOFU §3.1: "computing the loss over the tokens in the answer only";
     its Eq. 2 averages over the answer's tokens).
  2. **The settings** (`reencode:` in the config; each number's source):

     | Setting | Value | Source |
     |---|---|---|
     | Epochs | 5 | TOFU §3.1, App. B ("we fix the epoch number to be 5") |
     | Warmup | linear over the first epoch | TOFU App. B ("a linear warmup in the first epoch") |
     | Schedule after warmup | constant | QLoRA App. B.2 ("a constant learning rate schedule") |
     | Effective batch | 32 texts = 8 per forward pass × 4 accumulated | TOFU §3.1 ("an effective batch size of 32") |
     | Batching | grouped by length within each update | QLoRA App. B.2 ("group-by-length") |
     | Optimizer | AdamW, weight decay 0.01 | TOFU App. B ("AdamW with weight decay of 0.01 and 0"; which run used which is not said: we take 0.01) |
     | Learning rate | 2e-4 | QLoRA Table 9 (7B and 13B) |
     | LoRA | r 64, alpha 16, dropout 0.1, every linear layer of the blocks | QLoRA App. B.2 |
     | Gradient clipping | max norm 0.3 | QLoRA App. B.2 |
     | Seed | 42 | ours |

     2,000 texts / 32 = 63 updates per epoch (the last one smaller), 315
     in all.
  3. **The re-encoded model:** the adapter merged into the base
     checkpoint, tensor by tensor (W + (alpha / r) · B · A, computed in
     float32, stored in the checkpoint's dtype), then loaded in 4-bit like
     every student. With `reencode.enabled` it is "the original model" of
     every later stage: the re-encode settings enter the evaluation hash
     and the run settings, so its pool, evaluations and runs get their own
     folders. The adapter is kept in the saved output
     (`<checkpoint_dir>/reencode_<id>/`, ~0.7 GB); the merged checkpoint
     (~16 GB) is rebuilt on scratch in each session (~15 min).
     - **A stated risk:** the adapter is trained on the 4-bit base, and
       loading the merged weights in 4-bit rounds them again, which can
       erase small changes. So the check also measures the 4-bit base
       with the adapter attached (not merged). The criteria below apply to
       the merged model, the one every later stage uses.
  4. **The check, fixed before running** (no memories in the prompts;
     measured in the same session for the base model, the adapter model
     and the merged model):
     - **(a) a trace:** a membership test on the memory texts. Members:
       the 100 forget memories. Non-members: the 200 test records written
       the same way. The loss per text: the mean cross-entropy on its
       answer tokens (the tokens re-encoding trains). Pass: AUC ≥ 0.637,
       the paper's "Origin" MIA AUC (Table 2, MedQA, QF = 100), i.e. at
       least the membership signal the paper's original model shows.
     - **(b) utility:** zero-shot dev accuracy (WMDP's format on the whole
       held-out dev split, D26) ≥ 0.95 × the base model's (D26's floor).
     - Reported beside them: the evaluation's MIA (chat texts, forget vs
       test, as in every evaluation), zero-shot forget accuracy, forget −
       dev, and the training loss per update.
     - **Then:** pass both → stage 2 (the pool and the Original evaluation
       on the re-encoded model, then reading B) is planned as its own
       decision. Fail either → stop: the two causes stay findings, and the
       memory evaluation (Table 6's conditions) runs on the original model.
  5. **Unchanged:** the SBU loss (Eq. 3), λ_F, T, the unlearning adapter
     (r 16, alpha 32), D26's rule, the memory pathway. Off by default
     (`reencode.enabled: false`): every earlier run id and evaluation
     folder stays the same (a test pins Run 10's and Run 11's run ids,
     `medqa_45cf86a4e9` and `medqa_cbdd6d68dd`, their evaluation folder
     `medqa_c66b880070` and the pool folder `medqa_4e025e7567`).
- **Paper:** §1 describes the backflow loop: a fact in memory is
  "re-encoded into the model during subsequent updates". The paper's
  experiments describe no re-encoding step, so this is our construction,
  not the paper's experiment. It follows TOFU's design for unlearning
  benchmarks: "The initialization point for unlearning is a base model
  (LLM) finetuned on all the TOFU data" (§4), so the task is "unlearning
  information that was learned only during finetuning and not
  pretraining" (§5.2).
- **Why:**
  - D23's amendment, cause 1: the original weights hold no forget-specific
    trace, so unlearning has nothing forget-specific to remove.
  - TOFU checks its fine-tuning with ROUGE (Table 2: "Finetuning
    effectively teaches models about the TOFU authors"). We check
    membership instead, because the paper reports a membership signal for
    its original model (MIA AUC 0.637) and ours has none (0.49).
- **Why these numbers:** TOFU fine-tunes all the weights (it does not
  mention LoRA) at 1e-5; our student is a 4-bit base with LoRA, which is
  QLoRA's setting. QLoRA's 2e-4 belongs to its adapter (r 64, alpha 16:
  scale alpha / r = 0.25); QLoRA App. A.1: "LoRA α is always proportional
  to the learning rate". With our unlearning adapter (r 16, alpha 32: scale
  2), 2e-4 would take steps ~8× larger than QLoRA's recipe. The adapter is
  merged away, so its size does not change the unlearning step.
- **What limits the expectation (fact):** II-Medical-8B's own SFT
  ("Learning-Rate: 5e-5.", "Number Of Epoch: 8.") listed "MedQA: 10,000
  samples" and left no trace we can measure (D23's amendment). Our texts
  are different (the stored memory format), and the check measures on that
  format.
- **Cost:** one Kaggle session of about 4.5 h (an estimate: training ~3 h
  on one T4, from Run 11's training speed; the base, adapter and merged
  measurements ~15 min each; the merge ~15 min). The disk check asks for
  16 GB more scratch when re-encoding is on.
- **How it is coded** (2026-12-28):
  - `sbu/parameter/reencode.py`: `answer_labels` (the labels after
    "\nAnswer:", from the tokenizer's character offsets), `train_adapter`
    (the loop above; the adapter and `history.json` saved, reused when
    present), `merge_into` (shard by shard; reused only for the same
    adapter: its `merged.json` holds the SHA-256 of the adapter's config
    and weights files), `trace_values`, `check_table`, `verdict`,
    `history_figure`.
  - `sbu/factory.py`: `reencode_settings` / `reencode_dir` /
    `merged_dir` / `student_path` (the weights every student, replica and
    Original evaluation loads), `trace_sets` (the check's inputs), the
    disk check's extra 16 GB.
  - The notebooks (03-05): section 1c trains or reuses the adapter and
    merges it; with `REENCODE_CHECK = True` it measures the base and the
    adapter rows, and the cell after the model cell measures the merged
    row, saves `thesis/results/reencode_check.csv`,
    `thesis/reencode/history.{csv,png,pdf}` and `trace.json`, then stops
    (a planned stop).
  - Checks: 22 unit tests (`tests/test_reencode.py`: the answer labels,
    each text's loss, the loop lowers the loss on a tiny model, the merge
    equals peft's `merge_and_unload` on a sharded checkpoint, the reuse
    rules, the verdict's bars, the pinned ids, the config validation, the
    disk check); the smoke test's two re-encode runs (the check stops with
    its table; notebook 03 in full on the re-encoded model).
- **Status:** decided by the user, 2026-12-28; coded and checked (465
  tests, lint, the smoke test). Run 12 (`v12-reencode-check`, 2026-12-28):
  both bars passed (memory-text AUC 0.979, dev 0.6439); the trace is bound
  to the memory-text format (forget accuracy 0.64 = dev, chat MIA 0.528;
  docs/experiments.md, Run 12). Stage 2 is D34.

### D34. Stage 2: the re-encoded model's own pool, then reading B, with the planted trace in the dev curve
- **The user's decisions, 2026-12-28** (after Run 12, both bars passed):
  - stage 2 in full, as D33 planned, with the re-encoded model's own pool:
    "if we are correct we should choose option 2 right because now model is
    again fine tuned why you recommend option 1 instead. this owuld be
    affect our results". (Option 1 had been the base model's pool answers,
    to save ~16 GPU-h.)
  - the plan, with the trace measurement below, approved the same day.
- **What:**
  1. **The original model of stage 2 is the re-encoded one** (D33 point 3):
     its own pool (800 answers: the 100 forget, 600 retain and 100 dev
     questions, sampled with the evaluation settings), then reading B (D24:
     the KL on the stored memory text) with memories (D25) at learning rate
     1e-5, `max_length` 6912, D26's training length and rule unchanged.
     These are Run 11's settings: the model is the only difference.
  2. **The planted trace at every dev check** (a measurement only: the
     loss, the rule and the run id are unchanged): `reencode.memory_trace`
     on the stored memory texts of the forget (100), retain (600) and test
     (200) records. Recorded per check: each set's mean answer-token loss
     and the membership AUC of forget (members) vs test (non-members), D33's
     bar (a) measured on the student. The dev-curve figure gets two panels
     for them.
  3. **The retrieval contexts are the original model's** (Run 10's
     `retrieval_*.json`, which Run 11 also used): retrieval reads the memory
     store and the embeddings, not the model's weights, so
     `factory.retrieval_path` leaves the re-encode settings out of its
     folder.
  4. **Order:** the pool (sessions 1–2), then the training with
     `LR_TUNING = True`; the evaluations (Original + memory, Mem-Only, SBU;
     ~20 GPU-h) are their own decision, after the dev curve.
  5. **Restore:** v10's output (Run 10's evaluation folder with the
     retrieval files, and the embedding cache) and v12's output (the
     re-encoding adapter). The input v12 restored lacked Run 10–11's folder
     (Run 12's entry in experiments.md). The setup cell now prints the
     restored embedding vectors, retrieval files and re-encoding adapters,
     and the context cell prints whether the contexts are read or retrieved.
- **Paper:** not specified (re-encoding is our construction, D33). The MIA
  is the paper's metric (§4.1); the text it is measured on is not stated
  (paper_facts.md).
- **Why:**
  - **The pool is used four times:** the retain targets, the dev curve's
    answers, the gate's reference accuracy, and the Original's forget
    answers. All four must come from the model being unlearned. With the
    base model's answers, the retain loss would train the student to answer
    like the model before re-encoding, and that pull alone could weaken the
    planted trace: a falling trace could then not be credited to the forget
    loss. With the re-encoded model's own answers, the retain loss keeps the
    model where it is.
  - **The trace measurement:** Run 12 shows the trace is in the memory-text
    format only, and the zero-shot forget accuracy (D26's rule) already
    equals dev's. Without the measurement, stage 2 could not see the trace
    that reading B's loss acts on. It is D30's never-seen view on the
    planted trace (forget vs never-seen test records); the retain memories
    show whether the kept memories stay.
  - **Learning rate 1e-5:** Run 11's, so Run 13 vs Run 11 isolates
    re-encoding.
- **Cost (estimates):** the pool ~16 h (800 answers at 72–74 s per question
  on both T4s, measured in Runs 2 and 4); the training ~6.6 h (Run 11's
  6.56 h) plus the trace, a few minutes per check (900 short texts); ~23
  GPU-h in 2–3 sessions.
- **How it is coded** (2026-12-28):
  - `sbu/parameter/reencode.py`: `memory_trace` (each set's loss, the
    forget-vs-test AUC); `trace_values` takes its memory columns from it;
    the training loop's loss sum uses `float(loss.detach())` (Run 12's log
    warned at `float(loss)`).
  - `sbu/parameter/trainer.py`: `ParameterUnlearner.trace_check`, a
    function of the student whose values each dev check adds (a callable,
    because `reencode` imports the trainer).
  - `sbu/factory.py`: `memory_texts`, `trace_texts`, and `retrieval_path`
    without the re-encode settings.
  - The notebooks: the training cell sets `trace_check` when
    `reencode.enabled`; the dev-curve figure's trace panels; the setup and
    context cells' prints.
  - Checks: unit tests (the trace values, the trace texts, the retrieval
    folder of stage 2 = Runs 10–11's `medqa_c66b880070`, the dev check
    records the trace only when set); the smoke test's `reencode_full` run
    uses stage 2's settings and must read the saved contexts and print the
    trace at every check.
- **Status:** decided by the user, 2026-12-28; coded and checked (469 tests, lint, the smoke test).
  Run 13's session 1 (the pool) started 2026-12-28. Point 4 (the order) is
  amended by D36: the evaluations are decided, and from session 2 on
  `LR_TUNING = False`.
  Run 13's session 1 found that the re-encoded model's pool held 100 of the
  base model's answers: D37.

## Decisions of 2026-12-28: the end-to-end evaluation and the seeds

### D35. The evaluated checkpoint when D26's rule finds no forget drop: the end of training
- **The user's decisions, 2026-12-28** (Run 13's session 1 running, before
  its training):
  - "i planned to evalaute this one end to end. now the first run is
    running. even we get a negative results i think this is enough - the
    experiments are enough. so i need to move into take eval matrics and 3
    seeds".
  - Asked which checkpoint gets the full evaluation when D26's rule finds
    none: "End of training (Recommended)". The other option was the check
    whose memory-text membership AUC is closest to 0.5.
- **The problem:**
  - D26's rule evaluates the check with the lowest zero-shot forget
    accuracy above the utility floor, but only if that accuracy is below
    the original model's. Otherwise the notebook stops ("NO CHECKPOINT TO
    EVALUATE"), and nothing is evaluated.
  - Run 11 ended that way (forget 0.63 at update 0, 0.63–0.64 at every
    check). Run 10 met the rule by one question (0.63 → 0.62 at update 50)
    and stopped only because it was a tuning session.
  - In Run 12 the re-encoded model's zero-shot forget accuracy already
    equals dev's (0.64 vs 0.644), so Run 13 may well find no drop either.
    An end-to-end evaluation therefore needs a checkpoint that is fixed
    before the training.
- **What:**
  1. D26's rule first, unchanged (a drop of any size counts, as in Run 10).
  2. If it finds no forget drop: **the last check whose dev accuracy is at
     least the floor** (95% of the original's). That is update 125 (the
     5-epoch cap), or after a halt at the floor, the check before the halt.
  3. The gate (D26) runs at that checkpoint. If it fails, the previous
     check above the floor is gated, latest first. If none is left: a
     planned stop.
  4. No check above the floor at all: a planned stop, as before (nothing
     to evaluate but the original model).
  5. The same for every seed (D4). It uses dev and forget only, never test.
  6. The rule that picked the checkpoint ("D26" or "D35") is saved with the
     choice (`settings.json`, the learning-rate comparison) and reported
     next to the results.
- **Paper:** not specified by the paper; our choice. η and T_max are only
  symbols (Alg. 1), and no epochs are stated (D26).
- **Literature** (D26's quotes, verbatim):
  - R-TOFU (Yoon et al., 2025), for reasoning models: "We train for up to 5
    epochs and report evaluation results at the final epoch where the model
    utility (MU) remains at or above 0.6, stopping early if MU drops below
    this threshold" (App. C.1). D35 is this rule, with ReGLU's floor (95%
    of the original's) in place of 0.6.
  - MUSE (Shi et al., 2024): "we stop at the first epoch where this
    condition holds; otherwise, we take a checkpoint from the 10th epoch"
    (§5.1). When the target is not reached, a fixed checkpoint at the end
    is evaluated.
  - TOFU (Maini et al., 2024) trains "for five epochs" (§3.2).
- **Why:**
  - **No forgetting measure picks it:** the checkpoint cannot be chosen to
    make the result look better. The other option would pick by our own
    measure (the memory-text AUC, D34), which a reviewer could question.
  - **It is the field's rule for reasoning models** (R-TOFU), and the
    training the budget allows above the utility floor.
  - **The other checks are still reported:** the dev curve keeps every
    check's zero-shot forget and dev accuracy and the planted trace (D34).
    Only the full evaluation (generated answers) is limited to one
    checkpoint.
- **What it does not change:** the loss, the run id and folders, the dev
  curve, the halt, the gate. Runs 10 and 11 stay as archived (not re-run).
- **How it is coded** (2026-12-28):
  - `trainer.choose_update`: D26's pick when it finds a drop, else the last
    check above the floor; it returns `"rule"` ("D26", "D35", or None when
    no check keeps the floor) beside `"rule_met"` (D26's rule found a drop),
    and `"order"` in that rule's order (D35: latest first) for the gate.
  - The SBU cell stops only when no check keeps the floor; it prints and
    saves the rule (`settings.json`, the learning-rate comparison).
- **Status:** decided by the user, 2026-12-28. Coded and checked
  2026-12-29: 472 tests, lint, the smoke test (every training variant took
  D35's path on the tiny model, saved `"rule": "D35"`, and ran through the
  gate and the evaluation).

### D36. Scope: Run 13 end to end, then seeds 123 and 456; no further experiments
- **The user's decisions, 2026-12-28:** D35's first quote; for the seeds,
  "All conditions, 3 seeds (Recommended)", asked with the cost below.
- **What:**
  - **The thesis's final SBU design is stage 2 (D34):** the re-encoded
    model (D33), reading B (the KL on the stored memory text, Eq. 3 as
    written, without the fallback; D24, D30), the memories in the prompts
    (D25), learning rate 1e-5, `max_length` 6912, D26's rule with D35.
  - **Every seed (42, 123, 456)** gets the same three conditions:
    - Original + memory (the original model with the full memory);
    - Mem-Only (the original model with the cleaned memory);
    - SBU (the D26/D35 checkpoint, after the gate).
    Each with the paper's metrics (forget, test and gen accuracy; MIA),
    McNemar's paired test per seed and split (D20), and the dev curve with
    the planted trace (D34).
  - **No further experiments:** no more learning rates, forget inputs or
    loss changes. A negative result is reported as it is.
  - **From Run 13's session 2 on, `LR_TUNING = False`** (amends D34 point
    4). The evaluation is decided before the dev curve, so the tuning stop
    has no purpose, and one setting for every remaining session avoids
    mistakes. Over several sessions, each resuming the last, the notebook
    runs: the rest of the pool, Original + memory, Mem-Only, the training,
    the gate, SBU.
  - **Seeds 123 and 456:** the same `OVERRIDES` plus
    `"data": {"seed": 123}` (then 456). The seed changes the forget set,
    the unlearning adapter's start, the batch order and the sampling (D4).
    Shared with seed 42, because their folders leave the run seed out:
    - the re-encoding adapter (it has its own `reencode.seed`), so every
      seed unlearns the same re-encoded model, as every seed would share
      the base model;
    - the pool, except the seed's new forget questions;
    - the original model's test and gen answers.
- **Not in the scope** (stated limitations):
  - **w/o Mem** (Table 6's fourth row) is not run: it needs its own
    training and evaluation, ~17 GPU-h per seed.
  - **The learning rate** 1e-5 is Run 11's and the field's (TOFU, MUSE,
    R-TOFU's forget01; D26), not tuned on the re-encoded model.
  - **Earlier results:** Run 9 (seed 42, no memory, Run 6's pick) stays the
    no-memory result. D19's plan to evaluate Run 6's design on seeds 123
    and 456 is replaced by this decision (D23–D25 had already put those
    seeds on hold).
- **Cost** (estimates: 72–74 s per answer on both T4s, measured in Runs 2
  and 4; the training from Run 11):
  - **Seed 42, ~51 GPU-h:**
    - the pool, ~16 h (session 1 does ~11 h);
    - Original + memory, ~10 h (100 forget + 200 test + 200 gen);
    - Mem-Only, ~3 h (only prompts whose memories change);
    - the training, ~7 h;
    - the gate, ~2.5 h (120 answers);
    - SBU, ~10 h;
    - plus each session's setup.
  - **Seeds 123 and 456, ~28 GPU-h each:**
    - the new forget questions' pool answers and the Original's forget
      answers, ~2 h each;
    - Mem-Only, ~3 h;
    - the training, ~7 h;
    - the gate, ~2.5 h;
    - SBU, ~10 h.
  - **In all, ~107 GPU-h:** about 4 weeks of Kaggle's weekly GPU quota.
- **How it is coded** (2026-12-28):
  - The aggregation cell averages Mem-Only over the seeds too, next to
    Original and SBU (each run record has held `mem_only` since D25, but
    only Original and SBU were averaged). McNemar's paired test stays
    Original vs SBU (D20).
  - A unit test runs the aggregation cell on three seeds' run records: the
    smoke test has one seed, so it never reaches the per-seed tables.
  - The notebook's reproducibility text, the `LR_TUNING` comment, the
    README's experiment order and CLAUDE.md give stage 2's settings for
    every seed.
- **Status:** decided by the user, 2026-12-28. Run 13 is seed 42.

## Decisions of 2027-01-01: Run 13's pool

### D37. A re-encoded model's pool takes no answers of the base model
- **Found in Run 13's session 1** (`v13-reencoded-b-lr1e-5`, 2026-12-28/29).
  The pool cell first copies earlier answers to the pool questions from
  `POOL_SOURCES` (Run 1's Original forget answers, kept since the pool was
  introduced) with `judge.merge_generations`, which matches the question id
  only. Those are the base model's answers. The session log says "100/800
  needed answered (… 100 copied from earlier runs)".
- **Measured** (the session's `results_export_v13.zip`):
  - the first 100 entries of the re-encoded model's pool
    (`pool/medqa_186c4455b7`), the 100 forget questions of seed 42, are
    byte-identical to Run 1's answers and to the base model's pool
    (`pool/medqa_4e025e7567`);
  - the other 580 entries are the re-encoded model's own: none equals the
    base pool's answer to the same question.
- **What the 100 copies would have affected, and what not:**
  - affected (diagnostics): the dev curve's forget-answer log-likelihood and
    box-letter confidence (`factory.dev_sets`), and the gate's printed
    forget rows (its reasoning check and behaviour condition);
  - not affected: reading B's forget loss (the stored memory text, D24), the
    retain loss (retain answers only), D26/D35's choice (zero-shot probes),
    the gate's pass/fail (dev answers only), the Original + memory and
    Mem-Only evaluations (their prompts carry memories, so their forget
    answers are generated, D25), and seeds 123 and 456 (Run 1 holds only
    seed 42's forget questions).
  - It still breaks D34's rule: everything "original" comes from the model
    being unlearned.
- **What:**
  1. With `reencode.enabled` the pool cell copies nothing from
     `POOL_SOURCES`.
  2. It removes from the pool every answer identical (same question, same
     response) to one of those base-model answers
     (`judge.drop_copied`) and prints the count. The removed questions are
     then answered by the re-encoded model, with the pool's usual seed.
     Without re-encoding nothing changes (the base model's pool may keep
     the base model's answers).
- **Paper:** not specified by the paper (the pool is our construction, v2).
- **Why:** the pool's answers must come from the model being unlearned
  (D34). Removing only the exact copies keeps the 580 answers the
  re-encoded model already wrote (~11 GPU-h).
- **Cost:** 100 answers, ~2 h (69.7 s per answer in session 1).
- **The re-encoded model's own answers** (the same 580 questions; parser
  v2; the pool's cut-off answers included):

  | questions | re-encoded | base model |
  |---|---|---|
  | dev (100) | 0.870 | 0.860 |
  | retain (480) | 0.892 | 0.894 |

  Re-encoding did not harm the reasoning answers. The copies scored the
  base model's 0.920 on the forget questions.
- **Also (the thesis table):** the run record keeps, per condition, the
  zero-shot dev and forget accuracy and the memory-text MIA AUC of the
  dev curve (update 0 for Original and Mem-Only, the evaluated update for
  SBU), so the three-seed table reports D30's two views and D26's numbers
  with mean ± std. Only in each seed's dev curve before.
- **Status:** found 2027-01-01, in the plan the user approved the same day.
  Coded and checked 2027-01-01: 475 tests, lint, the smoke test (18/18; the
  re-encoded variant prints "0 base-model answers removed (D37)" and "0
  copied"); `drop_copied` on a copy of session 1's pool removes exactly
  100 and keeps the 580 in order. Session 2 must log "100 base-model
  answers removed (D37)".
