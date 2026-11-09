# Design decisions

One entry per decision. The paper is Wang et al., "Agentic Unlearning: When
LLM Agent Meets Machine Unlearning" (arXiv:2602.17692 v1). Every "Paper"
line was checked against the paper text (`papers/sbu.md`, local only) and
cites its section; [paper_facts.md](paper_facts.md) has the full list.
Where the paper says nothing, the entry reads "not specified by the paper;
our choice". Runs and their numbers are in [experiments.md](experiments.md).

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
- **Status:** done.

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
- **Status:**
  - learning rate and batch size: done;
  - epochs: changed (planned): to be replaced by a number of updates
    chosen on a held-out dev set (see "Fixed training length" below).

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
  - **v1:** `factory.target_answer`, "The answer is X. <option
    text>\n\n\boxed{X}": no reasoning, CE on the answer tokens only.
  - **v2:** the original model's own full reasoning answers, complete
    answers only (not cut off), CE on the answer tokens.
- **Paper:** not specified by the paper; our choice. Eq. 3 gives
  CE(y, f_θ(x)) for (x, y) ∈ D_R without saying what y looks like (§3.2.2,
  Alg. 1 line 11).
- **Why:**
  - the risk was noted when v1 was introduced: "short retain answers
    discourage reasoning" (bcf56e5);
  - run 1 confirmed it.
- **Evidence:** run 1 SBU: 0% of responses contain `<think>`, the median
  answer is 16 tokens in the v1 form, and test fell 22 points.
- **Status:** planned.

## Forget KL tokens v1 → v2
- **What:**
  - **v1:** `losses.forget_loss_kl` averages KL(student ‖ reference) at
    temperature 2 over every non-padding token of the forget input. That
    input is the chat template, question, options, instruction and
    assistant header; it contains no answer tokens.
  - **v2:** the input is the question plus the original model's reasoning
    answer, and the KL covers only the answer tokens.
- **Paper:**
  - L_KL = E_{x∈D_F}[KL(p_θ ‖ p_θ0)], scaled by λ_F T² (Eq. 3), with
    p = softmax(z/T) (Eq. 4);
  - which token positions it covers is not specified by the paper (§3.2.2,
    Alg. 1 line 12). The choice of positions is ours.
- **Why:** averaging over every question token pushes the model towards
  uncertainty on medical question text in general, not only on the answers.
  This may hurt test and gen.
- **Evidence:** not separable in run 1 (masked by the loss of reasoning).
- **Status:** planned.

## Fixed training length and the 2000-question reasoning pool
- **What now:** an epoch is one pass over the retain set (500 batches) and
  the forget set is cycled, so training length scales with `retain_size`
  (run 1: 3 epochs = 1500 steps).
- **Planned:**
  - a fixed number of optimizer updates, not tied to the retain size;
  - retain samples drawn from a 2000-question reasoning pool: the original
    model's answers, generated once and shared by all seeds and QF sizes;
  - about 50 pool questions held out as a dev set for choosing the number
    of updates.
  - This pool is separate from the paper's 2000-entry memory store (§4.1).
- **Paper:** not specified by the paper; our choice. Alg. 1 has "iterations
  T_max" without a value.
- **Why:** the number of updates is chosen on held-out dev data, instead of
  the unjustified 3 epochs, and no longer depends on the retain size.
- **Evidence:** none yet.
- **Status:** planned.
