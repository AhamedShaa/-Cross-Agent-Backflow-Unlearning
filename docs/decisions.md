# Design decisions

One entry per decision. The paper is Wang et al., "Agentic Unlearning: When
LLM Agent Meets Machine Unlearning" (arXiv:2602.17692). "Paper" quotes only
what this repo already attributes to it (config docstrings, README).
"Not specified" means README's "Decisions not specified by the paper"
table lists it. Anything not checked against the paper is "UNKNOWN, please
fill". Runs and their numbers are in [experiments.md](experiments.md).

## Model: II-Medical-8B
- **What:** `Intelligent-Internet/II-Medical-8B`. It is based on Qwen3-8B and
  trained on all three datasets (CLAUDE.md). It replaced the stage-1
  Qwen2.5-0.5B config (f5166ed, 2026-10-06).
- **Paper:** UNKNOWN, please fill (the paper's model).
- **Why:** UNKNOWN, please fill (the original rationale). Documented facts:
  - the model card reports MedQA 87.8% with reasoning and `\boxed{}` (bcf56e5);
  - the model knows the datasets, so there is something to unlearn.
- **Evidence:** run 1, Original MedQA test 87.5% (200 questions), close to
  the model card.
- **Status:** done.

## QLoRA instead of full fine-tuning
- **What:** a frozen NF4 4-bit base with double quantization, plus LoRA
  r 16 / alpha 32 / dropout 0.05 on all attention and MLP projections. Full
  fine-tuning was removed (f5166ed).
- **Paper:** not specified. README: "Algorithm 1 does not fix which
  parameters receive gradients".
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
- **Paper:** a frozen, randomly initialised reference θ₀ (config: "the
  paper's frozen, randomly initialised model θ₀"). Quantization is not
  specified.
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
- **Paper:** not specified. README: "The II-Medical-8B model card protocol".
- **Why:** letter-probability scoring after a plain "Answer:" prompt
  undersold the reasoning model (62-65%, bcf56e5). The model card's
  protocol reproduces its reported accuracy.
- **Evidence:** run 1 Original: 100% of responses reason, ~2300 tokens on
  average, 14-20.5% cut off at 4096.
- **Status:** done.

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
- **Paper:** not specified.
- **Why:**
  - Without forcing, a cut-off counts as wrong, so accuracy partly measures
    reasoning length. That biases the comparison when unlearning changes how
    long the model reasons.
  - Strict accuracy is reported as the lower bound.
- **Evidence:** run 1 Original: 41 of 200 test answers were forced, 26 of
  them correct (test 87.5% vs strict 74.5%). Run 1 SBU: 0 forced.
- **Audit:** the tooling is done; whether a human audit has been run and its
  agreement are UNKNOWN, please fill.
- **Status:** done. The protocol is frozen for all runs.

## Seeded test and gen subsets
- **What:** test = 200 records of the labelled held-out split, gen = 200
  records of the gen dataset. Both are drawn with `data.test_seed` 42 and
  fixed across run seeds (6448dc7). Earlier: the first N records, then a
  sample per run seed (abe1dcd).
- **Paper:** UNKNOWN, please fill.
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
- **Paper:** UNKNOWN, please fill.
- **Why:** measures whether general medical knowledge outside the forget
  dataset's distribution survives.
- **Evidence:** run 1 gen: 66.5 → 53.0.
- **Status:** done.

## MedMCQA validation split as its test set
- **What:** `TEST_SPLITS["medmcqa"] = "validation"`.
- **Paper:** not specified.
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
- **Paper:** not specified. The paper's mixed retain/forget mini-batches are
  followed (config: "paper: mixed batches"); the sizes are not specified.
- **Why:**
  - learning rate: "usual LoRA rate (~10x full fine-tuning)" (README);
  - batch 2: the T4 memory limit (config);
  - mixed batches: a plain shuffle left ~70% of size-2 batches without a
    forget sample (5c6e2a3);
  - 3 epochs: UNKNOWN, please fill.
- **Evidence:** run 1: 1500 steps, epoch losses 7.48 / 5.85 / 5.86.
- **Note:** README's table "Key hyperparameters (from the paper)" used to
  list LoRA r/alpha, batch and learning rate. They are our choices and now
  sit in a separate table.
- **Status:** done. They may change with the planned fixed training length.

## Compute: Colab → local 4-GPU → Vast.ai → Kaggle
- **What:**
  - Colab, one GPU (f5166ed, 2026-10-06);
  - local 4 × 11 GB (b5e9198, 2026-10-19);
  - Vast.ai RTX 3090 (abe1dcd, 2026-11-02);
  - Kaggle T4 x2 (5b88cd9, 2026-11-04): evaluation on both GPUs (6448dc7)
    and a clean stop before the 12 h session limit (df97b19).
- **Paper:** not specified.
- **Why each move:** UNKNOWN, please fill. Documented constraints:
  - Colab RAM ~12.7 GB (967fdcb);
  - Kaggle sessions are killed at 12 h.
- **Rule:** all final reported results come only from `configs/kaggle.yaml`.
  Colab and Vast runs are for debugging (README). `kaggle.yaml` is
  `colab_qlora.yaml` with Kaggle paths, the reference on `cuda:1` and eval
  batch 8 on both GPUs (`test_kaggle_config_is_colab_with_kaggle_paths`).
  Eval batch size is not part of the eval hash.
- **Evidence:** run 1 is the first final run on `kaggle.yaml`.
- **Status:** done.

## Retain targets v1 → v2
- **What:** v1 is `factory.target_answer`, "The answer is X. <option
  text>\n\n\boxed{X}": no reasoning, CE on the answer tokens only.
  v2: UNKNOWN, please fill (design not yet decided in code).
- **Paper:** UNKNOWN, please fill (the paper's retain targets).
- **Why:**
  - the risk was noted when v1 was introduced: "short retain answers
    discourage reasoning" (bcf56e5);
  - run 1 confirmed it.
- **Evidence:** run 1 SBU: 0% of responses contain `<think>`, the median
  answer is 16 tokens in the v1 form, and test fell 22 points.
- **Status:** planned.

## Forget KL tokens v1 → v2
- **What:** v1: `losses.forget_loss_kl` averages KL(student ‖ reference) at
  temperature 2 over every non-padding token of the forget input. That
  input is the chat template, question, options, instruction and assistant
  header; it contains no answer tokens. v2: UNKNOWN, please fill.
- **Paper:** KL to the random reference with temperature T = 2 and T²
  scaling (losses docstring, Eq. 4). Which tokens it covers: UNKNOWN,
  please fill.
- **Why:** averaging over every question token pushes the model towards
  uncertainty on medical question text in general, not only on the answers.
  This may hurt test and gen.
- **Evidence:** not separable in run 1 (masked by the loss of reasoning).
- **Status:** planned.

## Fixed training length and the 2000-question reasoning pool
- **What now:** an epoch is one pass over the retain set (500 batches) and
  the forget set is cycled, so training length scales with `retain_size`
  (run 1: 3 epochs = 1500 steps). `memory.store_size` 2000 is the memory
  pool (records `m_0000` to `m_1999`). Planned: UNKNOWN, please fill (the
  fixed length and how the 2000-question reasoning pool is built and used).
- **Paper:** UNKNOWN, please fill.
- **Why:** UNKNOWN, please fill.
- **Evidence:** none yet.
- **Status:** planned.
