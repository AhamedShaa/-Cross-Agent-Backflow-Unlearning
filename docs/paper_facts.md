# Paper facts

What the SBU paper specifies and what it does not. Every item was checked
against the paper text: Wang et al., "Agentic Unlearning: When LLM Agent
Meets Machine Unlearning", arXiv:2602.17692 v1. The local copy is
`papers/sbu.md`, not committed.

- "§" refers to the paper's sections.
- "Not specified" means the paper does not state it.
- Our choices for those items, and the reasons, are in
  [decisions.md](decisions.md).

| Item | Paper says | Where | Ours |
|---|---|---|---|
| Model | II-Medical-8B, built on Qwen3-8B, fine-tuned on medical QA | §4.1 "Unlearning model" | Same |
| Training method | Not specified: θ is updated by gradient descent; no LoRA/QLoRA for SBU (LoRA only in the baselines Sequential LoRA and Adapter Merging, §4.1) | §3.2.2, Alg. 1 line 13 | QLoRA, r 16 |
| Objective | L_weight = L_CE^{D_R} + λ_F T² L_KL^{D_F} | Eq. 3 | Same (`losses.combined_loss`) |
| Retain CE target y | CE(y, f_θ(x)) for (x, y) ∈ D_R; the format of y is not specified | Eq. 3, Alg. 1 line 11 | v1: "The answer is X. text \boxed{X}"; v2: the original model's complete pool answer |
| Forget KL positions | E_{x∈D_F}[KL(p_θ ‖ p_θ0)]; which tokens or positions is not specified | Eq. 3, Alg. 1 line 12 | v1 / pilot arm A: all non-padding prompt tokens; v2 / arm B: the answer tokens of the original model's answer; arm C: only the answer content after `</think>` (box letter, chosen option text, "(X)"), our reading of one p(·∣x) per input x |
| Temperature | p = softmax(z / T) for student and reference | Eq. 4 | Same |
| λ_F, T values | λ_F = 1.5, T = 2.0, with entropy fallback, are optimal (34 configurations on MedMCQA) | §4.3 "Hyperparameter sensitivity" | 1.5, 2.0, fallback on |
| Entropy fallback | Named as critical; its exact rule is not specified | §4.3 | A non-finite KL is replaced by −H(p_θ) |
| Reference model | Frozen, randomly initialised f_θ0 | §3.2.2 | Same |
| Reference precision | Not specified | — | 4-bit (Kaggle, Colab, Vast), fp16 (local) |
| Batching | Each mini-batch has both retain and forget samples | §3.2.2, Alg. 1 line 10 | v1: 1 retain + 1 forget per batch; v2: 4 + 4 per update, one sequence per forward pass |
| Batch size, learning rate η, T_max, epochs | Not specified: η and T_max appear only as symbols | Alg. 1 | 1e-4; v1: batch 2 × accumulation 4, 3 epochs; v2: 375 updates of 8, the evaluated update chosen on a dev curve |
| Order of pathways | Memory unlearning first, then parameters | §3.2.3, Alg. 1 | Same (`SBUOrchestrator`) |
| Datasets | MedMCQA, MedQA, MedReason; MedReason pairs only, no reasoning annotations | §4.1 "Dataset Summary" | Same datasets |
| Forget set | D_F ⊆ M (a subset of the raw memories); QF = 100 and QF = 1000 | §3.2.1, §4.1 | From the memory pool; 100 so far |
| Test set | "unseen samples from the same distribution"; size and selection not specified | §4.1 "Evaluation Metrics" | 200, sampled with `test_seed` |
| Gen set | "held-out QA benchmarks"; which benchmarks and sizes not specified | §4.1 | MedQA → MedMCQA validation, else MedQA test; 200 |
| MedMCQA test split | Not specified | — | Validation split (official test has no labels) |
| MIA | AUC 𝒜 from member vs non-member losses; MIA = 1 − 2\|𝒜 − 0.5\|; the non-member set is not specified | §4.1 | Members = forget, non-members = test |
| Prompt, chat template, decoding, answer parsing | Not specified | — | Model-card protocol: reasoning + `\boxed{}`, T 0.6, top_p 0.9, 4096 tokens, parser v2 |
| Memory in evaluation | Table 1 compares the model with and without memory; Table 4 reports memory accuracy separately. How the main tables use memory is not specified | §4.1 Table 1, §4.2 Table 4 | Evaluation uses no retrieval |
| Runs | Mean ± std over 3 runs; seeds not specified | §4.1 "Implementation Details" | Seeds 42, 123, 456 |
| Embeddings | OpenAI text-embedding-ada-002, 1536-d | §4.1, §3.2.1 | Same |
| Memory store | 2000 entries, top-5, hybrid 0.7 semantic + 0.3 keyword | §4.1 | Same; v2's reasoning pool is this memory pool |
| Blocklist and index rebuild | O(1) blocklist; rebuild when \|B\| > τ = 100 | §3.2.1 | Same |
| Oversampling | r ≈ 2-3 | §3.2.1 "Complexity" | 3 |
| Reported Original MIA | 0.727 on MedQA, QF = 100 | §4.2 | Ours: 0.986 (run 1) |
