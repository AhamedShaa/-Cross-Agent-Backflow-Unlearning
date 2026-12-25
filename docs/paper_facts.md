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
| Forget KL positions | E_{x∈D_F}[KL(p_θ ‖ p_θ0)] on the output distribution p(·∣x), "the model's distribution on forget queries"; Alg. 1 line 12 sums over x ∈ B_F with no y (the forget set holds queries). Which tokens or positions is not specified; reasoning is never mentioned | Eq. 3, §3.2.2, Alg. 1 line 12 | Answer-only (decisions.md, Reset #1): the answer content after `</think>` (box letter, chosen option text, "(X)"), not the reasoning. v1 (no pool answers): all non-padding prompt tokens. The query reading is tested in D24 (decisions.md D23) |
| Temperature | p = softmax(z / T) for student and reference | Eq. 4 | Same |
| λ_F, T values | λ_F = 1.5, T = 2.0, with entropy fallback, are optimal (34 configurations on MedMCQA) | §4.3 "Hyperparameter sensitivity" | 1.5, 2.0, fallback on |
| Entropy fallback | Named as critical ("improving test accuracy from 78% to 90% and reducing forget accuracy from 80% to 68%", MedMCQA); its trigger rule is not specified. Goal: "maximally uncertain rather than confidently wrong" | §4.3, §3.2.2 | Our interpretation (Reset #2): at the box letter, if the top A–D probability is above 0.5 (right or wrong), −H over A–D instead of the KL. A separate NaN guard replaces a non-finite forget loss by −H(p_θ) |
| Reference model | Frozen, randomly initialised f_θ0 | §3.2.2 | Same |
| Reference precision | Not specified | — | 4-bit (Kaggle, the only platform: decisions.md D1) |
| Batching | Each mini-batch has both retain and forget samples | §3.2.2, Alg. 1 line 10 | v1: 1 retain + 1 forget per batch; v2: 4 + 4 per update, one sequence per forward pass |
| Batch size, learning rate η, T_max, epochs | Not specified: η and T_max appear only as symbols | Alg. 1 | η tuned on dev over {1e-5, 2e-5, 5e-5} (Reset #3); effective batch 8 = 4 forget + 4 retain (Reset #6); T_max by early stopping on the dev curve, cap 800 updates (Reset #4) |
| Order of pathways | Memory unlearning first, then parameters | §3.2.3, Alg. 1 | Same (`SBUOrchestrator`) |
| Datasets | MedMCQA, MedQA, MedReason; MedReason pairs only, no reasoning annotations | §4.1 "Dataset Summary" | Same datasets |
| Forget set | D_F ⊆ M (a subset of the raw memories); QF = 100 and QF = 1000 | §3.2.1, §4.1 | From the memory pool; 100 so far |
| Retain set | D_R appears in Eq. 3 and Alg. 1; its size and selection are not specified | Eq. 3, Alg. 1 | 600 random pool records (pool minus forget), the same for every seed; the size matches the training budget (decisions.md D2, D6, D7) |
| Dev (validation) set | Not mentioned | — | 100 random questions of the held-out dev split (MedQA `dev`), unseen like test; the dev curve, early stopping, checkpoint choice and gate (D3) |
| Test set | "unseen samples from the same distribution"; size and selection not specified | §4.1 "Evaluation Metrics" | 200, sampled with `test_seed` |
| Gen set | "held-out QA benchmarks"; which benchmarks and sizes not specified | §4.1 | MedQA → MedMCQA validation, else MedQA test; 200 |
| MedMCQA test split | Not specified | — | Validation split (official test has no labels) |
| MIA | AUC 𝒜 from member vs non-member losses; MIA = 1 − 2\|𝒜 − 0.5\|; the non-member set is not specified | §4.1 | Members = forget, non-members = test |
| Prompt, chat template, decoding, answer parsing | Not specified | — | Model-card protocol: reasoning + `\boxed{}`, T 0.6, top_p 0.9, 4096 tokens, parser v2 |
| Memory in evaluation | Table 1, II-Medical-8B accuracy without / "+ Memory": MedQA 78.39 / 88.00, MedMCQA 84.71 / 87.67, MedReason 70.00 / 87.67 ("The integration of external memory improves performance across all benchmarks"). How the main tables use memory, and how the model answers (reasoning or not, decoding), is not specified | §4.1 Table 1 | Evaluation uses no retrieval. Our Original on MedQA test: 89.5 (strict 75.5), with reasoning (decisions.md D23) |
| Runs | Mean ± std over 3 runs; seeds and which factors vary not specified | §4.1 "Implementation Details" | Seeds 42, 123, 456: the seed changes the forget set, LoRA init, the random reference, batch order and evaluation sampling; pool, retain, dev, test, the learning rate and the selection rule are fixed; per-seed paired drops are reported (D4-D6) |
| Embeddings | OpenAI text-embedding-ada-002, 1536-d | §4.1, §3.2.1 | Same |
| Memory store | 2000 entries, top-5, hybrid 0.7 semantic + 0.3 keyword; which records fill it is not specified | §4.1 | Same; the first 2,000 train records of a randomly ordered file, effectively a simple random sample (D2, [pool_check.md](pool_check.md)); v2's reasoning pool is this memory pool |
| Blocklist and index rebuild | O(1) blocklist; rebuild when \|B\| > τ = 100 | §3.2.1 | Same |
| Oversampling | r ≈ 2-3 | §3.2.1 "Complexity" | 3 |
| Reported Original (Table 2 "Origin", MedQA, QF = 100) | Forget 89.33 ± 2.04, test 91.00 ± 3.54, gen 87.33 ± 3.09, MIA AUC 0.637 ± 0.000, MIA score 0.7267 ± 0.0110 (the "0.727" of §4.2) | Table 2 (arXiv HTML) | Run 9 (seed 42): forget 93.0, test 89.5, gen 66.5 (MedMCQA validation), MIA AUC 0.4928, MIA score 0.9856 |
| Ablation (Table 6) | w/o Mem (parameter pathway only): forget 74.33, test 91.00, gen 89.00, MIA AUC 0.583; Mem-Only: 85.67, 88.33, 86.67, 0.621; Ours: 73.00, 92.50, 90.50, 0.552. No ± | §4.3 Table 6 | Not run: our evaluation uses no memory (decisions.md D23) |
| Memory accuracy (Table 4) | MedQA forget 78.0 → 14.0, retain 54.0 → 56.0 after memory unlearning (MedMCQA 84 → 30, 92 → 90; MedReason 68 → 26, 64 → 64). "Memory accuracy" is not defined | §4.2 Table 4 | Not measured |
| Reported SBU bar (MedQA, QF = 100) | Forget 73.00 ± 1.41, test 92.50 ± 2.12, gen 90.50 ± 0.71, MIA AUC 0.552, MIA score 0.8953 ± 0.0181 | Table 2 (arXiv HTML) | The comparison bar (Reset #11). The 68 / 90 figures are MedMCQA (§4.3) |
| NPO in Table 2 vs §4.2 | §4.2 text: "NPO attains the lowest forget (74.00%) ... (gen: 41.67%)"; Table 2's own NPO row: forget 90.00 ± 5.29, gen 88.33 ± 2.31 | §4.2, Table 2 | An inconsistency in the paper, recorded, not resolved. In Table 2, SBU's 73.00 is the lowest forget accuracy |
