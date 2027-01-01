# SBU: Synchronized Backflow Unlearning

Reproduction of "Agentic Unlearning: When LLM Agent Meets Machine Unlearning" (arXiv:2602.17692). No official code was released; this implementation is built from scratch.

## What the project does

LLM agents store knowledge in two places: model weights and external memory (ChromaDB). When you delete information from one, it can "backflow" back from the other. SBU prevents this by cleaning both simultaneously in the right order.

- **Memory pathway**: dependency-aware deletion with blocklist, reference counting, and audit trail
- **Parameter pathway**: KL-to-random alignment that makes the model uncertain on forget queries, trained as LoRA adapters on a 4-bit base (QLoRA)
- **Ordering rule**: memory cleanup MUST run before parameter training — violating this lets dirty retrieval context re-enter gradients

## Project structure

```
sbu-project/
├── sbu/                        # Core Python library (installable package)
│   ├── config.py               # YAML config loader (typed, validated) + paper defaults
│   ├── factory.py              # Builds model, memory system, trainer, splits from a config
│   ├── agent.py                # Retrieve-generate-write agent loop
│   ├── orchestrator.py         # Dual-pathway unlearning coordinator (enforces ordering)
│   ├── memory/
│   │   ├── store.py            # ChromaDB wrapper (all 4 memory types)
│   │   ├── retriever.py        # Hybrid search: 0.7 semantic + 0.3 BM25
│   │   ├── writer.py           # Provenance-tracked writes (required for cascading delete)
│   │   ├── graph.py            # Dependency graph + reference counting
│   │   ├── blocklist.py        # O(1) hash-set filter — blocks IDs before physical delete
│   │   ├── audit.py            # SHA-256 hash-chain tamper-evident log
│   │   └── unlearner.py        # 6-step memory deletion pipeline
│   ├── eval/
│   │   ├── mcq.py              # MCQ accuracy: reasoning + \boxed{} answer (model-card protocol)
│   │   ├── mia.py              # Loss-based membership inference (AUC, MIA score)
│   │   ├── sampling.py         # Sampling checks: χ², KS, file order, overlap (notebook section 1b)
│   │   ├── significance.py     # McNemar's exact paired test + Holm (aggregation cell; D20)
│   │   ├── results.py          # Atomic JSON/CSV/figure writers for results and thesis/
│   │   ├── judge.py            # Generation + LLM-as-judge (OpenRouter, cached)
│   │   ├── agent_loop.py       # Single-agent backflow protocol (Figure 6, MockLLM)
│   │   └── cross_agent_backflow.py  # Coordinator/Worker backflow experiment
│   ├── multiagent/             # Coordinator, Worker, MessageBus (C2), TraceLogger
│   ├── detection/
│   │   └── fact_leak_detector.py  # Embedding + LLM-judge leak detection per channel
│   └── parameter/
│       ├── losses.py           # KL-to-random + CE (paper Eq. 3) + confidence-triggered entropy fallback + NaN guard
│       ├── data.py             # Chat-format dataset + MixedBatchSampler (every batch: retain + forget)
│       ├── lora_utils.py       # LoraConfig (all attention + MLP projections, alpha = 2r)
│       ├── reencode.py         # D33: re-encoding adapter on the stored memories, merge into the base, the trace check
│       └── trainer.py          # LoRA student vs. frozen random/uniform reference
├── notebooks/                  # 8 Jupyter notebooks (primary entry points)
│   ├── 01_memory_pipeline.ipynb
│   ├── 02_parameter_pathway.ipynb
│   ├── 03_medqa_experiments.ipynb
│   ├── 04_medmcqa_experiments.ipynb
│   ├── 05_medreason_experiments.ipynb
│   ├── 06_agent_loop_eval.ipynb
│   ├── 07_ablation_studies.ipynb
│   └── 08_cross_agent_backflow.ipynb
├── scripts/
│   ├── download_data.py        # Downloads MedQA/MedMCQA/MedReason from HuggingFace
│   ├── generate_notebooks.py  # Regenerates all notebooks programmatically
│   ├── export_audit.py         # Blind parser audit: audit.csv (visible) + audit_key.csv (hidden)
│   ├── score_audit.py          # Parser-vs-human agreement per group of a labelled audit
│   ├── reparse.py              # Re-score saved responses with the current parser (no GPU)
│   ├── smoke_notebooks.py      # Runs notebooks 03-04 end to end locally (tiny model) before a push
│   ├── stopping_analysis.py    # Stopping-rule sensitivity + trade-off figure from archived dev curves (D22)
│   └── thesis_assets.py        # Rebuilds thesis_assets/ from its ASSETS list (byte-for-byte copies; --check)
├── configs/
│   ├── kaggle.yaml             # THE experiment: II-Medical-8B, QLoRA, Kaggle GPU T4 x2, /kaggle/working output
│   └── local_smoke.yaml        # tiny-model notebook check (scripts/smoke_notebooks.py), never for results
├── data/                       # Downloaded datasets — gitignored
├── tests/                      # pytest suite (offline: no GPU / API key)
├── docs/
│   ├── experiments.md          # One entry per finished run: setup, results, diagnostics, finding
│   ├── results_index.md        # Every run: status, headline, files (downloads, archive, tag, notebook); thesis map
│   ├── paper_facts.md          # What the paper specifies / does not, with sections (verified)
│   ├── pool_check.md           # The sampling checks' numbers (same functions as the notebook)
│   ├── figures/                # Analysis figures and tables from archived runs (scripts/stopping_analysis.py)
│   └── decisions.md            # One entry per design decision: what, paper, why, evidence, status
├── results_archive/            # Frozen copies of finished runs (never written by a run)
├── thesis_assets/              # The archived figures and tables per thesis section (generated; MANIFEST.csv)
├── pyproject.toml              # Dependencies + black/ruff/pytest config
├── uv.lock                     # Locked dependency versions
├── Makefile                    # install / test / lint / format shortcuts
├── .pre-commit-config.yaml     # black, ruff, nbstripout hooks
├── requirements-kaggle.txt     # Kaggle install list: exact == pins (smoke run c8a8ae8)
└── .env.example                # Template for required environment variables
```

## Environment variables

Only one variable is required:

| Variable | Purpose | Where used |
|---|---|---|
| `OPENROUTER_API_KEY` | `text-embedding-ada-002` embeddings via OpenRouter; also for LLM calls via `agent.py` | `sbu/memory/store.py`, notebooks |

Without a key, `MemoryStore` will raise at construction. The notebooks fall back to ChromaDB's default embeddings when the key is absent.

## Key hyperparameters

| Parameter | Value | Controls |
|---|---|---|
| `lambda_F` | 1.5 | Forget-vs-retain loss balance |
| `T` (temperature) | 2.0 | KL softmax temperature; loss multiplied by T² |
| `top_k` | 5 | Retrieval results per query |
| `tau` | 100 | Blocklist size threshold that triggers index rebuild |
| `semantic_weight` | 0.7 | Hybrid search: semantic component |
| `keyword_weight` | 0.3 | Hybrid search: BM25 keyword component |
| `lora.r` / `lora.alpha` | 16 / 32 | LoRA rank and scaling (alpha = 2r) |
| `learning_rate` | 2e-5 (tuned on dev over {1e-5, 2e-5, 5e-5} on seed 42 by the pre-registered rule, then fixed; D19) | AdamW on the LoRA adapters |
| `fallback_threshold` | 0.5 | Entropy fallback fires at the box letter when the top A–D probability is above it |
| `utility_floor` | 0.95 | D26: stop at the first epoch whose zero-shot dev accuracy is below 95% of the original's; the evaluated checkpoint is the lowest forget accuracy above it if it fell below the original's, else the last check above it (D35); the gate's reasoning accuracy floor |
| `batch_size` / `forget_per_batch` | 8 / 4 | Each update = 4 retain + 4 forget sequences, each run alone (`micro_batch_size` 1) |
| `gradient_accumulation_steps` | 1 | Effective batch 8 per optimizer update |

## Setup commands (in order)

```bash
# 1. Install uv (once, system-wide)
pip install uv
# or on Linux/Mac: curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install all dependencies (creates .venv automatically)
uv sync --extra dev

# 3. Copy env template and fill in your OpenRouter key
copy .env.example .env         # Windows
# cp .env.example .env         # Linux/Mac

# 4. Register the Jupyter kernel (run once — makes it selectable in VS Code / JupyterLab)
uv run python -m ipykernel install --user --name sbu --display-name "SBU Project (Python 3.11)"
# Then select "SBU Project (Python 3.11)" in the kernel picker when opening any notebook

# 5. Download datasets (~2-3 GB)
uv run python scripts/download_data.py

# 6. Launch notebooks
uv run jupyter lab

# 7. Run tests (no GPU / API key needed)
uv run pytest tests/ -v

# 8. Enable git hooks (black, ruff, notebook output stripping)
uv run pre-commit install
```

## Research log

After every run or design change, update `docs/experiments.md` and `docs/decisions.md` in the same commit. A finished run is also archived: its results folder goes to `results_archive/<run name>/` with a README (what, config, commit, dates), and its commit gets a git tag. It also gets a row in `docs/results_index.md`, and its thesis figures and tables an `ASSETS` entry in `scripts/thesis_assets.py` (then rebuild `thesis_assets/`; `tests/test_thesis_assets.py` checks the copies). Archived folders are never edited or overwritten (`test_no_config_writes_into_the_results_archive`). Values come from the code, configs, results files and git history; anything not found is written "UNKNOWN, please fill".

Before implementing or documenting anything described as "following the paper", check `papers/` and `docs/paper_facts.md` and cite the section. If the paper does not state it, write "not specified by the paper; our choice" and record the reason in `docs/decisions.md`. Never present our choices as the paper's. (`papers/` holds local text copies of the papers and is gitignored: never commit or publish it.)

Loss and training design (the user's decision, 2026-12-16; supersedes the 2026-11-26 / 12-08 time limit and the three-arm pilot): the earlier parameter runs (Runs 1–3, arm A) are debugging, not results (learning rate 1e-4, an entropy fallback that never fired): their numbers are not reported and not used to justify any parameter; they stay in git history and `results_archive/`. The current design is docs/decisions.md, "Reset 2026-12-16: current design": answer-only forget loss, the confidence-triggered entropy fallback, learning rate tuned on dev over {1e-5, 2e-5, 5e-5}, early stopping on the dev curve. The sampling and run design is docs/decisions.md, "Decisions of 2026-12-18" (D1-D9; the user's decisions): Kaggle only; every set a seeded simple random sample with visible checks (no stratification: the data has no content groups); dev = 100 random questions of the held-out dev split (unseen, like test); retain = a fixed random 600 of the pool (sized by the training budget); the same stopping/selection rule for every seed; thesis tables and figures saved. The NaN-guard bug found in Run 4 (docs/decisions.md, "Decisions of 2026-12-21", D12-D15; the user's decisions): an empty KL group adds 0; the forget-loss version is in the run id; a NaN-guard firing stops the run; a forget answer without answer content stops before training. Run 4 is invalid. The learning-rate grid and the mentions target (Runs 5–8, docs/decisions.md, "Decisions of 2026-12-23", D16-D19; the user's decisions): no rate is selective with the answer-only target (Runs 5–7), and neither is the answer's-mentions target (D18, forget-loss version 3, Run 8; its code is at `8001145`). Main is the answer-only target again (version 2). The pre-registered rule's pick, 2e-5 at update 10 (Run 6), gets the full evaluation on seeds 42, 123 and 456 (seed 42 reuses Run 6's trained run, `medqa_98c43d5619`); the other runs stay unevaluated. Thesis scope (docs/decisions.md, "Decisions of 2026-12-24", D20-D21; the user's decisions): MedQA, QF = 100, SBU only, three seeds, with McNemar's paired test per seed; the multi-agent extension (notebook 08) is future work (confirmed 2026-12-25). Seed 42's evaluation is Run 9 (forget 93.0 before and after, no paired test significant); why the paper's numbers are not reproduced is D23 ("Decisions of 2026-12-25"); the paper's literal forget input (D24: the query, A, or the stored memory, B) with the agent's memories in training and evaluation and Table 6's four conditions (D25, the user's decisions 2026-12-25) is tested next, and seeds 123/456 wait for it. The defence of the training length and the stopping rule (the field's rules, the rule's sensitivity at +3/5/10%, random forget sets) is D22; `trainer.choose_update(curve, rise=...)` takes another limit for that analysis only. The training length and checkpoint choice follow the literature's rules with accuracy (D26: zero-shot utility every epoch, 95% floor, ≤ 5 epochs, a reasoning-accuracy gate), and the memory embeddings are cached (D27: `embedding.cache_dir`, `memory.store.CachedEmbeddingFunction`). Every check also records R-TOFU's ZeroThink zero-shot accuracy beside WMDP's as a diagnostic (`factory.probe_set(style="zerothink")`, `*_zerothink_acc`; the D26 amendment). Every result file is downloadable (D28). v8 (2026-12-26) lost its session to a pool-folder bug and found the training limit with memories (D29, "Decisions of 2026-12-26"): the pool folder ignores the memory settings; a training text longer than `parameter.max_length` raises (`data.LONG_TEXTS`; the dev curve's texts are cut and logged); every memory session sets `"parameter": {"max_length": 6912}` in `OVERRIDES` (kaggle.yaml keeps 4608 for the no-memory runs); with memories the SBU cell runs `memory_test` before training; a `SessionTimeUp` writes both download zips first (the config cell's handler). Readings A and B run Eq. 3 as written, without the entropy fallback, and the thesis reports two views of "forgotten": the paper's (forget accuracy down) and the never-seen view (forget vs test, MIA) (D30, the user's decision 2026-12-26). Run 10 (reading A with memories, lr 1e-5) is not selective: the KL on the query falls 93% but the forget answers do not change (zero-shot forget 63 -> 62). The memory text (the question stem + the correct option's text, no options or letter) and the saved retrieval contexts are D31: every memory session restores Run 10's output (embeddings + `retrieval_*.json`). The notebook shows every step (D32: one stored memory, a forget question's contexts, the training texts with the loss tokens marked, `thesis/results/what_the_model_sees.html`). Run 11 (reading B, the stored memory, as written, with memories, lr 1e-5; the user's decision 2026-12-27) is not selective either: the KL on the memory text falls 91%, zero-shot forget 63 -> 64, no checkpoint meets D26's rule. The two causes (no forget-specific trace in the original weights; the KL of A and B on the question or memory text, not on the answer) are D23's amendment of 2026-12-28. Next: re-encode the stored memories into the model, with a cheap check first (D33, the user's decision 2026-12-28): the `reencode` config section (off by default: every earlier id unchanged), `sbu/parameter/reencode.py`, notebook section 1c and the check cell after the model cell; a session with `OVERRIDES = {"reencode": {"enabled": True}}` and `REENCODE_CHECK = True` measures the pre-registered check and stops. Run 12 (2026-12-28) passed both bars, but the trace is bound to the memory-text format (memory-text MIA 0.45 -> 0.98; zero-shot forget 0.64 = dev, chat MIA 0.53). Stage 2 (D34, the user's decision 2026-12-28): the re-encoded model's own pool, then reading B at 1e-5 with memories (Run 11's settings), the planted trace measured at every dev check; restore v10's output (retrieval files, embeddings) and v12's (the adapter). Every run, its files and the thesis sections are indexed in `docs/results_index.md`; `thesis_assets/` holds the thesis figures and tables, copied by `scripts/thesis_assets.py`. The final design and scope (D36, the user's decision 2026-12-28): Run 13 (stage 2, seed 42) is evaluated end to end, then seeds 123 and 456 with the same settings, each with Original + memory, Mem-Only and SBU; no further experiments (w/o Mem not run). When D26's rule finds no forget drop, the last check above the floor is evaluated (D35). Run 13's session 1 (2026-12-29) found 100 base-model answers in the re-encoded model's pool (D37): removed and answered again in session 2. The run record and the three-seed table also hold the dev curve's zero-shot accuracies and memory-text MIA at the evaluated update (D37). Do not propose further loss or method changes without the user's decision; report results, including negative ones, as they are.

## Development workflow

- `make format`: black + `ruff check --fix`
- `make lint`: `ruff check` + `black --check` (what CI runs)
- `make test` / `make test-cov`: pytest, optionally with coverage
- Notebooks are **generated** by `scripts/generate_notebooks.py`. Edit the generator, then run `uv run python scripts/generate_notebooks.py`; direct edits to `.ipynb` files are lost on the next regeneration.
- Before pushing a change to the generator or to anything the notebooks call, run `uv run python scripts/smoke_notebooks.py` (a CUDA GPU; downloads the tiny `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` once). It executes the generated notebooks 03 and 04 cell by cell, as Kaggle does, with `configs/local_smoke.yaml` (kaggle.yaml's v2 settings on the tiny model, output in `outputs/smoke/`), plus the pool cell's own generation, 03 in full with four `OVERRIDES` variants (D24, D25: the query; memory + query; memory + record; memory w/o Mem), and 05's v2 stop (in the splits cell: MedReason has no held-out dev split); every full run must print the views of every step (D32). Push only when it passes: unit tests do not run notebook cells. A function a notebook imports from a package (`from sbu.eval import ...`) must be exported there.

**Why uv over pip:** `uv sync` installs everything in one step (10-100× faster than pip), and `uv.lock` captures exact hashes for every transitive dependency — not just top-level pins.

## Configuration and hardware

Every model, hardware and hyperparameter setting lives in one YAML file; source code never changes between runs. The experiment runs **only on Kaggle** (GPU T4 x2; docs/decisions.md, D1): `Intelligent-Internet/II-Medical-8B` (Qwen3-8B based, trained on all three datasets) with a frozen 4-bit random reference (`reference.mode: random`, `quantize: true`, on `cuda:1`) in `configs/kaggle.yaml`; every reported result comes from it. `configs/local_smoke.yaml` is the same on a tiny model, for the local pre-push smoke test only.

- The parameter pathway is **QLoRA**: the student's base weights are loaded in 4-bit (`quantization`) and frozen; `get_peft_model` attaches LoRA adapters (`lora` section) and only they train. Full fine-tuning is not supported.
- `reference.mode: random` uses the paper's frozen, randomly initialised model θ₀ (never given adapters): 4-bit with `quantize: true` (~6 GB); fp16 with `quantize: false` (~16 GB, not used on Kaggle). `uniform` (the dataclass default, and the T4 out-of-memory fallback) uses a uniform KL target and loads no reference model.
- `model.dtype: auto` (the unquantized embeddings, norms and lm_head) resolves to bfloat16 on GPUs with native bf16 (L4, A100) and to float16 otherwise when the base is 4-bit (`factory.student_dtype`; float32 would cost ~2.5 GB more on a T4); `quantization.bnb_compute_dtype: auto` likewise. The losses compute in float32. A 4-bit model is placed whole on GPU 0 (`device_map: null`); the notebook's load cell frees a previous copy first, so it can be re-run.
- One input format everywhere: `factory.user_prompt(record)` (MCQ: question + options + "reason step by step ... \boxed{}"; MedReason: the question) inside the model's chat template. Training forget samples = that prompt up to the assistant header; retain = full chat with `factory.target_answer` ("The answer is X. text \boxed{X}"), CE on the answer tokens only; left truncation at `model.max_length` (448) so answers are never cut. MIA uses the same chat texts.
- Evaluation (`eval` section): the model reasons and answers in `\boxed{}`, sampled with the model card's temperature 0.6 / top_p 0.9, up to `max_new_tokens` 4096. `generate_answers` returns the FULL text (reasoning included). Batches are fixed chunks of the question list; with `seed` each batch samples from `judge.batch_seed(seed, its ids)` on its own device's generator, so an answer does not depend on history, resume point or GPU. `replicas` (from `factory.eval_replicas`, `eval.data_parallel`: one 4-bit student copy per extra GPU, LoRA weights copied for the unlearned model; created and freed per evaluated stage, never during training) share the batches, one thread per copy. The log gives seconds, tokens and tok/s per batch. A cut-off response is continued greedily after `force_suffix` (MCQ: `mcq.FORCE_SUFFIX` = close `</think>`, open `<Answer>... \boxed{`, 4 tokens; MedReason: `judge.FORCE_OPEN_SUFFIX`, 256 tokens) and saved as `"forced"` next to the untouched response. MCQ parsing (parser v2): a cut-off response with a forced letter is answered by it ("Forced"); otherwise `parse_answer_letter` takes the last `\boxed{}` anywhere in the text, else falls back to the last answer phrase ("the answer is C", "correct answer is", "answer:", "therefore"; logged and counted as "Fallback"); neither = "No answer". The MedReason judge sees the forced answer of a cut-off response, else `strip_think(text)`. `judge.GENERATION_VERSION` is part of the eval hash.
- Batching: `MixedBatchSampler` puts `forget_per_batch` forget samples in EVERY batch (a plain shuffle of 500 retain + 100 forget left ~70% of size-2 batches without one). An epoch is one pass over the retain set; the forget set is cycled. Gradients accumulate over `gradient_accumulation_steps` batches, with a final update at each epoch end.
- Parameter pathway v2 (`kaggle.yaml`; docs/decisions.md):
  - **Pool:** `data.dev_size` > 0 turns on the reasoning pool: the original model's answers to the forget + retain records of the memory pool and the dev records (not all 2000: ~73 s per question on the T4s), answered once by the original model with the evaluation settings, sampled with `data.pool_seed` (`factory.pool_generations`, `<results>/pool/`, shared by every run seed and forget size; the notebook's pool cell, resumable; the folder ignores the memory settings: the pool prompts carry no memories, D29). Existing answers with the same id + prompt hash are copied in by `judge.merge_generations` (the base model's answers: never into a re-encoded model's pool, whose earlier copies `judge.drop_copied` removes; D37).
  - **Splits (decisions D2-D7; every set a seeded simple random sample):** the pool is the first `memory.store_size` train records (the file order is random: shown by the checks). `make_splits` draws forget first, exactly as v1 (`default_rng(data.seed)` over the pool; varies with the seed). Retain = the first `retain_size` (600) of one `pool_seed` order (own stream, `SeedSequence([pool_seed, POOL_STREAM])`) of the pool minus that forget set: the same records for every seed (seed variance excludes retain sampling, a stated limitation). Dev = `dev_size` (100) records of the held-out split `DEV_SPLITS[dataset]` (MedQA `dev`; MedMCQA `validation` minus the test sample; MedReason none → v2 raises) drawn with `pool_seed` (`factory._dev_set`): unseen like test, the same for every seed. Test: `test_size` of `TEST_SPLITS[dataset]` with `test_seed`.
  - **Sampling checks (D9):** notebook section 1b (`SAMPLING_CELL`) runs `sbu/eval/sampling.py` `check_splits` (pool vs rest of train, train file order, forget and retain vs the rest of the pool, dev vs test, dev/test overlap with train), shows letter shares, tests, block shares and length ECDFs, and saves them under `thesis/sampling/`. `docs/pool_check.md` holds the numbers.
  - **Thesis artifacts (D8):** `factory.thesis_dir(cfg)` = `<results>/<dataset>_<eval hash>/thesis/` (per run seed): `sampling/`, `training/lr<rate>_<run id>/` (dev_curve, choice, per_update CSV, settings.json, dev_curve and training figures; saved before any planned stop), `lr_comparison.{csv,png,pdf}` (every rate of this seed; earlier sessions via `RESUME_FROM`), `results/` (gate, summary). The aggregation cell writes per-seed and mean ± std tables (with paired drops) and McNemar's paired tests (`paired_tests_<dataset>_qf<qf>.csv`: n, b, c, p, Holm's p per seed and split; `sbu/eval/significance.py`, D20) to `<results>/thesis/`. Figures: PNG 300 dpi + PDF (`results.save_figure`); tables: CSV (`results.save_csv`). `factory.export_thesis(cfg)` zips every `thesis/` under the results root into `<results root>/../thesis_export.zip` (Kaggle: `/kaggle/working/thesis_export.zip`; tables and figures only); `factory.export_results(cfg)` zips every result file into `results_export.zip` (D28: per-question metrics, raw answers, meta with the git commit, run records, retrieval contexts, judge cache; not `embeddings/` or checkpoints). `factory.export_downloads(cfg)` writes both, after each cell that saves results and when a cell stops with `SessionTimeUp` (the config cell's handler, D29; the log line `Downloads (Output tab): …`). Also saved to `thesis/results/`: `reasoning_check.csv`, `memory_contexts.csv`, `what_the_model_sees.html` (D32: the training texts with the loss tokens marked by `data.loss_view`, and the evaluation prompt), `parser_<stage>.csv`, `gate_decision.csv` (one row per gated update). Section 1b's table comes from `generate_notebooks.sampling_md(dataset)`, built from `DEV_SPLITS` / `TEST_SPLITS` / `GEN_DATASETS` (each notebook's own sources, with the gen row).
  - **Retain:** `retain_targets: reasoning` trains on the complete pool answers (`factory.complete_answer`). `short` is v1 (`target_answer`).
  - **Memory in the prompts (D25, `memory.in_prompt`; default false keeps every earlier run id and eval folder):** the agent prompt is `factory.context_prompt` (agent.py's "Relevant context:" block of the top-k retrieved memories, then `user_prompt`; retrieval query = the question stem). `CONTEXT_CELL` (after the memory cell) retrieves every question's memories in two states, "full" (the store before unlearning) and "clean" (a second store after `MemoryUnlearner.unlearn`, Mem-Only's memory), via `factory.memory_contexts` (cached in `retrieval_{full,clean}.json` under the eval folder, checked against their meta). Training (retain, forget, dev curve) uses the clean contexts ("a clean retrieval context", §3.2.3; `memory.unlearn: false` = w/o Mem: the full contexts and `SBUOrchestrator.unlearn(skip_memory=True)`). Stages: "original" (full), "mem_only" (original model, clean; answers with unchanged prompts reused via `merge_generations`), "sbu" (clean; w/o Mem full, labelled "SBU w/o Mem"). `evaluate_mcq(prompts=...)`. Tuning sessions (`LR_TUNING`) skip the Original and Mem-Only evaluations in memory mode. The gate's reference stays the pool (no memory); the reasoning check's Original is the original stage's forget answers. `factory.variant(cfg)` ("", "query", "query_mem", "record_mem", "mem_womem", ...) names run records (`runs/<dataset>_qf<qf>_<variant>_seed<seed>.json`), the learning-rate comparison and the aggregation groups. Retain targets stay the no-memory pool answers (stated approximation).
  - **Forget:** = prompt + the pool answer with its final answer (`factory.content_items`). Without answers (notebooks 05, 08) forget is the v1 prompt. `parameter.forget_input` (D24): "query" (reading A, the paper's Eq. 3 as written) uses that v1 prompt-only forget input (the KL on all its positions; with memories only on the query's, via `kl_text`); "record" (reading B, D_F ⊆ M) is the forget item's stored memory text (`format_qa_text`), plain text, the KL on all of it. No box, so the entropy fallback cannot fire. The reasoning retain targets stay; the default "answer" is left out of `factory._run_settings`, so earlier run ids are unchanged. Each `settings.json` records `forget_input` and `variant`; the learning-rate comparison compares only runs of the same variant (`lr_comparison_<variant>`).
  - **Answer-only forget loss (decisions Reset #1; reinstated by D19 after the mentions target, D18 / Run 8, was not selective either):** the forget loss covers only the answer content after `</think>`: the box letter, the chosen option's text (3+ chars) and "(X)" (`factory.answer_content`; cut-off answers get their forced answer, `factory.answer_text`). Never the wrapper, never the reasoning (known limitation: box-only forgetting, reported as a finding). `encode_answers` items with `spans`/`box` give `loss_mask` (content), `full_mask` (every answer token) and `box_mask` (`data._content_masks`, tokenizer offsets); `UnlearningDataset` and `split_batch` carry `box_mask` (zeros for retain and v1 forget). `factory.dev_sets` encodes the forget and dev answers the same way.
  - **Entropy fallback (Reset #2):** at the box position, if the top option probability over A–D (`losses.option_confidence`: softmax over the four letter logits, `factory.letter_ids`) is strictly above `parameter.fallback_threshold` (0.5), right or wrong, that position takes −H over A–D instead of T²·KL (`losses.combined_loss`, `trainer._forget_sequence_loss`; forget loss = (KL sum over the other content positions + −H sum over fired ones) / content positions). Logged per batch as `fallback_fired` / `fallback_checked` (log line, `training.json` `history`). A box-only answer (the box letter its only content token: 28 of seed 42's 100 forget answers) whose box fires takes only −H over A–D: `ParameterUnlearner._chunks` gives no chunks for no positions, so an empty KL group adds 0 (D12; before, its mean over nothing was NaN, Run 4's bug). `parameter.nan_guard` (renamed from `entropy_fallback`) is the separate crash guard: a non-finite forget loss becomes the full-vocabulary entropy, and any update that used it stops training at the next dev check (`NanGuardFired`, `_stop_if_nan_guard`, D14; restored updates count too). `factory.build_dataloader` raises on a forget answer without answer content (no box letter after `</think>`, D15). The Step line's `Forget loss` is that combined forget term.
  - **Learning-rate tuning (Reset #3):** the notebook flag `LR_TUNING = True` runs one rate per session (e.g. `OVERRIDES = {"parameter": {"learning_rate": 1.0e-5}}`; the config has the chosen 2e-5, D19): train with early stopping, show the dev-curve chart (drops from update 0 with the ln 1.05 line, the chosen update, the halt; the fallback fire share per update), save `dev_curve.json`, then a planned stop before the gate. `LR_TUNING = False` with the chosen rate reuses the trained run (the rate is part of the run id) and runs the gate and the full evaluation. The gate (40 dev + 20 forget questions: `<think>` share, box rate, accuracy, `mcq.reasoning_check`, and the behaviour condition `mcq.gate_behaviour`, printed only) stops the notebook on failure.
  - **Batching:** `micro_batch_size: 1` runs each sequence of an 8-sequence batch (4 + 4) alone, with chunked lm_head + losses (`loss_chunk`, `torch.utils.checkpoint`) up to `parameter.max_length` 4608 (`model.max_length` stays 448 for MIA and the eval hash).
  - **Training length (D26, the literature's rules for reasoning models; Runs 5–9 used Reset #4's likelihood rule, kept as `stopping_analysis.likelihood_choice`):** `max_updates` 125 = 5 epochs of the forget set (R-TOFU, TOFU; one epoch of that many batches, `MixedBatchSampler` `num_batches`; needs `epochs: 1`), a check every `checkpoint_every` 25 updates (one epoch). `trainer.should_halt` stops at the first check whose zero-shot dev accuracy is below `parameter.utility_floor` (0.95) × update 0's (MUSE / R-TOFU stop at the floor; ReGLU's 95%). A halted run is recognised from its saved dev curve on a re-run and never trained further (`ParameterUnlearner.halted_at` / `halt_reason`); a curve without the accuracy probes (Runs 5–9) refuses further training. `utility_floor` is not part of the run id (`None` = no early stop, e.g. without probes).
  - **Dev curve:** every `checkpoint_every` updates, plus update 0 and the end, records the zero-shot multiple-choice accuracies `dev_acc` (the whole held-out dev split, `factory.utility_records`) and `forget_acc` (the forget questions): `factory.probe_set` (lm-evaluation-harness's zero-shot MMLU format, no chat template, no memory), `ParameterUnlearner.probe_sets`, `probe_accuracy` (top logit over " A"–" D" at the last token, WMDP's protocol). As a diagnostic it also records the student's mean log-likelihood per token of the forget and dev answer content, `*_full` (every answer token), and the teacher-forced letter rate / mass / log-likelihood / top A–D probability (`*_letter_conf`) at the box (`trainer.answer_stats`, `dev_sets`, `dev_curve.json`), and saves that update's adapters (`update_NNNN/`, ~175 MB; all kept: at most 6, and the gate's step back may need any). The checkpoint dir's `dev_curve.json` is loaded before any early return, so a finished run's re-run has its curve.
  - **Checkpoint choice (D26):** `trainer.choose_update(curve, utility_floor)`: among the checks u > 0 with `dev_acc` ≥ floor × update 0's, the lowest `forget_acc` (ties: the earliest; ReGLU's rule); `order` lists them best first. No forget accuracy below the original's: the last check above the floor (D35, R-TOFU's final epoch above its floor; `order` latest first, for the gate's step back). `choice["rule"]` ("D26", "D35") is printed and saved in `settings.json`. No check above the floor: a planned stop (smoke test: the last update). Every seed applies the same rule to its own dev curve (D4). The full evaluation runs only at the update that passes the gate; the SBU folder is `sbu_<run>_u<update>`.
  - **Gate (D26):** the gate cell answers `eval.gate_size` (100) dev and `eval.gate_forget_size` (20) forget questions with reasoning, without memories (`factory.user_prompt`, like the pool answers), and passes if the dev accuracy is ≥ `utility_floor` × the pool answers', ≥ 80% of the dev answers contain `<think>` and the dev box rate is at most 5 points below the original's (R-TOFU's generated-answer utility). On failure it steps back to the next update in `choice["order"]` (`trainer.load_adapters`) until one passes, else a planned stop. It also runs the reasoning check on the forget answers. After the full evaluation `REASONING_CHECK_CELL` runs it on all forget answers (`reasoning_check.json`).
  - **Original forget answers:** the Original evaluation's forget answers are the pool answers.
  - **Packages:** every `meta.json` records `packages` (installed versions).
  - **Scope:** v2 covers MCQ datasets only (03, 04); 05 and 08 are not adapted yet.
  - **T4 attention:** `factory.no_gqa_attention_without_flash` (called by `load_model_and_tokenizer`) stops transformers' `enable_gqa=True` sdpa calls on GPUs below sm80 (only flash/math support GQA; math is L²). `ParameterUnlearner._attention_kernels` restricts the per-sequence path to flash/memory-efficient kernels; `memory_test(dataset)` measures the longest retain/forget sequence. The local smoke cannot show this: its torch and GPU never take the GQA path.
- Evaluation results: `factory.results_dir(cfg, stage)` → `<eval.results_dir>/<dataset>_<eval hash>/original` and `.../sbu_<training run>_e<epochs>` or `..._u<update>` (Kaggle: `/kaggle/working/sbu_results`). The eval hash covers the model and every setting that changes the evaluation, so new training settings reuse the Original evaluation. The original model's test/gen answers are generated once into `factory.shared_generations(cfg, split)` (`<results>/shared/<dataset>_<hash without seed, qf, store_size>/`, sampled with `data.test_seed`) and copied into each run's `original/` folder (`judge.copy_generations`). Each stage folder holds `{forget,test,gen}_generations.jsonl` (raw responses, appended per batch by `generate_answers(cache_path=..., ids=...)`; reused only for the same id AND prompt), `metrics.json`, `mia.json`, `meta.json` (effective config, overrides, git commit), plus `training.json` / `memory.json` for SBU; `summary.json` one level up holds the table. Writes are atomic (`sbu/eval/results.py`). After a disconnect, re-running the notebook continues mid-evaluation.
- Evaluation sets and metrics: the test set is a sample of `data.test_size` records of the labelled held-out split drawn with `data.test_seed`, fixed across run seeds (`factory._sample`; earlier the first N, so `_eval_settings` has `"test_subset": "seeded"` to keep old folders apart; it also records `test_seed`, the resolved `compute_dtype` and `generation`). `data.seed` varies the forget/retain split, LoRA init, reference, batch order and sampling. Generalisation ("gen"): `factory.gen_split(cfg)`, the same-size sample (also `data.test_seed`) of `GEN_DATASETS[dataset]`'s labelled split (MedQA runs → MedMCQA validation; MedMCQA and MedReason runs → MedQA test), evaluated before and after unlearning (`gen_generations.jsonl`, `metrics.json["gen"]`, run-record `gen_acc`). `evaluate_mcq` = `generate_answers` + `score_mcq` (pure, no model): accuracy and **strict accuracy** (only the model's own last `\boxed{}` letter counts; forced and fallback = wrong), no-answer, fallback, forced and cut-off counts, `parser_version` (`mcq.PARSER_VERSION`, bump on any parser change), predictions with the question prompt. `generate_answers` records `"cut_off"` per cache line (filled `max_new_tokens` without EOS; missing = unknown in older files). After the Original evaluation each notebook prints a parser checkpoint (`answer_rates`: cut-off / no-answer / fallback / forced % per set) before training. MedReason forget is LLM-judged (no strict); its gen set is MCQ. `mia.json` holds `member_ids` / `nonmember_ids` next to the losses.
- Parser validation (never against accuracy, only against a human reading): `scripts/export_audit.py` (all fallback, forced (shown with `FORCE_SUFFIX` + the forced text) and no-answer cases and a seeded boxed sample per before/after × forget/test, shuffled, random `audit_id`; `audit.csv` has only `audit_id, question, response, human_answer`, everything else in `audit_key.csv`; `--exclude` earlier keys for fresh cases; refuses an existing folder), `scripts/score_audit.py` (agreement per group + overall, disagreements), `scripts/reparse.py` (re-scores saved responses into `metrics_parser_v<V>.json` / `reparse_parser_v<V>.json`; never writes the originals). Shared loader: `mcq.load_saved_set(stage_dir, split)`.
- Environment: notebooks 03-05 and 08 run on Kaggle (`KAGGLE_KERNEL_RUN_TYPE` set → `kaggle.yaml`); `SBU_CONFIG=<name in configs/>` overrides it (the smoke test sets `local_smoke`); anywhere else the environment cell stops with a message. On Kaggle: results, checkpoints and the judge cache are in `/kaggle/working` (the saved output); both T4s are used (evaluation on both, `eval.data_parallel`, batch 8 per GPU; the random reference on `cuda:1` during training). The setup cell (`KAGGLE_SETUP`) sets `HF_HOME` and `TMPDIR` on `/kaggle/temp` before any HF import, reads `GITHUB_TOKEN`/`OPENROUTER_API_KEY` from Kaggle Secrets, clones into `/kaggle/temp/sbu-project`, installs `requirements-kaggle.txt` (exact pins; torch is not installed but asserted via its `# assert torch==` line, before and after pip), copies earlier outputs back from `RESUME_FROM` (the parent of `sbu_results` under `/kaggle/input/notebooks/<user>/<slug>`; a path without `sbu_results`/`sbu_checkpoints` raises; prints the restored pool/shared answer counts; a GitHub re-import resets it) and sets `SBU_STOP_AT` (`STOP_AFTER_HOURS` 11.25): `sbu.session.time_up()` then stops `generate_answers` before its next batch and training after its next checkpoint with `SessionTimeUp`, all work saved. `factory.check_disk_space(cfg)` needs ≥ 2 GB free for the saved output and ≥ 40 GB on scratch. Setup in README "Running on Kaggle". The cell asserts CUDA and prints each GPU.
- Random reference (`reference.mode: random`): `reference.quantize: true` builds it in 4-bit with the student's bitsandbytes settings (~6 GB). `from_config` cannot quantize and would need the whole 8B in RAM (~16 GB), so `trainer._write_random_checkpoint` writes random weights tensor by tensor (same init as `from_config`: N(0, initializer_range), biases 0, norms 1) into a temp dir (~16 GB disk), `from_pretrained` reloads it in 4-bit, and the dir is deleted. `quantize: false` builds it in fp16 with `from_config`. On a T4 the student (~7.5 GB) + 4-bit reference (~6 GB) is tight: if training runs out of memory, `OVERRIDES = {"reference": {"mode": "uniform"}}`.
- Seeds and runs (decisions D4-D6): one seed, `data.seed`, drives the forget set (`make_splits`), LoRA init and the random reference (`ParameterUnlearner(seed=...)` re-seeds right before each), batch order (`MixedBatchSampler`), and evaluation sampling (notebooks seed before each evaluation; `transformers.set_seed` in the config cell). Fixed for every seed: pool, retain, dev, test, gen, the learning rate, the re-encoded model (its own `reencode.seed`) and the stopping/selection rule. For mean ± std run seeds 42, 123, 456 with the final design (D36): `LR_TUNING = False`, stage 2's `OVERRIDES` (`{"reencode": {"enabled": True}, "memory": {"in_prompt": True}, "parameter": {"forget_input": "record", "learning_rate": 1.0e-5, "max_length": 6912}}`) plus `"data": {"seed": 123}`, run all. The aggregation reports each seed's Original, Mem-Only (with memories), SBU and paired drop, mean ± std, and McNemar's paired test for every seed present (each seed's folders from its run record's `settings` via `config_from_dict`; D20). QF=1000: `OVERRIDES = {"data": {"qf": 1000, "seed": 42}}`. Each finished run writes `<results root>/runs/<dataset>_qf<qf>_seed<seed>.json` (headline metrics + the full effective config); the notebook's last cell aggregates mean ± std per QF and lists missing seeds. Different seeds/QFs use separate checkpoint and results folders automatically (they are part of the run hashes).
- Checkpoints: `parameter.checkpoint_dir` (Kaggle: `/kaggle/working/sbu_checkpoints`) holds one folder per run, `factory.run_id(cfg)` = `<dataset>_<hash of every training-relevant setting>` with a `run.json`. The settings include `losses.FORGET_LOSS_VERSION` (2: the answer-only target since D12, again since D19; 3 was D18's mentions target, Run 8; D13), so a fix of the forget loss starts new runs; each `thesis/training/*/settings.json` records it and the notebook's learning-rate comparison leaves out other versions (it prints them). The trainer saves adapters + optimizer + loss history to `last/` every `parameter.checkpoint_every` optimizer updates (10 in kaggle.yaml) and after every epoch; `unlearn()` resumes at the exact batch (`MixedBatchSampler.set_epoch` reproduces each epoch's order), or skips training when the run already finished. A crash or power loss costs at most `checkpoint_every` updates. Only `parameter.epochs` may change for a run to continue.
- Re-encoding (D33; our construction, `reencode.enabled`, default false): section 1c trains a separate LoRA adapter (`reencode` section: QLoRA's r 64 / alpha 16 / dropout 0.1, lr 2e-4, clip 0.3; TOFU's 5 epochs, warmup over the first, 32 texts per update) on the stored memory texts (`format_qa_text` over `splits.memory_pool`), the cross-entropy on the answer tokens after "\nAnswer:" (`reencode.answer_labels`), on the 4-bit base loaded with `load_model_and_tokenizer(cfg, weights=cfg.model.name)`. It is saved to `factory.reencode_dir(cfg)` (`<checkpoint_dir>/reencode_<id>/`, with `history.json` written last; reused when present) and merged shard by shard into the base checkpoint (`reencode.merge_into`: W + alpha/r · B A in float32, stored in the checkpoint dtype) at `factory.merged_dir(cfg)` on scratch (`merged.json` last, with the SHA-256 of the adapter's config + weights: another adapter is never reused). `factory.student_path(cfg)` is then the weights of every student, replica and Original evaluation (raises if the merge is missing); the tokenizer stays the base's. Enabled, `reencode_settings` enter `_eval_settings` and `_run_settings` (new eval, pool, shared and run folders); the disk check asks for 16 GB more scratch. `REENCODE_CHECK = True` measures `reencode.trace_values` (memory-text MIA AUC on the answer tokens, forget vs test; the evaluation's chat MIA; zero-shot dev and forget accuracy) for the base, the 4-bit base + adapter, and the merged model (`thesis/reencode/trace.json`, each row saved once measured), applies `reencode.verdict` (AUC ≥ 0.637, the paper's Origin; dev ≥ `utility_floor` × the base's), saves `thesis/results/reencode_check.csv` and `thesis/reencode/history.{csv,png,pdf}`, then stops (a planned stop). Stage 2 (D34): with `reencode.enabled` the training cell sets `ParameterUnlearner.trace_check` to `reencode.memory_trace` over `factory.trace_texts(splits)` (the forget, retain and test memory texts), so every dev check also records `memory_{forget,retain,test}_loss` and `memory_mia_auc` (forget vs test; a measurement only, not in the run id), and the dev-curve figure gets two trace panels. `factory.retrieval_path` leaves the re-encode settings out of its folder (retrieval reads the store, not the weights), so a re-encoded model reads the original model's `retrieval_*.json`; the context cell prints whether they are read or retrieved, the setup cell the restored embedding vectors, retrieval files and adapters.
- Multi-agent (notebook 08; future work, not run: D21): the model is loaded once; the Coordinator generates with the unlearning adapters on, the Worker with them off (`peft` `disable_adapter()`), i.e. from the never-unlearned base.
- Unknown config keys raise, so typos fail loudly.
- The YAML file holds the experiment's defaults. Per-run changes go in a notebook's `OVERRIDES = {"section": {"key": value}}`, applied with `config.apply_overrides` (validated like the file, applied last, saved in the results JSON); the notebooks build smoke-test sizes and the dataset the same way, never by mutating `cfg`. On Kaggle the notebooks read the GitHub copy of the YAML: a file edit needs commit + push, then re-running the setup and config cells.

## Main API

```python
from sbu.memory import (
    AuditLog, Blocklist, DependencyGraph, HybridRetriever,
    MemoryStore, MemoryUnlearner, MemoryWriter,
)
from sbu.orchestrator import SBUOrchestrator
from sbu.agent import Agent

# Build components (graph, blocklist and audit log are shared)
store = MemoryStore()            # in-memory; MemoryStore(persist_dir=...) to persist
graph = DependencyGraph()
blocklist = Blocklist()
writer = MemoryWriter(store, graph)
retriever = HybridRetriever(store, blocklist)
unlearner = MemoryUnlearner(store, graph, blocklist, AuditLog())

# Run the agent (each turn is saved with the retrieved IDs as provenance)
agent = Agent(llm_fn=my_model_fn, retriever=retriever, writer=writer)
result = agent.query("What is the treatment for diabetes?")

# Unlearn a set of memory IDs (memory pathway always runs first;
# pass parameter_unlearner + dataloader to also run the parameter pathway)
orchestrator = SBUOrchestrator(memory_unlearner=unlearner)
orchestrator.unlearn(forget_ids=["mem_001", "mem_002"])
```

Config-driven experiment (what notebooks 03-05 do):

```python
from sbu import factory
from sbu.config import load_config

cfg = load_config("configs/kaggle.yaml")
splits = factory.make_splits(cfg)                 # forget/retain/test from data/
model, tokenizer = factory.load_model_and_tokenizer(cfg)
mem = factory.build_memory_system(cfg)
param_unlearner = factory.build_parameter_unlearner(cfg, model, tokenizer)  # wraps model with LoRA
loader = factory.build_dataloader(cfg, tokenizer, splits.retain, splits.forget)
```

## Notebooks run order

Run in order 01 → 08. Each notebook is self-contained with explanations.
01, 02, 06 and 07 need no GPU (no LLM is loaded) and run locally. 03-05 and 08 load II-Medical-8B and run on Kaggle (GPU T4 x2).

## Baselines (planned, not implemented yet)

- Parameter-level: GA, NPO, Sequential LoRA, Adapter Merging
- Memory-level: Naive Deletion, Re-indexing, Retraining Oracle

## Paper reference

Wang et al., "Agentic Unlearning: When LLM Agent Meets Machine Unlearning", arXiv:2602.17692, 2026.
