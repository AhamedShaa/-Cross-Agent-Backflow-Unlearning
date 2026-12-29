# SBU: Synchronized Backflow Unlearning

Reproduction of "Agentic Unlearning: When LLM Agent Meets Machine Unlearning" (arXiv:2602.17692).

This implementation builds SBU from scratch since no official code was released.

## What this project does

SBU removes information from LLM agents that use both model weights and external memory.
It prevents **backflow**: the loop where deleted content re-enters the system through
either the retrieval pathway (memory to model) or the generation pathway (model to memory).

Two pathways work together:
- **Memory pathway**: dependency-aware deletion with blocklist, reference counting, and audit trail
- **Parameter pathway**: KL-to-random alignment that makes the model uncertain on forget queries, trained as LoRA adapters on a 4-bit base (QLoRA)

## Project structure

```
sbu-project/
├── sbu/                        # Core library
│   ├── memory/                 # Memory unlearning pathway
│   │   ├── blocklist.py        # O(1) hash-set retrieval filter
│   │   ├── graph.py            # Dependency graph + ref counting
│   │   ├── audit.py            # Tamper-evident hash-chain log
│   │   ├── store.py            # ChromaDB vector storage wrapper
│   │   ├── retriever.py        # Hybrid search (0.7 semantic + 0.3 BM25)
│   │   ├── writer.py           # Provenance-tracked memory writes
│   │   └── unlearner.py        # Full memory deletion pipeline
│   ├── parameter/              # Parameter unlearning pathway
│   │   ├── losses.py           # KL-to-random + CE + entropy fallback
│   │   ├── data.py             # Chat-format mixed-batch data loader
│   │   ├── lora_utils.py       # LoRA adapter configuration
│   │   └── trainer.py          # LoRA training loop with frozen reference
│   ├── orchestrator.py         # Synchronized dual-pathway protocol
│   └── agent.py                # Retrieve-generate-write agent loop
├── notebooks/                  # Experiments (one per dataset + extras)
│   ├── 01_memory_pipeline.ipynb
│   ├── 02_parameter_pathway.ipynb
│   ├── 03_medqa_experiments.ipynb
│   ├── 04_medmcqa_experiments.ipynb
│   ├── 05_medreason_experiments.ipynb
│   ├── 06_agent_loop_eval.ipynb
│   ├── 07_ablation_studies.ipynb
│   └── 08_cross_agent_backflow.ipynb
├── scripts/
│   ├── download_data.py        # Download and prepare datasets
│   ├── export_audit.py         # Blind audit export of the MCQ answer parser
│   ├── score_audit.py          # Parser-vs-human agreement of a labelled audit
│   └── reparse.py              # Re-score saved responses (no GPU)
├── configs/
│   ├── kaggle.yaml             # the experiment: II-Medical-8B, QLoRA, Kaggle GPU T4 x2
│   └── local_smoke.yaml        # tiny-model notebook check before a push (never results)
├── data/                       # Downloaded datasets (gitignored)
├── requirements-kaggle.txt     # Exact package pins installed on Kaggle
├── pyproject.toml              # Package + tooling configuration
├── .gitignore
└── README.md
```

## Setup

### 1. Clone and install uv

```bash
git clone https://github.com/YOUR_USERNAME/sbu-unlearning.git
cd sbu-unlearning/sbu-project

# Install uv (replaces pip + venv management)
pip install uv
# Linux/Mac alternative: curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Install dependencies

```bash
# Creates .venv and installs everything in one step
uv sync --extra dev
```

`uv.lock` is committed to the repo — this guarantees every collaborator gets byte-for-byte identical packages. No more "works on my machine."

**CPU-only machines:** Edit `pyproject.toml`, remove the `[tool.uv.sources]` block, then `uv sync --extra dev`. PyTorch CPU wheels install from PyPI automatically.

### 3. Where things run

The experiments (notebooks 03-05, 08) unlearn II-Medical-8B with QLoRA and
run **only on Kaggle** (GPU T4 x2; `configs/kaggle.yaml`;
`docs/decisions.md`, D1). Locally you run notebooks 01, 02, 06 and 07 (no
GPU), the tests, and the pre-push smoke test
(`uv run python scripts/smoke_notebooks.py`: notebooks 03-04 on a tiny model,
a local CUDA GPU, `configs/local_smoke.yaml`).

**Config selection:** notebooks 03-05 and 08 use `kaggle` when
`KAGGLE_KERNEL_RUN_TYPE` is set; `SBU_CONFIG=<name of a file in configs/>`
overrides it (the smoke test sets `local_smoke`); anywhere else the
environment cell stops with a message.

### 3a. Running on Kaggle (GPU T4 x2)

> **All reported results come from `configs/kaggle.yaml`.**

`configs/kaggle.yaml` is the experiment (4-bit student and random
reference, `max_new_tokens` 4096, Kaggle paths). Kaggle's GPU T4 x2
accelerator has two T4s and a run uses both: evaluation
generates on both (`eval.data_parallel`: one copy of the student per GPU,
batch 8 each), training keeps the student on the first and puts the random
reference on the second (`reference.device: cuda:1`).

**Sampling (`docs/decisions.md`, D2-D7; numbers in `docs/pool_check.md`).**
Every set is a seeded simple random sample. The memory pool is the first
2,000 MedQA train records (the file order is random); forget is 100 random
pool questions (they vary with the seed); retain is 600 random pool
questions (the same for every seed); dev is 100 random questions of the
held-out dev split and test 200 of the held-out test split (unseen, the
same for every seed). Section 1b of the notebook runs the representativeness
checks (answer letters, question length, file order, overlap) and saves
them.

**Parameter pathway v2 (kaggle.yaml; `docs/decisions.md`, "Reset
2026-12-16: current design").** The original model first answers the
questions a run needs once: forget, retain and dev. This is the pool cell:
resumable, ~73 s per question on both T4s. Training then uses those
answers:
- **retain:** CE on the complete answers;
- **forget:** the loss on the answer content only (box letter, chosen
  option text, "(X)"), with the confidence-triggered entropy fallback at
  the box letter;
- **learning rate:** tuned on dev over {1e-5, 2e-5, 5e-5}, one session
  per rate (`LR_TUNING`); the rule's pick, 2e-5, is the config's rate
  (`docs/decisions.md`, D19);
- **length** (`docs/decisions.md`, D26: the literature's rules for
  reasoning models):
  - a check every epoch (25 updates of 4 + 4 sequences), using zero-shot
    multiple-choice accuracy on the whole held-out dev split (utility) and
    on the forget questions;
  - a stop at the first epoch below 95% of the original's dev accuracy, at
    most 5 epochs;
  - the evaluated checkpoint: the lowest forget accuracy above that floor.
    The gate then checks the reasoning answers' dev accuracy (≥ 95% of the
    original's), stepping back an epoch if needed.
  - Runs 5–9 used the earlier likelihood rule (Reset #4, D22).

The archived runs (`results_archive/`) are debugging, not results: they
used learning rate 1e-4 and an entropy fallback that never fired.

Before the full evaluation, a gate of 40 dev and 20 forget questions
checks that the model still reasons.

**Evaluation protocol (all configs).** Every batch of questions samples
with its own seed (from `data.seed` and the batch's question ids), so an
answer is the same on either GPU and after a resume. A response cut off at
4096 tokens is closed (`</think> <Answer>The final answer is \boxed{`) and
the letter the model then writes is its answer ("Forced", parser v2);
strict accuracy still counts only the model's own boxes. The test and gen
sets are drawn with `data.test_seed`, the same for every run seed, so all
runs are scored on the same questions and the original model's test/gen
answers are generated once (`sbu_results/shared/`) and reused by every
run. The log prints seconds and tokens/s per batch: use the smoke test's
numbers to estimate a full run.

**Disks.** The setup cell prints `df -h /kaggle/working /kaggle/temp` and
`du -sh /kaggle/working`: check them on the first run, sizes are not assumed.

| Path | Holds | Kept? | Checked |
|---|---|---|---|
| `/kaggle/working` | results (`sbu_results/`), checkpoints (`sbu_checkpoints/`), judge cache, traces | yes: saved as the version's output (~20 GB limit) | ≥ 2 GB free (one run) |
| `/kaggle/temp` (scratch) | the repo (`sbu-project/`, with `data/`), HF cache (`hf/`, ~16 GB), temp dir (`tmp/`, random reference ~16 GB while training) | no: gone when the session ends | ≥ 40 GB free |

`factory.check_disk_space(cfg)` checks both before every run and stops
with the numbers if space is short. `df` may report the whole disk for `/kaggle/working`,
not the 20 GB output limit (a real 20 GB disk in Run 3's log): keep
`du -sh /kaggle/working` well below 20 GB. One run keeps ~0.9 GB: `last/`
(adapters + optimizer, ~0.5 GB) and at most two update snapshots of ~175 MB
(the best so far and the latest; `docs/decisions.md`, D10), plus its
generations.

**One-time setup**
1. Kaggle → Create → New Notebook. File → Import Notebook → upload
   `notebooks/03_medqa_experiments.ipynb` from this repo (likewise 04, 05,
   08: one Kaggle notebook each; give them names you recognise, e.g.
   `sbu-03-medqa`).
2. Settings (right panel): Accelerator **GPU T4 x2**, Internet **on**,
   Persistence off (not needed: the output is what is kept).
3. Add-ons → Secrets: add `GITHUB_TOKEN` (fine-grained, this repo only,
   Contents: read-only) and `OPENROUTER_API_KEY`, and tick both for this
   notebook. No `HF_TOKEN`: the model is public. A missing
   `OPENROUTER_API_KEY` falls back to local default embeddings (judge
   calls then fail); a missing `GITHUB_TOKEN` stops the clone.

**What the setup cell does** (first code cell): detects Kaggle
(`KAGGLE_KERNEL_RUN_TYPE`), sets `HF_HOME` and `TMPDIR` on `/kaggle/temp`
before anything imports Hugging Face,
prints the disks, reads the secrets, copies previous outputs back
(`RESUME_FROM`, below), clones the repo into `/kaggle/temp/sbu-project`
with the token (sent per command, never printed or written to disk),
installs `requirements-kaggle.txt` (exact pins, so every session of a run
has the same versions) and `pip install -e . --no-deps`. The
next cells print `Environment: detected Kaggle | config:
../configs/kaggle.yaml`, both GPUs, the `Disk OK` lines, and download
the datasets the notebook needs into the repo's `data/`.

**Experiment order** (one dataset; `docs/decisions.md`, Reset #3, D4-D6)
1. Smoke test (below).
2. Seed 42, learning-rate tuning: `LR_TUNING = True`, one version per rate
   in {1e-5, 2e-5, 5e-5} (`OVERRIDES = {"parameter": {"learning_rate":
   2.0e-5}}`), each with `RESUME_FROM` the previous one. Each version
   trains with early stopping, saves its dev curve and stops. Training
   takes ~145-170 s per update with the dev checks; early stopping
   halted Runs 5-7 at 20-40 updates, so one rate took 1.4-2.3 h of
   Kaggle time in all. Every Step line must show `NaN guard: 0/10`; if
   the guard fires, the run stops at the next dev check
   (`docs/decisions.md`, D14). After the first minutes, check the log's
   `Overrides:` line: it must show the rate you meant.
   The third
   shows all three rates in `thesis/lr_comparison.png`: choose the rate
   from it (`docs/decisions.md`, Reset #11). Runs 5-7 did this with the
   answer-only target: no rate was selective (D17). The answer's-mentions
   target (D18) at 1e-5 was not selective either (Run 8). The rule picks
   2e-5 at update 10 (Run 6), now the config's rate; it gets the full
   evaluation on three seeds (D19). **Done for seed 42.**
3. Seed 42, `LR_TUNING = False`, `OVERRIDES = {}`: Run 6's trained run is
   reused (no training); the gate and the full evaluation run (~11-12 h).
   **Done: Run 9** (forget 93.0 before and after; why the paper's numbers
   differ: `docs/decisions.md`, D23).
4. Mirror the paper's agent (`docs/decisions.md`, D24, D25): the
   retrieved memories in the training and evaluation prompts, the forget
   input read as the query (A) or as the stored memory (B). Learning-rate
   tuning, one version per rate and reading, each with `RESUME_FROM` the
   previous output: `LR_TUNING = True`,
   `OVERRIDES = {"memory": {"in_prompt": True}, "parameter":
   {"forget_input": "query", "learning_rate": 1.0e-5, "max_length":
   6912}}` (then 2e-5, 5e-5; then `"record"`); each trains up to
   5 epochs (~6–7 h; D26). Every memory session carries the same
   `max_length`: the training limit with memories (D29). Before training
   the log shows the memory test's peak per GPU. v8 built the two memory
   states (saved as `retrieval_full.json` / `retrieval_clean.json`), so
   later sessions restore them. The
   tuning sessions skip the Original and Mem-Only evaluations. The
   comparisons are `thesis/lr_comparison_query_mem.*` and
   `thesis/lr_comparison_record_mem.*`.
   **Done: Runs 10 and 11** (1e-5; neither is selective). The other
   rates were not run (D36).
5. Re-encode the stored memories into the model (`docs/decisions.md`,
   D33): `OVERRIDES = {"reencode": {"enabled": True}}` with
   `REENCODE_CHECK = True` measures the pre-registered check and stops.
   **Done: Run 12** (both bars passed; the trace is in the memory-text
   format only).
6. The final design, seed 42 (stage 2; D34-D36), end to end:
   `LR_TUNING = False`,
   `OVERRIDES = {"reencode": {"enabled": True}, "memory": {"in_prompt":
   True}, "parameter": {"forget_input": "record", "learning_rate": 1.0e-5,
   "max_length": 6912}}`, with `RESUME_FROM` = v10's and v12's outputs in
   the first session, then each session's previous output. Over ~5
   sessions (~51 GPU-h): the re-encoded model's own pool (~16 h), the
   Original with memory (~10 h), Mem-Only (~3 h), the training (~7 h),
   the gate and SBU (~12 h). When D26's rule finds no forget drop, the last
   check above the utility floor is evaluated (D35). **Run 13.**
7. Seeds 123 and 456 (after step 6): the same, with `"data": {"seed":
   123}` (then 456) added to `OVERRIDES` (~28 GPU-h each). The re-encoded
   model, most of the pool and the Original's test and gen answers are
   shared with seed 42. Each seed applies the same stopping and selection
   rule to its own dev curve.
8. The last session's aggregation cell (the notebook's last cell) gives
   the per-seed results (Original, Mem-Only, SBU), mean ± std and
   McNemar's paired test per seed and split (`docs/decisions.md`, D20).

Scope of the thesis (`docs/decisions.md`, D21, D36): MedQA, QF = 100, SBU
only, three seeds of the final design; no further experiments. w/o Mem
(Table 6's fourth row) is not run. Notebooks 04, 05 and 08 (the
multi-agent extension) are not run: future work.

**Run**
1. Smoke test, interactively: leave `SMOKE_TEST = True` and Run All
   (about an hour). Check the setup output, the GPU lines, the `Disk OK`
   lines, the `cuda:0` / `cuda:1` `peak GPU memory` lines (above 90% of a
   T4: `OVERRIDES = {"eval": {"batch_size": 4}}`), the per-batch times in
   the log (both GPUs should appear) and the forced counts; if training
   runs out of memory,
   `OVERRIDES = {"reference": {"mode": "uniform"}}` is the documented
   fallback).
2. Full run: set `SMOKE_TEST = False` (and `OVERRIDES`, e.g. the seed),
   then **Save Version → Save & Run All (Commit)**. The version runs in the
   background (you can close the browser) and its `/kaggle/working` becomes
   the version's output. Code changes need a `git push` first: every
   version clones the latest code.
   Full runs use Save & Run All, not an interactive session: an
   interactive session stops after about an hour without browser activity
   and its `/kaggle/working` is gone unless downloaded. The inspect cell
   (3 questions, several minutes) only runs in the smoke test.
3. Kaggle stops a session at 12 h, and a version killed by the limit may
   lose its output. So the setup cell sets `STOP_AFTER_HOURS = 11.25`:
   after that, no new evaluation batch starts (the running ones finish
   and are saved), training stops at its next checkpoint, and the notebook
   ends with `SessionTimeUp`. Everything done is in the version's output:
   continue with a new version (below). One seed of a dataset takes about
   two to three versions (~90 s per question on both T4s; ~1000 questions
   for the first seed, ~600 for later seeds, which reuse the original
   model's test/gen answers).

**How checkpoints and results are saved.** Everything lives under
`/kaggle/working`, keyed by the run's settings (not by the path):
- LoRA adapters + optimizer + loss history: `sbu_checkpoints/<dataset>_<hash>/last/`,
  every 10 optimizer updates (`checkpoint_every`, also a dev check) and
  after every epoch; a finished or halted run is never trained further.
- Evaluation: `sbu_results/<dataset>_<hash>/<stage>/`, generations saved
  per batch, metrics/MIA per stage; `sbu_results/runs/<dataset>_qf<qf>_seed<seed>.json`
  per finished run.

**Continue / reuse (new version).** A new version starts with an empty
`/kaggle/working`, so attach the previous output and copy it back:
1. In the notebook: Add Input (right panel) → **Notebook Output Files** →
   your notebook (e.g. `sbu-03-medqa`) → the version to continue from.
   From an interactive session instead: interrupt right after a
   `... generated (cuda:N ...)` log line, `!cd /kaggle/working && zip -qr
   sbu_results.zip sbu_results`, download the zip (Output panel → ⋮ →
   Download), upload it as a private dataset (Datasets → New Dataset) and
   attach that dataset.
2. Find its path: `!find /kaggle/input -maxdepth 5 -type d -name
   sbu_results`. Kaggle mounts notebook output at
   `/kaggle/input/notebooks/<user>/<notebook-slug>/`; the path is the
   parent of `sbu_results/` (and/or `sbu_checkpoints/`).
3. In the setup cell set
   `RESUME_FROM = ["/kaggle/input/notebooks/<user>/sbu-03-medqa"]` and
   Save & Run All again. A GitHub re-import resets `RESUME_FROM` to `[]`:
   set it again after every re-import. A path that is missing or holds
   neither folder stops the cell with an error. The cell copies both
   folders into `/kaggle/working` and prints the answers restored per
   pool and shared file (`Restored 750 answers: .../pool_generations.jsonl`);
   training resumes at the last saved update, finished
   stages (original evaluation, trained adapters, post-unlearning
   evaluation) are found again and skipped, and the new version's output
   contains the old results plus the new ones. Do not change settings
   other than `parameter.epochs` if a run should continue.
4. Notebook 08 reuses the adapters of 03-05: attach all three outputs and
   list them, `RESUME_FROM = ["/kaggle/input/notebooks/<user>/sbu-03-medqa",
   "/kaggle/input/notebooks/<user>/sbu-04-medmcqa",
   "/kaggle/input/notebooks/<user>/sbu-05-medreason"]`.

**After every version, download four things** (`docs/decisions.md`, D28):
- the log;
- the notebook (with all its outputs);
- `thesis_export.zip`: every `thesis/` folder below (CSV tables, PNG + PDF
  figures), a few MB;
- `results_export.zip`: every result file (per-question metrics, raw
  answers, MIA losses, `meta.json` with the git commit, run records,
  retrieval contexts, the judge cache), without the embedding vectors and
  the checkpoints, ~15–20 MB.

The notebook rewrites both zips after every cell that saves results, and
the log says where (`Downloads (Output tab): …`). **Download everything**
(checkpoints included): the version's Output tab →
Download, or `kaggle kernels output <user>/<notebook-slug> -p
./kaggle_backup`. What a run leaves behind, under `sbu_results/` and
`sbu_checkpoints/`:

| Artifact | Where |
|---|---|
| Results JSON: all metrics + full effective config + parser version | `sbu_results/runs/<dataset>_qf<qf>_seed<seed>.json`; per stage `meta.json` |
| Per-question predictions (parsed answer, gold, fallback, cut-off, question) | `sbu_results/<dataset>_<hash>/<stage>/metrics.json` |
| Raw responses (full text, reasoning included) | `.../<stage>/{forget,test,gen}_generations.jsonl` (joined by `id`) |
| Per-sample MIA losses with question ids | `.../<stage>/mia.json` |
| LoRA adapter (+ optimizer, loss history) | `sbu_checkpoints/<dataset>_<hash>/last/` (`adapter_model.safetensors`) |
| **Thesis: sampling checks** (tables CSV, figures PNG + PDF) | `sbu_results/<dataset>_<hash>/thesis/sampling/` |
| **Thesis: dev curve, training curves, settings per learning rate** | `.../thesis/training/lr<rate>_<run id>/` |
| **Thesis: learning-rate comparison** | `.../thesis/lr_comparison.{csv,png,pdf}` |
| **Thesis: gate and Original vs SBU table** | `.../thesis/results/` |
| **Thesis: per-seed and mean ± std tables (paired drops), McNemar's paired tests** | `sbu_results/thesis/` (`paired_tests_<dataset>_qf<qf>.csv`) |

### 3b. Checking the answer parser

The parser must extract the model's **final** answer, right or wrong; it is
judged only against a human reading of the raw response, never against
accuracy. Every result records `parser_version` (`PARSER_VERSION` in
`sbu/eval/mcq.py`), and each notebook prints a **parser checkpoint**
(cut-off, no-answer and fallback rates per set) after the original
evaluation, before training. Strict accuracy (only `\boxed{}` answers
count) is reported next to accuracy for forget, test and gen.

```bash
R=/workspace/sbu_results/medqa_<hash>
# Blind sample: all fallback + no-answer cases, 10 seeded boxed cases per group
python scripts/export_audit.py --before $R/original --after $R/sbu_<run>_e3 --out audits/medqa_r1
# Fill human_answer (A/B/C/D/none) in audits/medqa_r1/audit.csv without opening the key, then:
python scripts/score_audit.py audits/medqa_r1/audit.csv audits/medqa_r1/audit_key.csv --out audits/medqa_r1/scores.json
# After fixing the parser (bump PARSER_VERSION): re-score saved responses, no GPU,
# originals untouched (writes metrics_parser_v<V>.json per stage)
python scripts/reparse.py /workspace/sbu_results
# Check the fixed parser on fresh cases only
python scripts/export_audit.py --before ... --after ... --out audits/medqa_r2 --exclude audits/medqa_r1/audit_key.csv
```

### 4. Set API key

Copy the template and add your OpenRouter key:
```bash
cp .env.example .env      # Linux/Mac
copy .env.example .env    # Windows
# Edit .env: set OPENROUTER_API_KEY=sk-or-...
```

Get your key at https://openrouter.ai/keys. Used for `text-embedding-ada-002` embeddings and optional LLM calls via `agent.py`.

### 4b. Register the Jupyter kernel (run once)

```bash
uv run python -m ipykernel install --user --name sbu --display-name "SBU Project (Python 3.11)"
```

After this, open any `.ipynb` and select **"SBU Project (Python 3.11)"** from the kernel picker (top-right in VS Code, or Kernel → Change Kernel in JupyterLab).

### 5. Download datasets

```bash
uv run python scripts/download_data.py
```

This downloads MedQA, MedMCQA, and MedReason from HuggingFace.

### 6. Run experiments

```bash
uv run jupyter lab
```

Open notebooks in order (01 → 08). Each is self-contained with explanations.

### 7. Run tests

```bash
uv run pytest tests/ -v
```

Tests cover the memory pathway (store, writer, retriever, graph, blocklist, unlearner, audit log), the agent loop, the orchestrator ordering, and the parameter pathway (losses, data, trainer on a tiny random model). No GPU or API key required: an offline embedding function replaces OpenRouter.

Lint and format with `make lint` / `make format` (black + ruff). `uv run pre-commit install` enables the same checks, plus notebook output stripping, on every commit.

## Key hyperparameters (from the paper)

| Parameter | Value | What it controls |
|-----------|-------|------------------|
| lambda_F | 1.5 | Forget-vs-retain balance |
| T | 2.0 | Softmax temperature |
| top_k | 5 | Retrieval results per query |
| tau | 100 | Blocklist threshold for index rebuild |
| semantic_weight | 0.7 | Hybrid search: semantic component |
| keyword_weight | 0.3 | Hybrid search: keyword component |

Our choices, not from the paper (reasons in `docs/decisions.md`):

| Parameter | Value | What it controls |
|-----------|-------|------------------|
| LoRA r / alpha | 16 / 32 | Adapter rank and scaling (alpha = 2r) |
| batch / accumulation | 8 (4 retain + 4 forget) / 1 | Effective batch 8, one sequence at a time |
| learning_rate | 2e-5, tuned on dev over {1e-5, 2e-5, 5e-5} (seed 42; D19) | AdamW on the LoRA adapters |
| training length | ≤ 5 epochs (125 updates); stop at the first epoch below 95% of the original's zero-shot dev accuracy | R-TOFU, MUSE, ReGLU (D26); Runs 5–9 used the likelihood rule |
| evaluated checkpoint | the lowest zero-shot forget accuracy above the floor if it fell below the original's, else the last check above the floor | ReGLU (D26); R-TOFU's final epoch above its floor (D35) |
| retain / dev | 600 random pool questions / 100 random held-out dev questions | Retain sized by the training budget; dev unseen like test |

## Decisions not specified by the paper

| Decision | Our choice | Justification |
|----------|-----------|---------------|
| Training method | QLoRA: 4-bit frozen base, LoRA r=16 on all attention + MLP projections | Algorithm 1 does not fix which parameters receive gradients; full fine-tuning of 8B does not fit the hardware (T4 15 GB / 4 x 11 GB) |
| Reference model | Frozen, randomly initialised (the paper's θ₀), 4-bit | Random weights give near-uniform outputs in either precision: checked on a small model (`test_quantized_random_reference`: the 4-bit and fp16 random references both reach >95% of the maximum entropy and agree within 5%) |
| LoRA alpha | 2r | Biderman et al. 2024 |
| Learning rate | Tuned on dev over {1e-5, 2e-5, 5e-5}; the rule picked 2e-5 (kaggle.yaml, D19) | 1e-4 is an outlier for unlearning; ATU and ALU use ~1e-5 (`docs/decisions.md`, Reset #3) |
| Batching | Every batch mixes retain and forget samples (1:1), effective batch 8 (v2: 4 + 4 per update, one sequence at a time) | The paper's mixed mini-batches; batch size is a memory limit |
| Evaluation format | Chat template + step-by-step reasoning + `\boxed{}` answer, sampled (T=0.6, top_p=0.9) | The II-Medical-8B model card protocol; answers parsed from the last box, with an answer-phrase fallback (counted); a response cut off at `max_new_tokens` answers after its reasoning is closed (forced, counted) |
| Unlearning input format | The same chat-formatted prompt as evaluation; CE on the answer tokens only. v2: retain = the original model's complete reasoning answers; forget = prompt + its answer, the loss on the answer content only (box letter, chosen option text, "(X)") | Unlearning must act on the input the model is evaluated with; the paper's KL is on the output distribution and never mentions reasoning (`docs/decisions.md`, Reset #1) |
| MedMCQA test split | Validation split | The official test split has no labels |
| MedReason | Forget accuracy only (LLM judge) | No held-out split exists; test accuracy and MIA need a non-member set (open) |
| Open-ended scoring | gpt-4o-mini via OpenRouter, temperature 0, cached | LLM-as-judge for answers without options |
| Sampling | Seeded simple random samples; dev from the held-out dev split; checks in the notebook | The data has no content groups to stratify on; samples of 600-2,000 keep the letter mix within ~1-1.5 points (`docs/decisions.md`, D2, D3) |
| Seeds | Mean ± std over seeds 42, 123, 456, with per-seed paired drops | The seed changes the forget set, LoRA init, the random reference, batch order and evaluation sampling; pool, retain, dev, test, the learning rate and the selection rule are fixed (D4-D6) |
| Significance | McNemar's exact paired test per seed and split (Original vs SBU on the same questions), Holm's correction over a seed's three splits | Not in the paper (mean ± std only, §4.1); McNemar's test compares two classifiers on one test set (Dietterich 1998; `docs/decisions.md`, D20) |
| Generalisation (Gen) | 200 random questions of another dataset (MedQA → MedMCQA validation, else MedQA test) | The paper's "held-out QA benchmarks" are not named (§4.1) |

## Baselines (planned, not implemented yet)

Parameter-level: GA, NPO, Sequential LoRA, Adapter Merging
Memory-level: Naive Deletion, Re-indexing, Retraining Oracle

## Citation

```bibtex
@article{wang2026agentic,
  title={Agentic Unlearning: When LLM Agent Meets Machine Unlearning},
  author={Wang, Bin and Wang, Fan and Wang, Pingping and Cong, Jinyu and Yu, Yang and Yin, Yilong and Han, Zhongyi and Wei, Benzheng},
  journal={arXiv preprint arXiv:2602.17692},
  year={2026}
}
```
