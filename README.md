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
│   ├── colab_qlora.yaml        # II-Medical-8B, QLoRA, one Colab GPU
│   ├── kaggle.yaml             # the same on one Kaggle T4 (final results)
│   ├── vastai.yaml             # the same on one Vast.ai RTX 3090 (24 GB)
│   └── local_4gpu.yaml         # the same on a local 4 x 11 GB GPU machine
├── data/                       # Downloaded datasets (gitignored)
├── requirements.txt            # Pinned dependencies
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

### 3. GPU setup

The experiments (notebooks 03-05, 08) unlearn II-Medical-8B with QLoRA and
run on one Google Colab GPU (T4 15 GB is enough; L4 or A100 is faster).

**Locally (multi-GPU):** `uv sync --extra dev`, put `OPENROUTER_API_KEY` in
`.env`, select the "SBU Project" kernel and run the notebook. It detects that
it is not on Colab, checks CUDA, prints the GPUs and uses
`configs/local_4gpu.yaml` (checkpoints in `./checkpoints`, results in
`./results`, saved during training/evaluation so a crash resumes).

With the VS Code Colab extension:
1. Push your code to GitHub (the notebook setup cell clones / pulls it on the runtime)
2. Open a notebook and pick a Colab GPU runtime as the kernel
3. Run the cells: setup installs `requirements-colab.txt`, downloads the dataset and asks for the OpenRouter key if no Colab secret is set
4. Run once with `SMOKE_TEST = True`, then set it to `False` for the full run
5. LoRA checkpoints are saved every epoch (to Google Drive when it mounts): after a disconnect, re-run the notebook and training resumes; a finished run is reused

**Config selection:** notebooks 03-05 and 08 pick the config themselves:
`colab_qlora` on Colab, `kaggle` when `KAGGLE_KERNEL_RUN_TYPE` is set,
`vastai` when `VAST_CONTAINERLABEL` is set, `local_4gpu` otherwise. `SBU_CONFIG=<name of a file in configs/>` (e.g.
`SBU_CONFIG=vastai`) overrides the detection.

### 3a. Running on Kaggle (one T4; final results)

> **All final reported results must come from the Kaggle config
> (`configs/kaggle.yaml`). Colab and Vast.ai runs are for debugging only**
> and are not reported, not mixed into tables, and not aggregated with
> Kaggle runs.

`configs/kaggle.yaml` is the Colab T4 experiment (`colab_qlora.yaml`,
4-bit random reference, `max_new_tokens` 4096) with Kaggle paths. Kaggle's
GPU T4 x2 accelerator has two T4s and a run uses both: evaluation
generates on both (`eval.data_parallel`: one copy of the student per GPU,
batch 8 each), training keeps the student on the first and puts the random
reference on the second (`reference.device: cuda:1`). Training settings are
those of `colab_qlora.yaml`.

**Parameter pathway v2 (kaggle.yaml).** Run 1 (archived in
`results_archive/run1_short_retain/`) trained on short retain answers and
the model stopped reasoning. v2 first lets the original model answer the
memory-pool questions a run needs once (forget, dev and 600 retain
candidates shared by every seed): the pool cell, resumable, ~73 s per
question on both T4s, ~13 h for seed 42. Training then uses those
answers:
- **retain:** CE on the complete answers;
- **forget:** KL on the answer tokens only;
- **length:** 375 updates of 4 + 4 sequences;
- **dev curve:** recorded every 60 updates on a held-out dev set of 50;
  the evaluated checkpoint is chosen by a fixed rule.

A gate of 20 dev questions checks that the model still reasons before
the full evaluation. Details and reasons: `docs/decisions.md`.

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

`factory.check_disk_space(..., separate_volume=False)` checks both before
every run and stops with the numbers if space is short (one disk, so no
separate-volume rule). `df` may report the whole disk for `/kaggle/working`,
not the 20 GB output limit: keep `du -sh /kaggle/working` well below 20 GB
(one finished run: ~0.5 GB checkpoint plus its generations).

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
  every 25 optimizer updates and after every epoch; a finished run is
  marked as such and never retrained.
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

**Download the results**: the version's Output tab → Download, or
`kaggle kernels output <user>/<notebook-slug> -p ./kaggle_backup`. The
artifacts are those listed in the Vast.ai table below, with `sbu_results/`
and `sbu_checkpoints/` at the top of the output.

### 3b. Running on Vast.ai (one RTX 3090)

`configs/vastai.yaml`: the Colab experiment (4-bit random reference,
`max_new_tokens` 4096) with batches sized for 24 GB.

> Debugging only: all final reported results come from `configs/kaggle.yaml`
> (section 3a).

**Two disks.** Check both before starting: `df -h / /workspace`.

| Disk | Mount | Holds | Needed |
|---|---|---|---|
| Container disk | `/` | the repo (`/root/sbu-project`), datasets (`data/`), the HF model cache (`~/.cache/huggingface`, ~16 GB), the random-reference temp files (`/tmp`, ~16 GB while training) | ≥ 60 GB free |
| Volume (10 GB) | `/workspace` | results (`/workspace/sbu_results`), checkpoints (`/workspace/sbu_checkpoints`), judge cache | ≥ 2 GB free |

The notebooks check this before every run (`factory.check_disk_space`) and
stop with the fix if a path is on the wrong disk or space is short. Budget:
each finished run's checkpoint is ~0.5 GB (LoRA adapters + optimizer), so
18 runs (3 datasets x 3 seeds x 2 forget sizes) do not fit on 10 GB beside
the results. Copy finished runs off (below) and delete them from the volume.

**1. Clone onto the container disk** (not `/workspace`). The repo is
private: use a fine-grained GitHub token with read access to this repo.
```bash
cd /root
git clone https://x-access-token:<TOKEN>@github.com/AhamedShaa/-Cross-Agent-Backflow-Unlearning.git sbu-project
cd sbu-project
git remote set-url origin https://github.com/AhamedShaa/-Cross-Agent-Backflow-Unlearning.git  # token off disk
```

**2. Install** into the image's Python, keeping its CUDA build of torch:
```bash
pip install -r requirements-colab.txt
pip install -e . --no-deps
pip install ipykernel pandas pytest   # Colab ships these; the Vast image may not
python -c "import torch, bitsandbytes; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

**3. Keys.** Put them in `.env` in the repo root (loaded by the notebooks):
```bash
cat > .env <<'EOF'
OPENROUTER_API_KEY=sk-or-...
HF_TOKEN=hf_...
EOF
echo "HF_HOME=${HF_HOME:-unset}"   # must not be under /workspace
```
`HF_TOKEN` gives faster, authenticated model downloads. The HF cache must
stay on the container disk: the default `~/.cache/huggingface` is fine. If
the image sets `HF_HOME` under `/workspace`, add
`export HF_HOME=/root/.cache/huggingface` to `~/.bashrc` and restart the
kernel (setting it in `.env` is too late: the cache path is read at import).

**4. Data** (all three: each run's generalisation set comes from another dataset):
```bash
python scripts/download_data.py
```

**5. Run.** Connect VS Code with Remote-SSH (`ssh -p <port> root@<ip>`;
the port is `VAST_TCP_PORT_22` in the Vast console, e.g. 26643), open
`/root/sbu-project`, pick the image's Python as the kernel and run notebook
03 with `SMOKE_TEST = True` first. Its first cells print `Environment:
detected Vast.ai | config: ../configs/vastai.yaml`, the disk check and the
GPU. In the smoke test the test and gen sets have at least one full eval
batch (16 questions), and every evaluation set and the MIA print `peak GPU
memory ... (eval.batch_size 16)`: that line confirms the batch size (the
inspect cell's peak is one question at a time). Above 90%, use
`OVERRIDES = {"eval": {"batch_size": 8}}`. Before the post-unlearning
evaluation the notebook prints the GPU memory left (the student only; the
random reference is freed) and warns if more is allocated. Then set
`SMOKE_TEST = False`. Use `tmux` or keep VS Code connected for long runs:
the notebook resumes after an interruption.

**6. Copy everything off before destroying the instance.** Run from your
own machine (the volume is tied to that host; do not rely on it):
```bash
PORT=26643; IP=<instance ip>
rsync -avz -e "ssh -p $PORT" root@$IP:/workspace/sbu_results     ./vast_backup/
rsync -avz -e "ssh -p $PORT" root@$IP:/workspace/sbu_checkpoints ./vast_backup/
# or: vastai copy C.<instance id>:/workspace/sbu_results ./vast_backup/sbu_results
# Check before destroying: same file count and size on both sides
ssh -p $PORT root@$IP "find /workspace/sbu_results /workspace/sbu_checkpoints -type f | wc -l; du -sh /workspace/sbu_*"
find ./vast_backup -type f | wc -l; du -sh ./vast_backup/*
```
What a run leaves behind:

| Artifact | Where |
|---|---|
| Results JSON: all metrics + full effective config + parser version | `sbu_results/runs/<dataset>_qf<qf>_seed<seed>.json`; per stage `meta.json` |
| Per-question predictions (parsed answer, gold, fallback, cut-off, question) | `sbu_results/<dataset>_<hash>/<stage>/metrics.json` |
| Raw responses (full text, reasoning included) | `.../<stage>/{forget,test,gen}_generations.jsonl` (joined by `id`) |
| Per-sample MIA losses with question ids | `.../<stage>/mia.json` |
| LoRA adapter (+ optimizer, loss history) | `sbu_checkpoints/<dataset>_<hash>/last/` (`adapter_model.safetensors`) |

### 3c. Checking the answer parser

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
| batch / accumulation | 2 (1 retain + 1 forget) / 4 | Effective batch 8 |
| learning_rate | 1e-4 | AdamW on the LoRA adapters |
| epochs | 3 | Passes over the retain set |

## Decisions not specified by the paper

| Decision | Our choice | Justification |
|----------|-----------|---------------|
| Training method | QLoRA: 4-bit frozen base, LoRA r=16 on all attention + MLP projections | Algorithm 1 does not fix which parameters receive gradients; full fine-tuning of 8B does not fit the hardware (T4 15 GB / 4 x 11 GB) |
| Reference model | Frozen, randomly initialised (the paper's θ₀); 4-bit on Colab, fp16 locally | Random weights give near-uniform outputs in either precision: checked on a small model (`test_quantized_random_reference`: the 4-bit and fp16 random references both reach >95% of the maximum entropy and agree within 5%) |
| LoRA alpha | 2r | Biderman et al. 2024 |
| Learning rate | 1e-4 | Usual LoRA rate (~10x full fine-tuning) |
| Batching | Every batch mixes retain and forget samples (1:1), effective batch 8 (v2: 4 + 4 per update, one sequence at a time) | The paper's mixed mini-batches; batch size is a memory limit |
| Evaluation format | Chat template + step-by-step reasoning + `\boxed{}` answer, sampled (T=0.6, top_p=0.9) | The II-Medical-8B model card protocol; answers parsed from the last box, with an answer-phrase fallback (counted); a response cut off at `max_new_tokens` answers after its reasoning is closed (forced, counted) |
| Unlearning input format | The same chat-formatted prompt as evaluation; CE on the answer tokens only. v2: retain = the original model's complete reasoning answers; forget = prompt + its answer, KL on the answer tokens | Unlearning must act on the input the model is evaluated with; v1's short targets stopped the reasoning (run 1) |
| MedMCQA test split | Validation split | The official test split has no labels |
| MedReason | Forget accuracy only (LLM judge) | No held-out split exists; test accuracy and MIA need a non-member set (open) |
| Open-ended scoring | gpt-4o-mini via OpenRouter, temperature 0, cached | LLM-as-judge for answers without options |
| Seeds | Mean ± std over seeds 42, 123, 456 | One seed (`data.seed`) drives the split, LoRA init, the random reference, batch order and evaluation sampling |
| Generalisation (Gen) | Not implemented yet | Planned: cross-dataset MCQ evaluation (MedQA ↔ MedMCQA) |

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
