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
`colab_qlora` on Colab, `vastai` when `VAST_CONTAINERLABEL` is set,
`local_4gpu` otherwise. `SBU_CONFIG=<name of a file in configs/>` (e.g.
`SBU_CONFIG=vastai`) overrides the detection.

### 3b. Running on Vast.ai (one RTX 3090)

`configs/vastai.yaml`: the Colab experiment (4-bit random reference,
`max_new_tokens` 4096) with batches sized for 24 GB.

> **All final reported results must come from the Vast config
> (`configs/vastai.yaml`). Colab runs are for debugging only** and are not
> reported, not mixed into tables, and not aggregated with Vast runs.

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
| LoRA r / alpha | 16 / 32 | Adapter rank and scaling (alpha = 2r) |
| batch / accumulation | 2 (1 retain + 1 forget) / 4 | Effective batch 8 |
| learning_rate | 1e-4 | AdamW on the LoRA adapters |

## Decisions not specified by the paper

| Decision | Our choice | Justification |
|----------|-----------|---------------|
| Training method | QLoRA: 4-bit frozen base, LoRA r=16 on all attention + MLP projections | Algorithm 1 does not fix which parameters receive gradients; full fine-tuning of 8B does not fit the hardware (T4 15 GB / 4 x 11 GB) |
| Reference model | Frozen, randomly initialised (the paper's θ₀); 4-bit on Colab, fp16 locally | Random weights give near-uniform outputs in either precision: checked on a small model (`test_quantized_random_reference`: the 4-bit and fp16 random references both reach >95% of the maximum entropy and agree within 5%) |
| LoRA alpha | 2r | Biderman et al. 2024 |
| Learning rate | 1e-4 | Usual LoRA rate (~10x full fine-tuning) |
| Batching | Every batch mixes retain and forget samples (1:1), effective batch 8 | The paper's mixed mini-batches; batch size is a memory limit |
| Evaluation format | Chat template + step-by-step reasoning + `\boxed{}` answer, sampled (T=0.6, top_p=0.9) | The II-Medical-8B model card protocol; answers parsed from the last box, with an answer-phrase fallback (counted) |
| Unlearning input format | The same chat-formatted prompt as evaluation; CE on the answer tokens only | Unlearning must act on the input the model is evaluated with |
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
