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
│   └── download_data.py        # Download and prepare datasets
├── configs/
│   ├── colab_qlora.yaml        # II-Medical-8B, QLoRA, one Colab GPU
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
