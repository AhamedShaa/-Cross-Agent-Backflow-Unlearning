# SBU: Synchronized Backflow Unlearning

Reproduction of "Agentic Unlearning: When LLM Agent Meets Machine Unlearning" (arXiv:2602.17692). No official code was released; this implementation is built from scratch.

## What the project does

LLM agents store knowledge in two places: model weights and external memory (ChromaDB). When you delete information from one, it can "backflow" back from the other. SBU prevents this by cleaning both simultaneously in the right order.

- **Memory pathway**: dependency-aware deletion with blocklist, reference counting, and audit trail
- **Parameter pathway**: KL-to-random alignment that makes the model uncertain on forget queries
- **Ordering rule**: memory cleanup MUST run before parameter training — violating this lets dirty retrieval context re-enter gradients

## Project structure

```
sbu-project/
├── sbu/                        # Core Python library (installable package)
│   ├── config.py               # Global constants from the paper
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
│   └── parameter/
│       ├── losses.py           # KL-to-random + CE + entropy fallback (paper Eq. 3)
│       ├── data.py             # Mixed-batch dataset (retain + forget interleaved)
│       └── trainer.py          # Student model vs. frozen random reference model
├── notebooks/                  # 7 Jupyter notebooks (primary entry points)
│   ├── 01_memory_pipeline.ipynb
│   ├── 02_parameter_pathway.ipynb
│   ├── 03_medqa_experiments.ipynb
│   ├── 04_medmcqa_experiments.ipynb
│   ├── 05_medreason_experiments.ipynb
│   ├── 06_agent_loop_eval.ipynb
│   └── 07_ablation_studies.ipynb
├── scripts/
│   ├── download_data.py        # Downloads MedQA/MedMCQA/MedReason from HuggingFace
│   └── generate_notebooks.py  # Regenerates all notebooks programmatically
├── configs/
│   └── default.yaml            # All hyperparameters (lambda_F, T, top_k, etc.)
├── data/                       # Downloaded datasets — gitignored
├── tests/                      # pytest suite (offline: no GPU / API key)
├── pyproject.toml              # Dependencies + black/ruff/pytest config
├── uv.lock                     # Locked dependency versions
├── Makefile                    # install / test / lint / format shortcuts
├── .pre-commit-config.yaml     # black, ruff, nbstripout hooks
├── requirements.txt            # pip/Colab compatibility shim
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
| `embedding_dim` | 1536 | text-embedding-ada-002 output dimension |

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

## Development workflow

- `make format`: black + `ruff check --fix`
- `make lint`: `ruff check` + `black --check` (what CI runs)
- `make test` / `make test-cov`: pytest, optionally with coverage
- Notebooks are **generated** by `scripts/generate_notebooks.py`. Edit the generator, then run `uv run python scripts/generate_notebooks.py`; direct edits to `.ipynb` files are lost on the next regeneration.

**Why uv over pip:** `uv sync` installs everything in one step (10-100× faster than pip), and `uv.lock` captures exact hashes for every transitive dependency — not just top-level pins.

## GPU requirements

Parameter unlearning requires a CUDA GPU. Memory pathway works on CPU.

- Tested on: NVIDIA A100 (40GB), RTX 4090 (24GB), RTX 3090 (24GB)
- Minimum: 24GB VRAM for the default model (`internistai/II-Medical-8B`) for inference. The parameter pathway currently does full fine-tuning plus a same-size frozen reference model, which does not fit in 24GB for an 8B model; use a smaller model (e.g. `Qwen/Qwen2.5-1.5B`) until LoRA support is added.
- Check: `python -c "import torch; print(torch.cuda.is_available())"`

Google Colab: Runtime > Change runtime type > GPU (T4 or A100).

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

## Notebooks run order

Run in order 01 → 07. Each notebook is self-contained with explanations.
Start with 01 and 02 to understand memory and parameter pathways before running experiments.

## Baselines reproduced

- Parameter-level: GA, NPO, Sequential LoRA, Adapter Merging
- Memory-level: Naive Deletion, Re-indexing, Retraining Oracle

## Paper reference

Wang et al., "Agentic Unlearning: When LLM Agent Meets Machine Unlearning", arXiv:2602.17692, 2026.
