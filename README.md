# SBU: Synchronized Backflow Unlearning

Reproduction of "Agentic Unlearning: When LLM Agent Meets Machine Unlearning" (arXiv:2602.17692).

This implementation builds SBU from scratch since no official code was released.

## What this project does

SBU removes information from LLM agents that use both model weights and external memory.
It prevents **backflow**: the loop where deleted content re-enters the system through
either the retrieval pathway (memory to model) or the generation pathway (model to memory).

Two pathways work together:
- **Memory pathway**: dependency-aware deletion with blocklist, reference counting, and audit trail
- **Parameter pathway**: KL-to-random alignment that makes the model uncertain on forget queries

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
│   │   ├── data.py             # Mixed-batch data loader
│   │   └── trainer.py          # Training loop with frozen reference model
│   ├── orchestrator.py         # Synchronized dual-pathway protocol
│   └── agent.py                # Retrieve-generate-write agent loop
├── notebooks/                  # Experiments (one per dataset + extras)
│   ├── 01_memory_pipeline.ipynb
│   ├── 02_parameter_pathway.ipynb
│   ├── 03_medqa_experiments.ipynb
│   ├── 04_medmcqa_experiments.ipynb
│   ├── 05_medreason_experiments.ipynb
│   ├── 06_agent_loop_eval.ipynb
│   └── 07_ablation_studies.ipynb
├── scripts/
│   └── download_data.py        # Download and prepare datasets
├── configs/
│   └── default.yaml            # Hyperparameter config
├── data/                       # Downloaded datasets (gitignored)
├── requirements.txt            # Pinned dependencies
├── setup.py                    # Package installation
├── .gitignore
└── README.md
```

## Setup

### 1. Clone and create environment

```bash
git clone https://github.com/YOUR_USERNAME/sbu-unlearning.git
cd sbu-unlearning

python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install -e .   # install sbu as editable package
```

### 3. GPU setup

This project requires a CUDA-capable GPU for parameter unlearning.
Tested on: NVIDIA A100 (40GB), RTX 4090 (24GB), RTX 3090 (24GB).

Check your GPU:
```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

If using Google Colab:
- Runtime > Change runtime type > GPU (T4 or A100)
- The notebooks include Colab-specific setup cells

If using a cloud instance (Lambda, RunPod, Vast.ai):
- Select an instance with at least 24GB VRAM
- CUDA 12.1+ and PyTorch 2.x should be pre-installed

### 4. Set API keys

```bash
export OPENAI_API_KEY="sk-..."   # for text-embedding-ada-002
```

Or create a `.env` file:
```
OPENAI_API_KEY=sk-...
```

### 5. Download datasets

```bash
python scripts/download_data.py
```

This downloads MedQA, MedMCQA, and MedReason from HuggingFace.

### 6. Run experiments

```bash
jupyter lab
```

Open notebooks in order. Each is self-contained with explanations.

## Key hyperparameters (from the paper)

| Parameter | Value | What it controls |
|-----------|-------|------------------|
| lambda_F | 1.5 | Forget-vs-retain balance |
| T | 2.0 | Softmax temperature |
| top_k | 5 | Retrieval results per query |
| tau | 100 | Blocklist threshold for index rebuild |
| semantic_weight | 0.7 | Hybrid search: semantic component |
| keyword_weight | 0.3 | Hybrid search: keyword component |
| embedding_dim | 1536 | text-embedding-ada-002 dimension |

## Baselines reproduced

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
