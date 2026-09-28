"""
Factories: build every component from an SBUConfig.

Notebooks and scripts call these instead of hard-coding models, devices or
hyperparameters, so switching between stage 1 (Colab T4, small model) and
stage 2 (2x A100, II-Medical-8B) is a config change only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sbu.config import SBUConfig
from sbu.memory import (
    AuditLog,
    Blocklist,
    DependencyGraph,
    HybridRetriever,
    MemoryStore,
    MemoryUnlearner,
    MemoryWriter,
)
from sbu.parameter.data import create_dataloader, prepare_data
from sbu.parameter.trainer import ParameterUnlearner

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Labelled held-out split per dataset (MedMCQA's test split has no labels;
# MedReason ships only a train split).
TEST_SPLITS = {"medqa": "test", "medmcqa": "validation", "medreason": None}


# ─── Model ──────────────────────────────────────────────────────────


def resolve_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(name: str) -> torch.dtype:
    """
    "auto": bfloat16 on GPUs with native bf16 (compute capability >= 8.0,
    e.g. A100), otherwise float32 (e.g. T4, CPU). Pure float16 is never
    chosen automatically: AdamW on fp16 weights produces NaNs.
    """
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0):
            return torch.bfloat16
        return torch.float32
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def load_model_and_tokenizer(cfg: SBUConfig):
    """Load the pretrained student model and its tokenizer from the config."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name, trust_remote_code=cfg.model.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        dtype=resolve_dtype(cfg.model.dtype),
        device_map=cfg.model.device_map,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if cfg.model.device_map is None:
        model.to(resolve_device())
    return model, tokenizer


def build_parameter_unlearner(cfg: SBUConfig, model) -> ParameterUnlearner:
    """SBU parameter pathway (full fine-tuning) configured from cfg."""
    p = cfg.parameter
    return ParameterUnlearner(
        student_model=model,
        reference_mode=cfg.reference.mode,
        lambda_f=p.lambda_f,
        temperature=p.temperature,
        learning_rate=p.learning_rate,
        entropy_fallback=p.entropy_fallback,
        device=resolve_device(),
        reference_device=cfg.reference.device,
    )


def build_dataloader(
    cfg: SBUConfig, tokenizer, retain: list[dict], forget: list[dict]
) -> DataLoader:
    """Mixed retain/forget DataLoader for the parameter pathway."""
    dataset = prepare_data(
        tokenizer,
        [{"question": r["question"], "answer": r["answer"]} for r in retain],
        [{"question": r["question"]} for r in forget],
        max_length=cfg.model.max_length,
    )
    return create_dataloader(dataset, batch_size=cfg.parameter.batch_size)


# ─── Memory ─────────────────────────────────────────────────────────


@dataclass
class MemorySystem:
    store: MemoryStore
    graph: DependencyGraph
    blocklist: Blocklist
    audit: AuditLog
    writer: MemoryWriter
    retriever: HybridRetriever
    unlearner: MemoryUnlearner


def build_memory_system(cfg: SBUConfig) -> MemorySystem:
    """All memory-pathway components wired together from cfg."""
    m = cfg.memory
    store = MemoryStore(
        persist_dir=m.persist_dir,
        embedding_model=cfg.embedding.model,
        api_base=cfg.embedding.api_base,
    )
    graph = DependencyGraph()
    blocklist = Blocklist()
    audit = AuditLog()
    return MemorySystem(
        store=store,
        graph=graph,
        blocklist=blocklist,
        audit=audit,
        writer=MemoryWriter(store, graph),
        retriever=HybridRetriever(
            store,
            blocklist,
            top_k=m.top_k,
            oversampling=m.oversampling_factor,
            semantic_weight=m.semantic_weight,
            keyword_weight=m.keyword_weight,
        ),
        unlearner=MemoryUnlearner(
            store,
            graph,
            blocklist,
            audit,
            index_rebuild_threshold=m.index_rebuild_threshold,
        ),
    )


# ─── Data ───────────────────────────────────────────────────────────


def data_dir(cfg: SBUConfig) -> Path:
    """Dataset directory; relative paths resolve against the project root."""
    path = Path(cfg.data.data_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path / cfg.data.dataset


def load_records(cfg: SBUConfig, split: str) -> list[dict]:
    """Normalised records written by scripts/download_data.py."""
    path = data_dir(cfg) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/download_data.py"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def memory_id(index: int) -> str:
    """Memory ID of the index-th record in the memory pool."""
    return f"m_{index:04d}"


@dataclass
class Splits:
    memory_pool: list[dict]  # the records written to memory (m_0000...)
    forget: list[dict]  # D_F, drawn from the memory pool
    retain: list[dict]  # D_R, drawn from the memory pool
    test: list[dict]  # held-out labelled split ([] if the dataset has none)
    forget_ids: list[str]  # memory IDs of the forget records


def make_splits(cfg: SBUConfig) -> Splits:
    """
    Forget/retain splits drawn from the memory pool (the first
    memory.store_size training records), so every forget record has a
    memory ID. The test split is the dataset's labelled held-out split.
    """
    train = load_records(cfg, "train")
    pool = train[: cfg.memory.store_size]
    if cfg.data.qf >= len(pool):
        raise ValueError(
            f"data.qf={cfg.data.qf} must be < memory pool size {len(pool)}"
        )

    order = np.random.default_rng(cfg.data.seed).permutation(len(pool))
    forget_idx = order[: cfg.data.qf]
    retain_idx = order[cfg.data.qf :][: cfg.data.retain_size]

    test_split = TEST_SPLITS[cfg.data.dataset]
    test = load_records(cfg, test_split)[: cfg.data.test_size] if test_split else []

    return Splits(
        memory_pool=pool,
        forget=[pool[i] for i in forget_idx],
        retain=[pool[i] for i in retain_idx],
        test=test,
        forget_ids=[memory_id(int(i)) for i in forget_idx],
    )
