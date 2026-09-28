"""
SBU Configuration
==================

Every tunable value lives in a YAML file under configs/. Switching model,
hardware or any hyperparameter means editing (or choosing) a config file,
never the source code:

    cfg = load_config("configs/stage1_colab_t4.yaml")

The module-level constants below are the paper's values; they serve as
the dataclass defaults and as defaults for components used without a config.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

# --- Embedding ---
EMBEDDING_MODEL = "text-embedding-ada-002"
EMBEDDING_DIM = 1536
EMBEDDING_API_BASE = "https://openrouter.ai/api/v1"

# --- Retrieval ---
TOP_K = 5  # number of results to return
OVERSAMPLING_FACTOR = 3  # retrieve k*r candidates, filter, return k
SEMANTIC_WEIGHT = 0.7  # weight for cosine similarity in hybrid search
KEYWORD_WEIGHT = 0.3  # weight for BM25 keyword matching

# --- Memory ---
MEMORY_TYPES = ["episodic", "semantic", "reflection", "kg"]

# --- Blocklist ---
INDEX_REBUILD_THRESHOLD = 100  # tau: rebuild vector index when |B| > tau

# --- Chroma ---
COLLECTION_NAME = "sbu_memory"

DTYPES = ("auto", "float32", "bfloat16", "float16")
REFERENCE_MODES = ("random", "uniform")
DATASETS = ("medqa", "medmcqa", "medreason")


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-0.5B"
    # auto: bfloat16 on GPUs with native bf16 support, otherwise float32.
    # float16 is accepted for inference only: pure-fp16 AdamW produces NaN
    # weights, so the parameter unlearner refuses to train in float16.
    dtype: str = "auto"
    device_map: str | None = None  # e.g. "auto" to shard across GPUs
    max_length: int = 512
    trust_remote_code: bool = False


@dataclass
class ReferenceConfig:
    # random:  frozen, randomly initialised model with the student's
    #          architecture (AutoModelForCausalLM.from_config)
    # uniform: KL target is a uniform distribution; no reference model loaded
    mode: str = "random"
    device: str | None = None  # None = the student's (first) device


@dataclass
class ParameterConfig:
    lambda_f: float = 1.5  # forgetting coefficient (paper Eq. 3)
    temperature: float = 2.0  # softmax temperature T
    learning_rate: float = 1.0e-5
    epochs: int = 3
    batch_size: int = 4
    entropy_fallback: bool = True  # use -H(p) when the KL is NaN/inf


@dataclass
class MemoryConfig:
    store_size: int = 2000
    top_k: int = TOP_K
    oversampling_factor: int = OVERSAMPLING_FACTOR
    semantic_weight: float = SEMANTIC_WEIGHT
    keyword_weight: float = KEYWORD_WEIGHT
    index_rebuild_threshold: int = INDEX_REBUILD_THRESHOLD  # tau
    persist_dir: str | None = None  # None = in-memory store


@dataclass
class EmbeddingConfig:
    model: str = EMBEDDING_MODEL
    api_base: str = EMBEDDING_API_BASE
    dimension: int = EMBEDDING_DIM


@dataclass
class DataConfig:
    dataset: str = "medqa"
    data_dir: str = "data"  # relative to the project root
    qf: int = 100  # forget-set size (paper: 100 and 1000)
    retain_size: int = 500  # retain samples used in parameter training
    test_size: int = 500  # test / non-member samples used in evaluation
    seed: int = 42


@dataclass
class EvalConfig:
    batch_size: int = 8
    max_new_tokens: int = 512
    judge_model: str = "openai/gpt-4o-mini"
    judge_cache: str = "outputs/judge_cache.jsonl"


@dataclass
class SBUConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    parameter: ParameterConfig = field(default_factory=ParameterConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def validate(self) -> None:
        errors = []
        if self.model.dtype not in DTYPES:
            errors.append(f"model.dtype must be one of {DTYPES}")
        if self.reference.mode not in REFERENCE_MODES:
            errors.append(f"reference.mode must be one of {REFERENCE_MODES}")
        if self.data.dataset not in DATASETS:
            errors.append(f"data.dataset must be one of {DATASETS}")
        if self.parameter.temperature <= 0:
            errors.append("parameter.temperature must be > 0")
        if self.parameter.lambda_f < 0:
            errors.append("parameter.lambda_f must be >= 0")
        if self.memory.semantic_weight < 0 or self.memory.keyword_weight < 0:
            errors.append("memory weights must be >= 0")
        for name in (
            "model.max_length",
            "parameter.epochs",
            "parameter.batch_size",
            "data.qf",
            "eval.batch_size",
            "memory.top_k",
        ):
            section, key = name.split(".")
            if getattr(getattr(self, section), key) < 1:
                errors.append(f"{name} must be >= 1")
        if errors:
            raise ValueError("Invalid config:\n  " + "\n  ".join(errors))


def _build_section(cls, values: dict | None, section: str):
    values = values or {}
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(
            f"Unknown key(s) in config section '{section}': {sorted(unknown)}. "
            f"Allowed: {sorted(known)}"
        )
    return cls(**values)


def config_from_dict(raw: dict) -> SBUConfig:
    """Build and validate an SBUConfig from a plain dict."""
    raw = raw or {}
    sections = {f.name: f for f in fields(SBUConfig)}
    unknown = set(raw) - set(sections)
    if unknown:
        raise ValueError(
            f"Unknown config section(s): {sorted(unknown)}. Allowed: {sorted(sections)}"
        )
    kwargs = {
        name: _build_section(f.default_factory().__class__, raw.get(name), name)
        for name, f in sections.items()
    }
    cfg = SBUConfig(**kwargs)
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> SBUConfig:
    """Load a YAML config file. Unknown keys raise, so typos fail loudly."""
    with open(path, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f))
