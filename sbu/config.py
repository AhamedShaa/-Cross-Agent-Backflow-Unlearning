"""
SBU Configuration
==================

Every tunable value lives in a YAML file under configs/. Switching model,
hardware or any hyperparameter means editing (or choosing) a config file,
never the source code:

    cfg = load_config("configs/kaggle.yaml")

Per-run changes (a smoke test, a quick tweak) are applied on top of the file
with apply_overrides, validated exactly like the file:

    cfg = apply_overrides(cfg, {"eval": {"max_new_tokens": 4096}})

The module-level constants below are the paper's values; they serve as
the dataclass defaults and as defaults for components used without a config.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

# --- Embedding ---
EMBEDDING_MODEL = "text-embedding-ada-002"
EMBEDDING_API_BASE = "https://openrouter.ai/api/v1"

# --- Retrieval ---
TOP_K = 5  # number of results to return
OVERSAMPLING_FACTOR = 3  # retrieve k*r candidates, filter, return k
SEMANTIC_WEIGHT = 0.7  # weight for cosine similarity in hybrid search
KEYWORD_WEIGHT = 0.3  # weight for BM25 keyword matching

# --- Blocklist ---
INDEX_REBUILD_THRESHOLD = 100  # tau: rebuild vector index when |B| > tau

# --- Chroma ---
COLLECTION_NAME = "sbu_memory"

DTYPES = ("auto", "float32", "bfloat16", "float16")
REFERENCE_MODES = ("random", "uniform")
# Retain targets: "short" = "The answer is X. text \boxed{X}" (v1, run 1);
# "reasoning" = the original model's own complete answer from the pool (v2)
RETAIN_TARGETS = ("short", "reasoning")
# What the forget loss reads (docs/decisions.md, D24)
FORGET_INPUTS = ("answer", "query", "record")
BNB_QUANT_TYPES = ("nf4", "fp4")
# Attention + MLP projections of Qwen2/Qwen3 (and most Llama-style models)
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
DATASETS = ("medqa", "medmcqa", "medreason")

# --- Multi-agent cross-agent backflow experiment ---
DEFAULT_HEDGE_PHRASES = (
    "i don't have enough information",
    "i do not have enough information",
    "i'm not sure",
    "i am not sure",
    "i do not know",
    "i don't know",
    "i cannot answer",
    "i can't answer",
    "unable to determine",
    "cannot provide",
    "no information available",
)


@dataclass
class ModelConfig:
    name: str = "Intelligent-Internet/II-Medical-8B"  # Qwen3-8B based
    # dtype of the modules that stay unquantized (embeddings, norms, lm_head).
    # auto: bfloat16 on GPUs with native bf16 support, otherwise float16 with
    # a 4-bit base (factory.student_dtype) and float32 without.
    dtype: str = "auto"
    device_map: str | None = None  # None = one device (GPU 0 when 4-bit)
    max_length: int = 448  # chat-formatted MedQA: p95 408, p99 517 tokens
    trust_remote_code: bool = False


@dataclass
class ReferenceConfig:
    # random:  frozen, randomly initialised model with the student's
    #          architecture (AutoModelForCausalLM.from_config)
    # uniform: KL target is a uniform distribution; no reference model loaded
    mode: str = "uniform"
    # random only. True: 4-bit, with the student's bitsandbytes settings
    # (~6 GB for 8B; its random weights are written to disk tensor by tensor
    # and reloaded, so it never needs the full model in RAM). False: the
    # student's dtype (~16 GB for 8B, built in RAM).
    quantize: bool = True
    # None = the student's (first) device; "auto" = split across all GPUs
    # (accelerate), for a reference larger than one GPU
    device: str | None = None


@dataclass
class ParameterConfig:
    lambda_f: float = 1.5  # forgetting coefficient (paper Eq. 3, value §4.3)
    temperature: float = 2.0  # softmax temperature T
    # AdamW rate, tuned on dev over {1e-5, 2e-5, 5e-5} (docs/decisions.md,
    # Reset #3)
    learning_rate: float = 1.0e-5
    epochs: int = 3
    # Fixed training length in optimizer updates, independent of the retain
    # size (one "epoch" of max_updates x gradient_accumulation_steps batches;
    # needs epochs: 1). None = epochs over the retain set
    max_updates: int | None = None
    # Early stop and checkpoint choice (docs/decisions.md, D26): the
    # zero-shot dev accuracy must stay at >= utility_floor x the original's;
    # None = no early stop (no probes, e.g. notebooks 05 and 08)
    utility_floor: float | None = None
    retain_targets: str = "short"
    # What the forget loss reads (docs/decisions.md, D24): "answer" = the
    # original model's answer, the loss on its answer content (Reset #1);
    # "query" = the forget query, the KL on its positions (Eq. 3 as
    # written); "record" = the forget item's stored memory text, the KL on
    # all of it (D_F ⊆ M). The entropy fallback fires only with "answer"
    forget_input: str = "answer"
    batch_size: int = 2  # sequences per optimizer batch (sampler)
    # Sequences per forward pass within a batch; None = the whole batch. With
    # 1, each sequence runs alone and the logits and losses are computed in
    # chunks of loss_chunk answer positions (long reasoning answers)
    micro_batch_size: int | None = None
    loss_chunk: int = 1024
    # Training sequence length (prompt + answer); None = model.max_length
    max_length: int | None = None
    forget_per_batch: int = 1  # forget samples in every batch; the rest retain
    gradient_accumulation_steps: int = 4  # effective batch = batch_size x this
    # Entropy fallback: at the answer-letter position, -H over A-D instead of
    # the KL when the top option probability (softmax over A-D) is above this
    fallback_threshold: float = 0.5
    nan_guard: bool = True  # use -H(p) when the forget loss is NaN/inf
    gradient_checkpointing: bool = True  # trade compute for activation memory
    # Root folder for per-run checkpoints (adapters + optimizer, every epoch);
    # relative paths resolve against the project root. None = no checkpoints.
    checkpoint_dir: str | None = None
    # Also save every N optimizer updates within an epoch (0 = epoch ends only),
    # so a crash or disconnect loses at most N updates
    checkpoint_every: int = 25


@dataclass
class LoraSettings:
    # Adapters on the student; the base weights stay frozen
    r: int = 16
    alpha: int | None = None  # None = 2 * r (Biderman et al. 2024)
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(LORA_TARGET_MODULES))


@dataclass
class ReencodeConfig:
    """
    Re-encoding the stored memories into the model before unlearning
    (docs/decisions.md, D33; our construction, not the paper's experiment):
    a separate LoRA adapter trained on the memory texts (the answer tokens
    only), merged into the base checkpoint. Off by default, so every earlier
    run id and evaluation folder stays the same. TOFU's schedule with
    QLoRA's adapter recipe.
    """

    enabled: bool = False
    epochs: int = 5  # TOFU §3.1, App. B
    warmup_epochs: float = 1.0  # TOFU App. B: linear warmup in the first epoch
    learning_rate: float = 2.0e-4  # QLoRA Table 9 (7B, 13B); constant after warmup
    batch_size: int = 8  # texts per forward pass
    gradient_accumulation_steps: int = 4  # effective batch 32 (TOFU §3.1)
    weight_decay: float = 0.01  # TOFU App. B ("0.01 and 0")
    max_grad_norm: float = 0.3  # QLoRA App. B.2
    lora_r: int = 64  # QLoRA App. B.2: r 64, alpha 16, dropout 0.1 (<= 13B)
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    seed: int = 42


@dataclass
class QuantizationConfig:
    # student_4bit: load the student's frozen base weights in 4-bit (QLoRA)
    student_4bit: bool = True
    bnb_quant_type: str = "nf4"
    # auto: bfloat16 on GPUs with native bf16 support, otherwise float16
    bnb_compute_dtype: str = "auto"
    bnb_double_quant: bool = True


@dataclass
class MemoryConfig:
    store_size: int = 2000
    top_k: int = TOP_K
    oversampling_factor: int = OVERSAMPLING_FACTOR
    semantic_weight: float = SEMANTIC_WEIGHT
    keyword_weight: float = KEYWORD_WEIGHT
    index_rebuild_threshold: int = INDEX_REBUILD_THRESHOLD  # tau
    persist_dir: str | None = None  # None = in-memory store
    # The agent's retrieved memories in the training and evaluation prompts
    # (docs/decisions.md, D25): the top_k memories, then the question
    in_prompt: bool = False
    # The memory pathway runs before the parameter pathway; false = the
    # paper's "w/o Mem" (Table 6): training and evaluation see the full memory
    unlearn: bool = True


@dataclass
class EmbeddingConfig:
    model: str = EMBEDDING_MODEL
    api_base: str = EMBEDDING_API_BASE
    # Each text's vector is kept here and reused by later sessions
    # (docs/decisions.md, D27); relative paths resolve against the project
    # root. None = no cache
    cache_dir: str | None = None


@dataclass
class DataConfig:
    dataset: str = "medqa"
    data_dir: str = "data"  # relative to the project root
    qf: int = 100  # forget-set size (paper: 100 and 1000)
    # Retain samples used in parameter training; None = every remaining
    # pool record (with retain_targets "reasoning": every complete answer)
    retain_size: int | None = 500
    test_size: int = 200  # test / non-member samples used in evaluation
    # Drives the forget/retain split, LoRA init, the random reference, batch
    # order and eval sampling; runs with different seeds get separate folders
    seed: int = 42
    # Draws the test and generalisation sets: fixed across run seeds, so
    # every run is scored on the same questions and the original model's
    # test/gen answers are generated once (factory.shared_generations)
    test_seed: int = 42
    # The dev set: dev_size records drawn with pool_seed from the dataset's
    # held-out split (factory.DEV_SPLITS: MedQA dev, MedMCQA validation minus
    # the test sample), unseen like the test set and the same for every run
    # seed; never trained on or reported (docs/decisions.md, D3). pool_seed
    # also orders the pool for the retain sample. 0 = no dev set (v1)
    dev_size: int = 0
    pool_seed: int = 42


@dataclass
class EvalConfig:
    batch_size: int = 8  # sequences generated together (per GPU)
    # Dev questions generated after training to check that the model still
    # reasons and answers (the gate), before the full evaluation (40: one
    # question is 2.5 points of the box rate)
    gate_size: int = 40
    # Forget questions in the gate (forget accuracy, reasoning check)
    gate_forget_size: int = 20
    # The gate passes when at least this share of those answers reasons
    # (contains <think>; docs/decisions.md)
    gate_think_share: float = 0.8
    # ... and when the dev box rate (answers with the model's own \\boxed{}
    # letter) is at most this many percentage points below the original's
    gate_max_box_fall: float = 5.0
    # True: generate on every visible GPU, one copy of the student per GPU
    # (factory.eval_replicas); needs the student on one GPU (device_map null)
    data_parallel: bool = False
    # Reasoning traces are long; a cut-off answer counts as "no answer"
    max_new_tokens: int = 2048
    # Sampling settings of the II-Medical-8B model card (0 = greedy)
    temperature: float = 0.6
    top_p: float = 0.9
    judge_model: str = "openai/gpt-4o-mini"
    judge_cache: str = "outputs/judge_cache.jsonl"
    # Root for evaluation results (generations, metrics, MIA, summary) saved
    # as they are computed; relative paths resolve against the project root
    # (kaggle.yaml: /kaggle/working/sbu_results, the notebook's saved output)
    results_dir: str = "outputs/results"


@dataclass
class MultiAgentConfig:
    hedge_phrases: list[str] = field(
        default_factory=lambda: list(DEFAULT_HEDGE_PHRASES)
    )
    similarity_threshold: float = 0.3  # below this -> low confidence -> delegate
    leak_threshold: float = 0.75  # FactLeakDetector embedding-match threshold
    judge_model: str = "openai/gpt-4o-mini"
    write_received_to_memory: bool = True  # enable/disable the C5 leak path
    n_questions: int = 50  # per-dataset forget-set sample size
    trace_output_dir: str = "outputs/multiagent_traces"


@dataclass
class SBUConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    parameter: ParameterConfig = field(default_factory=ParameterConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    reencode: ReencodeConfig = field(default_factory=ReencodeConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    multiagent: MultiAgentConfig = field(default_factory=MultiAgentConfig)

    def validate(self) -> None:
        errors = []
        if self.model.dtype not in DTYPES:
            errors.append(f"model.dtype must be one of {DTYPES}")
        if self.reference.mode not in REFERENCE_MODES:
            errors.append(f"reference.mode must be one of {REFERENCE_MODES}")
        if self.quantization.bnb_quant_type not in BNB_QUANT_TYPES:
            errors.append(
                f"quantization.bnb_quant_type must be one of {BNB_QUANT_TYPES}"
            )
        if self.quantization.bnb_compute_dtype not in DTYPES:
            errors.append(f"quantization.bnb_compute_dtype must be one of {DTYPES}")
        if self.data.dataset not in DATASETS:
            errors.append(f"data.dataset must be one of {DATASETS}")
        if self.parameter.temperature <= 0:
            errors.append("parameter.temperature must be > 0")
        if not 1 <= self.parameter.forget_per_batch < self.parameter.batch_size:
            errors.append("parameter.forget_per_batch must be in [1, batch_size)")
        if self.parameter.checkpoint_every < 0:
            errors.append("parameter.checkpoint_every must be >= 0")
        if self.parameter.gradient_accumulation_steps < 1:
            errors.append("parameter.gradient_accumulation_steps must be >= 1")
        if self.eval.data_parallel and self.model.device_map is not None:
            errors.append("eval.data_parallel needs model.device_map: null")
        if self.eval.temperature < 0:
            errors.append("eval.temperature must be >= 0")
        if not 0 < self.eval.top_p <= 1:
            errors.append("eval.top_p must be in (0, 1]")
        if self.parameter.retain_targets not in RETAIN_TARGETS:
            errors.append(f"parameter.retain_targets must be one of {RETAIN_TARGETS}")
        if self.parameter.forget_input not in FORGET_INPUTS:
            errors.append(f"parameter.forget_input must be one of {FORGET_INPUTS}")
        if not self.memory.unlearn and not self.memory.in_prompt:
            errors.append(
                "memory.unlearn: false (w/o Mem) needs memory.in_prompt: true; "
                "without memory in the prompts the memory pathway changes nothing"
            )
        if not 0 <= self.parameter.fallback_threshold <= 1:
            errors.append("parameter.fallback_threshold must be in [0, 1]")
        floor = self.parameter.utility_floor
        if floor is not None and not 0 < floor <= 1:
            errors.append("parameter.utility_floor must be in (0, 1]")
        if self.parameter.max_updates is not None and self.parameter.epochs != 1:
            errors.append("parameter.max_updates needs parameter.epochs: 1")
        if self.parameter.micro_batch_size not in (None, 1):
            errors.append("parameter.micro_batch_size must be 1 or null")
        if not 0 <= self.eval.gate_think_share <= 1:
            errors.append("eval.gate_think_share must be in [0, 1]")
        if not 0 <= self.eval.gate_max_box_fall <= 100:
            errors.append("eval.gate_max_box_fall must be in [0, 100] (points)")
        if self.data.dev_size < 0:
            errors.append("data.dev_size must be >= 0")
        # Forget and retain come from the memory pool; dev does not (D3). v2
        # answers exactly retain_size records, so they must exist
        if self.data.qf >= self.memory.store_size:
            errors.append("data.qf must be < memory.store_size")
        elif (
            self.data.dev_size
            and self.data.retain_size is not None
            and self.data.qf + self.data.retain_size > self.memory.store_size
        ):
            errors.append("data.qf + data.retain_size must be <= memory.store_size")
        if self.parameter.lambda_f < 0:
            errors.append("parameter.lambda_f must be >= 0")
        if self.memory.semantic_weight < 0 or self.memory.keyword_weight < 0:
            errors.append("memory weights must be >= 0")
        if not 0 <= self.multiagent.similarity_threshold <= 1:
            errors.append("multiagent.similarity_threshold must be in [0, 1]")
        if not 0 <= self.multiagent.leak_threshold <= 1:
            errors.append("multiagent.leak_threshold must be in [0, 1]")
        if self.multiagent.n_questions < 1:
            errors.append("multiagent.n_questions must be >= 1")
        r = self.reencode
        if not 0 <= r.warmup_epochs <= r.epochs:
            errors.append("reencode.warmup_epochs must be in [0, reencode.epochs]")
        if r.learning_rate <= 0 or r.max_grad_norm <= 0:
            errors.append("reencode.learning_rate and max_grad_norm must be > 0")
        if r.weight_decay < 0:
            errors.append("reencode.weight_decay must be >= 0")
        if not 0 <= r.lora_dropout < 1:
            errors.append("reencode.lora_dropout must be in [0, 1)")
        if r.enabled and self.parameter.checkpoint_dir is None:
            errors.append(
                "reencode.enabled needs parameter.checkpoint_dir (the adapter)"
            )
        for name in (
            "model.max_length",
            "parameter.epochs",
            "parameter.batch_size",
            "data.qf",
            "eval.batch_size",
            "eval.gate_size",
            "eval.gate_forget_size",
            "memory.top_k",
            "lora.r",
            "parameter.loss_chunk",
            "reencode.epochs",
            "reencode.batch_size",
            "reencode.gradient_accumulation_steps",
            "reencode.lora_r",
            "reencode.lora_alpha",
        ):
            section, key = name.split(".")
            if getattr(getattr(self, section), key) < 1:
                errors.append(f"{name} must be >= 1")
        for name in (
            "parameter.max_updates",
            "parameter.micro_batch_size",
            "parameter.max_length",
            "data.retain_size",
        ):
            section, key = name.split(".")
            value = getattr(getattr(self, section), key)
            if value is not None and value < 1:
                errors.append(f"{name} must be >= 1 (or null)")
        if errors:
            raise ValueError("Invalid config:\n  " + "\n  ".join(errors))


# Keys of earlier designs, dropped when an old config is read again (e.g. a
# run record's "settings" in the aggregation): the likelihood stopping rule
# replaced by D26
RETIRED_KEYS = {
    "parameter": ("overdamage_patience", "plateau_patience", "plateau_epsilon")
}


def _build_section(cls, values: dict | None, section: str):
    values = {
        k: v
        for k, v in (values or {}).items()
        if k not in RETIRED_KEYS.get(section, ())
    }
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


def apply_overrides(cfg: SBUConfig, overrides: dict) -> SBUConfig:
    """
    A new config with {"section": {"key": value}} replaced. Validated like a
    config file: unknown sections/keys and invalid values raise. The given
    config is not modified.
    """
    raw = asdict(cfg)
    for section, values in overrides.items():
        if section not in raw:
            raise ValueError(
                f"Unknown config section: {section!r}. Allowed: {sorted(raw)}"
            )
        raw[section].update(values)
    return config_from_dict(raw)
