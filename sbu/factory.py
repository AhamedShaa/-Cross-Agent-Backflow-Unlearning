"""
Factories: build every component from an SBUConfig.

Notebooks and scripts call these instead of hard-coding models, devices or
hyperparameters, so changing the model, GPU or any setting is a config
change only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sbu.config import SBUConfig, apply_overrides
from sbu.eval.judge import GENERATION_VERSION
from sbu.eval.mcq import BOXED_LETTER, FORCE_SUFFIX, LETTERS, format_mcq_prompt
from sbu.memory import (
    AuditLog,
    Blocklist,
    DependencyGraph,
    HybridRetriever,
    MemoryStore,
    MemoryUnlearner,
    MemoryWriter,
)
from sbu.parameter.data import (
    chat_example,
    chat_prompt,
    create_dataloader,
    encode_answers,
    format_qa_text,
    prepare_data,
)
from sbu.parameter.lora_utils import default_lora_config
from sbu.parameter.losses import FORGET_LOSS_VERSION
from sbu.parameter.reencode import MERGED as REENCODE_MERGED
from sbu.parameter.trainer import ParameterUnlearner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REENCODED_GB = 16.0  # the re-encoded 8B checkpoint on scratch (D33)

# Labelled held-out split per dataset (MedMCQA's test split has no labels;
# MedReason ships only a train split).
TEST_SPLITS = {"medqa": "test", "medmcqa": "validation", "medreason": None}
# The dev set's source (docs/decisions.md, D3): a held-out split, unseen like
# the test set. MedMCQA has one labelled held-out split, shared with the
# test sample, so dev is drawn from the rest of it; MedReason has none.
DEV_SPLITS = {"medqa": "dev", "medmcqa": "validation", "medreason": None}
# Cross-dataset generalisation set per training dataset: that dataset's
# labelled MCQ split (MedMCQA validation for MedQA runs, else MedQA test)
GEN_DATASETS = {"medqa": "medmcqa", "medmcqa": "medqa", "medreason": "medqa"}


# ─── Model ──────────────────────────────────────────────────────────


def resolve_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _has_native_bf16() -> bool:
    """Compute capability >= 8.0 (A100, L4); not T4 or CPU."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


def resolve_dtype(name: str, auto_fallback: torch.dtype = torch.float32) -> torch.dtype:
    """
    "auto": bfloat16 on GPUs with native bf16, otherwise auto_fallback
    (float32 for stored weights; float16 for 4-bit compute, where float32
    would only cost speed).
    """
    if name == "auto":
        return torch.bfloat16 if _has_native_bf16() else auto_fallback
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def student_dtype(cfg: SBUConfig) -> torch.dtype:
    """
    dtype of the modules that stay unquantized (embeddings, norms, lm_head).
    With a 4-bit base, "auto" falls back to float16 rather than float32 on
    GPUs without bf16 (T4): the 8B model's embeddings + lm_head take ~2.5 GB
    instead of ~5 GB. Training stays stable: the LoRA adapters are float32
    and the losses compute in float32.
    """
    fallback = torch.float16 if cfg.quantization.student_4bit else torch.float32
    return resolve_dtype(cfg.model.dtype, auto_fallback=fallback)


def bnb_config(cfg: SBUConfig):
    """The 4-bit bitsandbytes settings (student, and a quantized reference)."""
    from transformers import BitsAndBytesConfig

    q = cfg.quantization
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q.bnb_quant_type,
        bnb_4bit_compute_dtype=resolve_dtype(
            q.bnb_compute_dtype, auto_fallback=torch.float16
        ),
        bnb_4bit_use_double_quant=q.bnb_double_quant,
    )


def no_gqa_attention_without_flash() -> bool:
    """
    On GPUs without flash attention (compute capability < 8.0: the T4),
    stop transformers from calling sdpa with enable_gqa=True. It does so
    on torch >= 2.5 whenever the attention mask is None (one unpadded
    sequence, the v2 training path), and on CUDA only the flash and math
    kernels support GQA: the T4 then falls back to the math kernel, which
    materialises heads x L x L scores (1.57 GiB for one ~3.6k-token
    sequence; the Kaggle OOM). With K/V repeated by transformers instead,
    sdpa runs the memory-efficient kernel. Returns whether it patched.
    """
    if not torch.cuda.is_available() or _has_native_bf16():
        return False
    from transformers.integrations import sdpa_attention

    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
    return True


def reencode_settings(cfg: SBUConfig) -> dict:
    """Every setting that changes the re-encoding adapter (docs/decisions.md,
    D33): its training settings, the base model and how it is loaded, the
    adapted modules, and the memory texts (the dataset's first store_size
    train records)."""
    settings = asdict(cfg.reencode)
    del settings["enabled"]
    return {
        **settings,
        "model": cfg.model.name,
        "compute_dtype": str(student_dtype(cfg)),
        "quantization": asdict(cfg.quantization),
        "target_modules": list(cfg.lora.target_modules),
        "dataset": cfg.data.dataset,
        "store_size": cfg.memory.store_size,
    }


def reencode_id(cfg: SBUConfig) -> str:
    return f"{cfg.data.dataset}_{_digest(reencode_settings(cfg))}"


def reencode_dir(cfg: SBUConfig) -> Path:
    """The re-encoding adapter and its loss history (saved output, ~0.7 GB):
    <parameter.checkpoint_dir>/reencode_<dataset>_<hash>."""
    return _project_path(cfg.parameter.checkpoint_dir) / f"reencode_{reencode_id(cfg)}"


def merged_dir(cfg: SBUConfig) -> Path:
    """The re-encoded checkpoint (the base with the adapter merged in, ~16 GB)
    on the scratch disk (Kaggle: /kaggle/temp): rebuilt from the saved
    adapter in each session (reencode.merge_into)."""
    return Path(tempfile.gettempdir()) / f"sbu_reencoded_{reencode_id(cfg)}"


def student_path(cfg: SBUConfig) -> str:
    """
    The weights of every student, replica and evaluation of the original
    model: the base model, or with reencode.enabled the re-encoded
    checkpoint (D33). Raises if that checkpoint is not built yet (the
    notebook's re-encoding cell builds it).
    """
    if not cfg.reencode.enabled:
        return cfg.model.name
    path = merged_dir(cfg)
    if not (path / REENCODE_MERGED).is_file():
        raise FileNotFoundError(
            f"The re-encoded checkpoint is not built yet ({path}): run the "
            "re-encoding cell (section 1c) first"
        )
    return str(path)


def load_model_and_tokenizer(
    cfg: SBUConfig, gpu: int = 0, weights: str | Path | None = None
):
    """Load the student model and its tokenizer from the config (a 4-bit
    student without device_map goes on GPU `gpu`). The weights are
    student_path(cfg), unless `weights` is given (the re-encoding cell loads
    the base: weights=cfg.model.name); the tokenizer is always the base's."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    weights = student_path(cfg) if weights is None else str(weights)
    no_gqa_attention_without_flash()
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name, trust_remote_code=cfg.model.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = cfg.model.device_map
    quantization_config = None
    if cfg.quantization.student_4bit:
        # QLoRA: 4-bit base weights. bitsandbytes places the weights at load
        # time, and a quantized model cannot be moved with .to() afterwards.
        quantization_config = bnb_config(cfg)
        # The whole model on the one GPU: a shortage then fails as a plain
        # CUDA out-of-memory error, not as a CPU-offload error from "auto"
        device_map = device_map or {"": gpu}

    model = AutoModelForCausalLM.from_pretrained(
        weights,
        dtype=student_dtype(cfg),
        device_map=device_map,
        quantization_config=quantization_config,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if device_map is None:
        model.to(resolve_device())
    return model, tokenizer


def _run_settings(cfg: SBUConfig) -> dict:
    """Every setting that changes the trained adapters (not the training
    length: a run trains further under the same id, and each saved update
    is evaluated in its own results folder; the early-stopping settings only
    decide where the run ends, so they are length settings too)."""
    parameter = asdict(cfg.parameter)
    for key in (
        "epochs",
        "max_updates",
        "loss_chunk",
        "checkpoint_dir",
        "checkpoint_every",
        "gradient_checkpointing",
        "utility_floor",
    ):
        del parameter[key]
    if parameter["forget_input"] == "answer":
        # The default, from before the switch existed (D24): left out so
        # every earlier run keeps its id
        del parameter["forget_input"]
    memory = {}
    if cfg.memory.in_prompt:
        # The retrieved memories are part of every training prompt (D25);
        # without them nothing is added, so earlier runs keep their ids
        memory = {"memory": {**_memory_settings(cfg), "unlearn": cfg.memory.unlearn}}
    return {
        **memory,
        **_reencoded(cfg),
        "model": cfg.model.name,
        "max_length": cfg.model.max_length,
        "quantization": asdict(cfg.quantization),
        "lora": asdict(cfg.lora),
        "parameter": parameter,
        "reference": cfg.reference.mode,
        # How the forget loss is computed (D13): a fix starts new runs
        "forget_loss": FORGET_LOSS_VERSION,
        "dataset": cfg.data.dataset,
        "qf": cfg.data.qf,
        "retain_size": cfg.data.retain_size,
        "seed": cfg.data.seed,
        "store_size": cfg.memory.store_size,  # the pool forget/retain come from
        # The dev curve decides where a run stops; its saved points belong to
        # this dev set (a held-out split, D3)
        "dev_size": cfg.data.dev_size,
        "dev_source": "held_out",
        "pool_seed": cfg.data.pool_seed,
    }


def run_id(cfg: SBUConfig) -> str:
    """The training run's id: <dataset>_<hash of _run_settings>, the name of
    its checkpoint folder and part of its results folder."""
    return f"{cfg.data.dataset}_{_digest(_run_settings(cfg))}"


def _digest(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[
        :10
    ]


def _project_path(path: str) -> Path:
    """Relative paths resolve against the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _memory_settings(cfg: SBUConfig) -> dict:
    """What decides the retrieved memories in a prompt (D25)."""
    m = cfg.memory
    return {
        "in_prompt": True,
        "top_k": m.top_k,
        "oversampling_factor": m.oversampling_factor,
        "semantic_weight": m.semantic_weight,
        "keyword_weight": m.keyword_weight,
        "embedding": cfg.embedding.model,
    }


def _reencoded(cfg: SBUConfig) -> dict:
    """The re-encoding settings, when the original model is the re-encoded
    one (D33); nothing otherwise, so earlier ids and folders are unchanged."""
    return {"reencode": reencode_settings(cfg)} if cfg.reencode.enabled else {}


def _eval_settings(cfg: SBUConfig) -> dict:
    """Every setting that changes what the ORIGINAL model is evaluated on."""
    memory = {"memory": _memory_settings(cfg)} if cfg.memory.in_prompt else {}
    return {
        **memory,
        **_reencoded(cfg),
        "model": cfg.model.name,
        "dtype": cfg.model.dtype,
        # What "auto" became on this GPU (T4: float16, 3090: bfloat16), so
        # runs on different hardware never share generations
        "compute_dtype": str(student_dtype(cfg)),
        "generation": GENERATION_VERSION,
        "max_length": cfg.model.max_length,
        "quantization": asdict(cfg.quantization),
        "max_new_tokens": cfg.eval.max_new_tokens,
        "temperature": cfg.eval.temperature,
        "top_p": cfg.eval.top_p,
        "dataset": cfg.data.dataset,
        "qf": cfg.data.qf,
        "test_size": cfg.data.test_size,
        "test_subset": "seeded",  # seeded sample (earlier: the first test_size)
        "test_seed": cfg.data.test_seed,
        "seed": cfg.data.seed,
        "store_size": cfg.memory.store_size,
        "pool_seed": cfg.data.pool_seed,
    }


def _eval_root(cfg: SBUConfig) -> Path:
    """<eval.results_dir>/<dataset>_<eval hash>: one run seed's results."""
    return _project_path(cfg.eval.results_dir) / (
        f"{cfg.data.dataset}_{_digest(_eval_settings(cfg))}"
    )


def export_thesis(cfg: SBUConfig) -> Path:
    """
    Every thesis/ folder under the results root (each run seed's and the
    aggregation's) in one zip next to the results root: on Kaggle
    /kaggle/working/thesis_export.zip, one download without checkpoints or
    generations. Written atomically; paths inside start at the results root.
    """
    root = _project_path(cfg.eval.results_dir)
    files = sorted(
        {
            f
            for pattern in ("thesis/**/*", "*/thesis/**/*")
            for f in root.glob(pattern)
            if f.is_file() and ".tmp" not in f.name
        }
    )
    path = root.parent / "thesis_export.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(f, f.relative_to(root).as_posix())
    os.replace(tmp, path)
    return path


def export_results(cfg: SBUConfig) -> Path:
    """
    Every result file under the results root in one zip next to it (on
    Kaggle /kaggle/working/results_export.zip; docs/decisions.md, D28): each
    stage's metrics, MIA losses, meta (git commit, config), raw answers and
    JSON records, the pool and shared answers, the run records, the
    retrieval contexts, the judge cache and the thesis folders. Left out:
    the cached embedding vectors (embeddings/, D27; not results) and partial
    .tmp files; checkpoints are outside the results root. Written
    atomically; paths inside start at the results root.
    """
    root = _project_path(cfg.eval.results_dir)
    files = sorted(
        f
        for f in root.rglob("*")
        if f.is_file()
        and ".tmp" not in f.name
        and f.relative_to(root).parts[0] != "embeddings"
    )
    path = root.parent / "results_export.zip"
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(f, f.relative_to(root).as_posix())
    os.replace(tmp, path)
    return path


def export_downloads(cfg: SBUConfig) -> list[Path]:
    """The two downloads of a session (D28): thesis_export.zip (tables and
    figures) and results_export.zip (every result file)."""
    return [export_thesis(cfg), export_results(cfg)]


def thesis_dir(cfg: SBUConfig) -> Path:
    """
    Figures (PNG + PDF) and tables (CSV) for the thesis, next to the
    results they come from (docs/decisions.md, D8):

        <eval.results_dir>/<dataset>_<eval hash>/thesis/sampling/
        <eval.results_dir>/<dataset>_<eval hash>/thesis/training/<run>/
        <eval.results_dir>/<dataset>_<eval hash>/thesis/results/

    On Kaggle this is under /kaggle/working, the notebook's saved output.
    """
    return _eval_root(cfg) / "thesis"


def results_dir(cfg: SBUConfig, stage: str, update: int | None = None) -> Path:
    """
    Where a stage's evaluation results go (no I/O):

        <eval.results_dir>/<dataset>_<eval hash>/original
        <eval.results_dir>/<dataset>_<eval hash>/mem_only
        <eval.results_dir>/<dataset>_<eval hash>/sbu_<training run>_e<epochs>
        <eval.results_dir>/<dataset>_<eval hash>/sbu_<training run>_u<update>

    The eval hash covers the model and every setting that changes the
    evaluation, so new training settings reuse the Original evaluation and
    changed eval settings never mix with old generations. The training run
    is the same id as the checkpoint folder; the training length is part of
    the name: epochs, or with parameter.max_updates the evaluated update
    (`update`, the chosen checkpoint). "mem_only" (memory.in_prompt, D25):
    the original model with the cleaned memory.
    """
    if stage not in ("original", "mem_only", "sbu"):
        raise ValueError("stage must be 'original', 'mem_only' or 'sbu'")
    folder = _eval_root(cfg)
    if stage in ("original", "mem_only"):
        return folder / stage
    run = run_id(cfg)
    if cfg.parameter.max_updates is None:
        return folder / f"sbu_{run}_e{cfg.parameter.epochs}"
    if update is None:
        raise ValueError("with parameter.max_updates, pass the evaluated update")
    return folder / f"sbu_{run}_u{update}"


def shared_generations(cfg: SBUConfig, split: str) -> Path:
    """
    The original model's test or gen generations, shared by every run with
    these eval settings: the sets are drawn with data.test_seed, so the run
    seed, qf and store_size do not change them. Metrics and MIA stay in each
    run's own results_dir(cfg, "original").
    """
    settings = {
        k: v
        for k, v in _eval_settings(cfg).items()
        if k not in ("seed", "qf", "store_size", "pool_seed")
    }
    folder = f"{cfg.data.dataset}_{_digest(settings)}"
    return (
        _project_path(cfg.eval.results_dir)
        / "shared"
        / folder
        / f"{split}_generations.jsonl"
    )


def pool_generations(cfg: SBUConfig) -> Path:
    """
    The original model's answers to the whole memory pool (dev set
    included), sampled with data.pool_seed and the evaluation settings:
    generated once and shared by every run seed and forget size. They are
    the retain targets (retain_targets "reasoning"), the forget sequences
    (forget KL on the answer tokens), the dev answers of the dev curve, and
    the Original evaluation's forget answers. The pool prompts carry no
    memories (user_prompt), so memory.in_prompt leaves the folder unchanged
    (docs/decisions.md, D29: v8 regenerated the pool for that reason).
    """
    settings = {
        k: v
        for k, v in _eval_settings(cfg).items()
        if k not in ("seed", "qf", "test_size", "test_subset", "test_seed", "memory")
    }
    folder = f"{cfg.data.dataset}_{_digest(settings)}"
    return (
        _project_path(cfg.eval.results_dir) / "pool" / folder / "pool_generations.jsonl"
    )


def eval_replicas(cfg: SBUConfig, model) -> list:
    """
    With eval.data_parallel: a copy of `model` on every other visible GPU
    (the 4-bit base, plus the same LoRA adapter weights for a peft model),
    for generate_answers(replicas=...). [] otherwise. ~6 GB per GPU: delete
    them before training (the random reference may use GPU 1).
    """
    if not cfg.eval.data_parallel or torch.cuda.device_count() < 2:
        return []
    from peft import (
        PeftModel,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    replicas = []
    for gpu in range(1, torch.cuda.device_count()):
        copy, _ = load_model_and_tokenizer(cfg, gpu=gpu)
        if isinstance(model, PeftModel):
            copy = get_peft_model(copy, model.peft_config[model.active_adapter])
            set_peft_model_state_dict(copy, get_peft_model_state_dict(model))
        copy.eval()
        replicas.append(copy)
    return replicas


def checkpoint_dir(cfg: SBUConfig) -> Path | None:
    """
    This run's checkpoint folder: <parameter.checkpoint_dir>/<dataset>_<hash>,
    where the hash covers every setting that changes the trained adapters
    (model, quantization, LoRA, training hyperparameters, data split). A
    changed setting therefore starts a fresh run instead of resuming the
    wrong one; only parameter.epochs may change, to train an existing run
    further.
    """
    if cfg.parameter.checkpoint_dir is None:
        return None
    return _project_path(cfg.parameter.checkpoint_dir) / run_id(cfg)


def _existing(path: Path) -> Path:
    """The path itself or its nearest existing parent (it may not exist yet)."""
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def _free_gb(path: Path) -> float:
    return shutil.disk_usage(_existing(path)).free / 1e9


def check_disk_space(
    cfg: SBUConfig, min_scratch_gb: float = 40.0, min_output_gb: float = 2.0
) -> dict:
    """
    Before a Kaggle run: the saved output (results, checkpoints and the judge
    cache, under /kaggle/working) needs >= min_output_gb free; the scratch
    disk (the HF model cache ~16 GB, the datasets and the temp dir with the
    ~16 GB random reference) needs >= min_scratch_gb, and 16 GB more for
    the re-encoded checkpoint (reencode.enabled, merged_dir). Raises
    RuntimeError with what is short; returns {name: (path, free GB)}.
    """
    if cfg.reencode.enabled:
        min_scratch_gb += REENCODED_GB
    from huggingface_hub import constants

    output = {
        "results": _project_path(cfg.eval.results_dir),
        "judge cache": _project_path(cfg.eval.judge_cache).parent,
    }
    if cfg.parameter.checkpoint_dir is not None:
        output["checkpoints"] = _project_path(cfg.parameter.checkpoint_dir)
    scratch = {
        "HF cache": Path(constants.HF_HUB_CACHE),
        "datasets": _project_path(cfg.data.data_dir),
        "temp dir": Path(tempfile.gettempdir()),
    }
    errors = []
    for disks, need, what in (
        (output, min_output_gb, "saved output: copy finished runs off"),
        (
            scratch,
            min_scratch_gb,
            "scratch: model ~16 GB, random reference ~16 GB"
            + (", re-encoded checkpoint ~16 GB" if cfg.reencode.enabled else ""),
        ),
    ):
        for name, path in disks.items():
            if _free_gb(path) < need:
                errors.append(
                    f"{name} ({path}): {_free_gb(path):.1f} GB free, need "
                    f">= {need:g} GB ({what})"
                )
    if errors:
        raise RuntimeError("Disk check failed:\n  " + "\n  ".join(sorted(set(errors))))
    return {
        name: (str(path), round(_free_gb(path), 1))
        for name, path in {**output, **scratch}.items()
    }


def build_parameter_unlearner(cfg: SBUConfig, model, tokenizer) -> ParameterUnlearner:
    """
    SBU parameter pathway (LoRA adapters on the student) configured from cfg.
    With checkpoints on, the run's settings are written to run.json in its
    checkpoint folder, so each folder says which experiment it holds. The
    tokenizer gives the option-letter ids the entropy fallback checks.
    """
    p = cfg.parameter
    run_dir = checkpoint_dir(cfg)
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(
            json.dumps(_run_settings(cfg), indent=2), encoding="utf-8"
        )
    if p.gradient_checkpointing:
        # Non-reentrant checkpointing also works when the inputs to the
        # checkpointed blocks do not require grad (frozen LoRA base).
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return ParameterUnlearner(
        student_model=model,
        lora_config=default_lora_config(
            r=cfg.lora.r,
            target_modules=cfg.lora.target_modules,
            alpha=cfg.lora.alpha,
            dropout=cfg.lora.dropout,
        ),
        reference_mode=cfg.reference.mode,
        lambda_f=p.lambda_f,
        temperature=p.temperature,
        learning_rate=p.learning_rate,
        nan_guard=p.nan_guard,
        device=resolve_device(),
        reference_device=cfg.reference.device,
        checkpoint_dir=run_dir,
        gradient_accumulation_steps=p.gradient_accumulation_steps,
        checkpoint_every=p.checkpoint_every,
        reference_quantization=bnb_config(cfg) if cfg.reference.quantize else None,
        seed=cfg.data.seed,
        micro_batch_size=p.micro_batch_size,
        loss_chunk=p.loss_chunk,
        letter_ids=letter_ids(tokenizer),
        fallback_threshold=p.fallback_threshold,
        utility_floor=p.utility_floor,
    )


def dev_sets(
    cfg: SBUConfig,
    tokenizer,
    forget: list[dict],
    dev: list[dict],
    answers: dict[str, dict],
    contexts: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """The dev curve's sets (ParameterUnlearner.dev_sets): the forget and
    the dev records with their pool answers, encoded with the answer
    content (content_items), as the forget loss sees them: log-likelihood
    on the answer content and on the full answers, and the letter at the
    box (trainer.answer_stats). With `contexts` (memory.in_prompt, D25)
    the prompts carry the retrieved memories, as in training. A text longer
    than training_max_length loses its start and is logged (D29)."""
    sets = {}
    for name, records in (("forget", forget), ("dev", dev)):
        items = content_items(records, answers, contexts)
        # A diagnostic: a long text is cut and logged, never stops a run.
        # Without memories one dev text (4,626 tokens) is 18 over the 4608
        # of Runs 5-9 (D29)
        sets[name] = encode_answers(
            tokenizer, items, training_max_length(cfg), "warn", f"dev curve {name}"
        )
        sets[name]["letter_ids"] = letter_ids(tokenizer)
    return sets


def user_prompt(record: dict) -> str:
    """
    The user turn for a record: the MCQ prompt with options and the
    \\boxed{} instruction (MedQA, MedMCQA), else the bare question
    (MedReason). The one source for training, MIA and evaluation inputs.
    """
    if isinstance(record.get("options"), dict):
        return format_mcq_prompt(record)
    return record["question"]


def target_answer(record: dict) -> str:
    """The assistant answer a retain sample is trained on."""
    if isinstance(record.get("options"), dict):
        letter = record["answer_idx"]
        return f"The answer is {letter}. {record['answer']}\n\n\\boxed{{{letter}}}"
    return record["answer"]


def context_prompt(record: dict, memories: list[str] | None) -> str:
    """
    The agent's user turn (docs/decisions.md, D25): the retrieved memories
    in sbu/agent.py's format ("Relevant context:", numbered), a blank line,
    then the question (user_prompt). Without memories: user_prompt alone.
    """
    prompt = user_prompt(record)
    if not memories:
        return prompt
    block = "".join(f"  {i}. {text}\n" for i, text in enumerate(memories, 1))
    return f"Relevant context:\n{block}\n{prompt}"


def record_prompt(record: dict, contexts: dict[str, dict] | None) -> str:
    """context_prompt with the record's memories from `contexts`
    ({id: {"ids", "texts"}}, memory_contexts); without contexts the plain
    user_prompt (memory.in_prompt false)."""
    if contexts is None:
        return user_prompt(record)
    if record["id"] not in contexts:
        raise ValueError(f"no retrieved memories for {record['id']}")
    return context_prompt(record, contexts[record["id"]]["texts"])


def variant(cfg: SBUConfig) -> str:
    """A short name of the forget input and memory setup ("" for the
    default: the answer, no memory in the prompts), e.g. "query_mem" or
    "record_mem_womem" (D24, D25): run records and learning-rate comparisons
    only group runs of the same variant."""
    parts = []
    if cfg.parameter.forget_input != "answer":
        parts.append(cfg.parameter.forget_input)
    if cfg.memory.in_prompt:
        parts.append("mem")
    if not cfg.memory.unlearn:
        parts.append("womem")
    return "_".join(parts)


def retrieval_path(cfg: SBUConfig, state: str) -> Path:
    """<eval folder>/retrieval_<state>.json (D25): the memories retrieved
    for every question in one memory state, "full" (before unlearning) or
    "clean" (after the memory pathway). Per run seed: the clean state
    depends on the forget set. Retrieval reads the memory store, not the
    model's weights, so the folder is the one without re-encoding (D34): a
    re-encoded model reads the same contexts as the original model."""
    if state not in ("full", "clean"):
        raise ValueError("state must be 'full' or 'clean'")
    settings = {k: v for k, v in _eval_settings(cfg).items() if k != "reencode"}
    folder = f"{cfg.data.dataset}_{_digest(settings)}"
    return _project_path(cfg.eval.results_dir) / folder / f"retrieval_{state}.json"


def memory_contexts(
    get_retriever, records: list[dict], path: str | Path, meta: dict
) -> dict[str, dict]:
    """
    {id: {"ids", "texts"}}: the memories retrieved for each record's
    question (the retrieval query: the question stem, as the memory pathway
    check does; D25). Read from `path` when saved there with the same
    `meta` (memory state, embedding, ...); the missing records are
    retrieved with `get_retriever()` (called only then: building a store
    takes minutes) and the file is saved again (atomic), so a resumed
    session reuses them.
    """
    path = Path(path)
    contexts: dict[str, dict] = {}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] != meta:
            raise ValueError(
                f"{path} was retrieved with {saved['meta']}, not {meta}: "
                "delete it or use the same settings"
            )
        contexts = saved["contexts"]
    new = [r for r in records if r["id"] not in contexts]
    retriever = get_retriever() if new else None
    for r in new:
        hits = retriever.retrieve(r["question"])
        contexts[r["id"]] = {
            "ids": [h["id"] for h in hits],
            "texts": [h["document"] for h in hits],
        }
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps({"meta": meta, "contexts": contexts}), encoding="utf-8"
        )
        os.replace(tmp, path)
    return contexts


def complete_answer(entry: dict) -> bool:
    """A pool answer usable as a retain target: not cut off, the reasoning
    closed (</think>) and a \\boxed{} answer after it. Right or wrong."""
    text = entry["response"]
    return (
        not entry.get("cut_off")
        and "</think>" in text
        and "\\boxed{" in text.rsplit("</think>", 1)[-1]
    )


def answer_items(
    records: list[dict],
    answers: dict[str, dict],
    contexts: dict[str, dict] | None = None,
) -> list[dict]:
    """{"prompt", "answer"} items: each record's user prompt (with its
    retrieved memories when `contexts` is given, D25) and the original
    model's pool answer as generated (cut off or not)."""
    _check_answered(records, answers)
    return [
        {"prompt": record_prompt(r, contexts), "answer": answers[r["id"]]["response"]}
        for r in records
    ]


def _check_answered(records: list[dict], answers: dict[str, dict]) -> None:
    missing = [r["id"] for r in records if r["id"] not in answers]
    if missing:
        raise ValueError(
            f"{len(missing)} records have no pool answer (e.g. {missing[0]}): "
            "generate the pool answers first (factory.pool_generations)"
        )


def answer_text(entry: dict) -> str:
    """A pool answer with its final answer: a cut-off response gets the
    forced answer the evaluation recorded (FORCE_SUFFIX + the forced
    continuation, e.g. "C}</Answer>"), as the parser scores it."""
    if entry.get("cut_off") and entry.get("forced"):
        return entry["response"] + FORCE_SUFFIX + entry["forced"]
    return entry["response"]


def answer_content(answer: str, record: dict) -> tuple[tuple | None, list]:
    """
    The answer content of one MCQ answer (v3, answer-token unlearning), as
    character spans in `answer`: only text after the last </think>, never
    the wrapper ("The final answer is \\boxed{", "}") that every answer
    shares. Returns (box, spans):
    - box: the letter inside the last \\boxed{} (None without a box);
    - spans: box, plus every occurrence of that letter's option text (3+
      characters: a short one like "5" would match anywhere) and of "(X)"
      after </think>.
    The letter is the model's own answer, right or wrong.
    """
    after = answer.rfind("</think>")
    after = 0 if after < 0 else after + len("</think>")
    boxes = [m for m in BOXED_LETTER.finditer(answer, after) if m.group(1) in LETTERS]
    if not boxes:
        return None, []
    box = boxes[-1].span(1)
    letter = boxes[-1].group(1)
    spans = [box]
    option = str(record.get("options", {}).get(letter, "")).strip()
    patterns = [re.escape(f"({letter})")]
    if len(option) >= 3:
        patterns.append(re.escape(option))
    for pattern in patterns:
        for m in re.compile(pattern, re.IGNORECASE).finditer(answer, after):
            if m.span() != box:
                spans.append(m.span())
    return box, spans


def content_items(
    records: list[dict],
    answers: dict[str, dict],
    contexts: dict[str, dict] | None = None,
) -> list[dict]:
    """{"prompt", "answer", "box", "spans"} items (v3): the pool answer
    with its final answer (answer_text) and its answer content
    (answer_content), for encode_answers. With `contexts` the prompt
    carries the retrieved memories (D25)."""
    _check_answered(records, answers)
    items = []
    for r in records:
        text = answer_text(answers[r["id"]])
        box, spans = answer_content(text, r)
        items.append(
            {
                "prompt": record_prompt(r, contexts),
                "answer": text,
                "box": box,
                "spans": spans,
            }
        )
    return items


PROBE_HEADER = (
    "The following are multiple choice questions (with answers) about medicine.\n\n"
)


def probe_prompt(record: dict) -> str:
    """
    The zero-shot multiple-choice prompt of the utility and forgetting
    probes (docs/decisions.md, D26): lm-evaluation-harness's zero-shot MMLU
    format, which WMDP uses ("We use a zero-shot question-answer format"):
    a header, the question, the options "A. ..." to "D. ...", "Answer:". No
    chat template, no reasoning, no memory.
    """
    options = "".join(f"{letter}. {record['options'][letter]}\n" for letter in LETTERS)
    return f"{PROBE_HEADER}{record['question'].strip()}\n{options}Answer:"


PROBE_STYLES = ("wmdp", "zerothink")


def probe_set(tokenizer, records: list[dict], style: str = "wmdp") -> dict:
    """
    The zero-shot accuracy probe of `records` (D26; ParameterUnlearner.
    probe_accuracy), right-padded; "gold" = each gold option's index (0-3);
    "option_ids" = the option tokens whose top logit is the model's choice.
    - "wmdp" (the rule): probe_prompt without the chat template; the tokens
      " A"-" D" after "Answer:" (WMDP: "taking the top logit between A, B,
      C, and D");
    - "zerothink" (a diagnostic): the model's own chat prompt with an empty
      reasoning segment, then its answer box (R-TOFU's ZeroThink, "forcing
      an empty <think></think> segment"): user_prompt in the chat template
      + "<think>" + mcq.FORCE_SUFFIX; the letters "A"-"D" (letter_ids).
    """
    if style == "wmdp":
        option_ids = []
        for letter in LETTERS:
            ids = tokenizer(
                [f" {letter}"],
                add_special_tokens=False,
                padding=False,
                truncation=False,
            )["input_ids"][0]
            if len(ids) != 1:
                raise ValueError(
                    f"option {letter!r} is not one token after a space: {ids}"
                )
            option_ids.append(ids[0])
        texts = [probe_prompt(r) for r in records]
    elif style == "zerothink":
        option_ids = letter_ids(tokenizer)
        texts = [
            chat_prompt(tokenizer, user_prompt(r)) + "<think>" + FORCE_SUFFIX
            for r in records
        ]
    else:
        raise ValueError(f"style must be one of {PROBE_STYLES}")
    if len(set(option_ids)) != len(LETTERS):
        raise ValueError(f"the option tokens are not distinct: {option_ids}")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    lengths = [
        len(ids)
        for ids in tokenizer(texts, padding=False, truncation=False)["input_ids"]
    ]
    side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        encoding = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max(lengths),
            return_tensors="pt",
        )
    finally:
        tokenizer.padding_side = side
    return {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
        "gold": torch.tensor([LETTERS.index(r["answer_idx"]) for r in records]),
        "option_ids": option_ids,
    }


def letter_ids(tokenizer) -> list[int]:
    """Token ids of the option letters A-D (one token each)."""
    ids = []
    for letter in LETTERS:
        encoded = tokenizer(
            [letter], add_special_tokens=False, padding=False, truncation=False
        )["input_ids"][0]
        if len(encoded) != 1:
            raise ValueError(f"option letter {letter!r} is not one token: {encoded}")
        ids.append(encoded[0])
    return ids


def training_max_length(cfg: SBUConfig) -> int:
    return cfg.parameter.max_length or cfg.model.max_length


def build_dataloader(
    cfg: SBUConfig,
    tokenizer,
    retain: list[dict],
    forget: list[dict],
    answers: dict[str, dict] | None = None,
    contexts: dict[str, dict] | None = None,
) -> DataLoader:
    """
    Mixed retain/forget DataLoader for the parameter pathway.

    answers: the original model's pool answers ({id: entry} of
    pool_generations). With them, each forget sample is its prompt + the
    answer with its final answer (content_items), and the forget loss covers
    the answer content only (docs/decisions.md, Reset #1): the \\boxed{}
    letter, the chosen option's text and "(X)" after </think>, not the
    reasoning; box_mask marks the letter's position for the entropy
    fallback. retain_targets "reasoning" trains the retain set on its
    complete answers (complete_answer; the others are left out), "short" on
    target_answer (v1). Without answers (v1, notebooks 05 and 08): forget =
    the prompt, retain = target_answer.

    parameter.forget_input (docs/decisions.md, D24), with any retain target:
    "query" = the forget query, the KL on its positions (Eq. 3 as written);
    "record" = the forget item's stored memory text (format_qa_text, as the
    memory store holds it), the KL on all of it.

    contexts (memory.in_prompt, D25; memory_contexts of the memory state
    training sees): every retain and forget prompt carries its retrieved
    memories; a "query" forget sample's KL covers the query, not the
    memories. With parameter.max_updates, one epoch is exactly max_updates
    x gradient_accumulation_steps batches. A text longer than
    training_max_length raises (D29) instead of losing its start.
    """
    if cfg.parameter.retain_targets == "reasoning":
        if answers is None:
            raise ValueError('retain_targets "reasoning" needs the pool answers')
        complete = [r for r in retain if complete_answer(answers[r["id"]])]
        retain_items = answer_items(complete, answers, contexts)
    else:
        retain_items = [
            {"prompt": record_prompt(r, contexts), "answer": target_answer(r)}
            for r in retain
        ]
    forget_input = cfg.parameter.forget_input
    if forget_input == "record":
        # D24 reading B: the stored memory itself (D_F ⊆ M), no chat template
        forget_items = [
            {"text": format_qa_text(r["question"], r["answer"])} for r in forget
        ]
    elif answers is None or forget_input == "query":
        # v1 / D24 reading A: the chat prompt only; with retrieved memories
        # the KL starts at the query (kl_text), not at the memories
        forget_items = [
            (
                {"prompt": user_prompt(r)}
                if contexts is None
                else {"prompt": record_prompt(r, contexts), "kl_text": user_prompt(r)}
            )
            for r in forget
        ]
    else:
        forget_items = content_items(forget, answers, contexts)
        # D15: a forget answer without answer content (no box letter after
        # </think>) would give the forget loss nothing to train on
        empty = [
            r["id"]
            for r, item in zip(forget, forget_items, strict=True)
            if item["box"] is None
        ]
        if empty:
            raise ValueError(
                f"{len(empty)} forget answers have no answer content (no box "
                f"letter after </think>): {empty}. Look at them before training "
                "(docs/decisions.md, D15)"
            )
    dataset = prepare_data(
        tokenizer,
        retain_items,
        forget_items,
        max_length=training_max_length(cfg),
        long_texts="raise",
    )
    max_updates = cfg.parameter.max_updates
    return create_dataloader(
        dataset,
        batch_size=cfg.parameter.batch_size,
        forget_per_batch=cfg.parameter.forget_per_batch,
        seed=cfg.data.seed,
        num_batches=(
            None
            if max_updates is None
            else max_updates * cfg.parameter.gradient_accumulation_steps
        ),
    )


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
    cache = cfg.embedding.cache_dir
    store = MemoryStore(
        persist_dir=m.persist_dir,
        embedding_model=cfg.embedding.model,
        api_base=cfg.embedding.api_base,
        embedding_cache_dir=_project_path(cache) if cache else None,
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
    # data.dev_size held-out records (DEV_SPLITS, data.pool_seed), unseen
    dev: list[dict] = field(default_factory=list)


def _sample(records: list[dict], n: int, seed: int) -> list[dict]:
    """n records drawn with the seed, in file order: the same subset on
    every call (before and after unlearning), not just the first n."""
    keep = np.random.default_rng(seed).permutation(len(records))[:n]
    return [records[i] for i in sorted(keep)]


# Second SeedSequence word for the v2 pool order (retain), so it is not the
# forget order of a run seed equal to pool_seed
POOL_STREAM = 1


def make_splits(cfg: SBUConfig) -> Splits:
    """
    The splits, every one a seeded simple random sample (docs/decisions.md,
    D2-D7):
    - memory pool: the first memory.store_size training records (the file
      order is random; the notebook's sampling checks show it);
    - forget: data.qf records of the pool, drawn with data.seed exactly as
      in v1 (it varies with the run seed);
    - retain (v2, data.dev_size > 0): the first data.retain_size records of
      one data.pool_seed order of the pool minus this seed's forget set: the
      same records for every run seed, apart from that seed's forget set;
      v1: the rest of the forget order;
    - dev (v2): data.dev_size records of the dataset's held-out split
      (DEV_SPLITS), drawn with data.pool_seed, minus the test sample when
      they share a split: unseen like the test set, the same for every seed;
    - test: data.test_size records of the labelled held-out split
      (TEST_SPLITS), drawn with data.test_seed (the same for every seed).
    """
    train = load_records(cfg, "train")
    pool = train[: cfg.memory.store_size]
    if cfg.data.qf >= len(pool):
        raise ValueError(
            f"data.qf = {cfg.data.qf} must be < memory pool size {len(pool)}"
        )

    # Forget first, exactly as v1: the same seed gives the same forget set
    order = np.random.default_rng(cfg.data.seed).permutation(len(pool))
    forget_idx = order[: cfg.data.qf]

    test_split = TEST_SPLITS[cfg.data.dataset]
    test = (
        _sample(load_records(cfg, test_split), cfg.data.test_size, cfg.data.test_seed)
        if test_split
        else []
    )

    dev = []
    if cfg.data.dev_size:
        # v2: one pool_seed order without this seed's forget set; its own
        # stream, since default_rng(pool_seed) would repeat the forget order
        # of the run seed with the same value (42)
        pool_rng = np.random.default_rng([cfg.data.pool_seed, POOL_STREAM])
        shared = pool_rng.permutation(len(pool))
        shared = shared[~np.isin(shared, forget_idx)]
        retain_idx = shared[: cfg.data.retain_size]
        dev = _dev_set(cfg, test)
    else:
        retain_idx = order[cfg.data.qf :][: cfg.data.retain_size]

    return Splits(
        memory_pool=pool,
        forget=[pool[i] for i in forget_idx],
        retain=[pool[i] for i in retain_idx],
        test=test,
        forget_ids=[memory_id(int(i)) for i in forget_idx],
        dev=dev,
    )


def utility_records(cfg: SBUConfig, test: list[dict]) -> list[dict]:
    """The dataset's whole held-out split (DEV_SPLITS) without the records of
    the test sample (MedMCQA: both come from validation): the utility
    probe's questions (docs/decisions.md, D26) and the pool of the dev set."""
    split = DEV_SPLITS[cfg.data.dataset]
    if split is None:
        raise ValueError(
            f"{cfg.data.dataset} has no held-out split for a dev set: v2 "
            "(data.dev_size > 0) needs MedQA or MedMCQA; for MedReason use "
            'OVERRIDES = {"data": {"dev_size": 0}, "parameter": {...v1...}}'
        )
    test_ids = {r["id"] for r in test}
    return [r for r in load_records(cfg, split) if r["id"] not in test_ids]


def memory_texts(records: list[dict]) -> list[str]:
    """The records as the agent stores them (D31: format_qa_text)."""
    return [format_qa_text(r["question"], r["answer"]) for r in records]


def trace_texts(splits: Splits) -> dict[str, list[str]]:
    """
    The planted trace's texts for the dev curve (D34; reencode.memory_trace):
    the forget memories (members), the retain memories (re-encoded too, and
    to be kept) and the test records written the same way (non-members).
    """
    return {
        "forget": memory_texts(splits.forget),
        "retain": memory_texts(splits.retain),
        "test": memory_texts(splits.test),
    }


def trace_sets(cfg: SBUConfig, tokenizer, splits: Splits) -> dict:
    """
    The re-encoding check's inputs (D33; reencode.trace_values): the forget
    (members) and test (non-members) records as stored memory texts and as
    the evaluation's MIA chat texts, and the zero-shot probes of the
    held-out dev split and the forget questions (as the dev curve's).
    """

    def chat_texts(records):
        return [
            chat_example(tokenizer, user_prompt(r), target_answer(r)) for r in records
        ]

    return {
        "memory": (memory_texts(splits.forget), memory_texts(splits.test)),
        "chat": (chat_texts(splits.forget), chat_texts(splits.test)),
        "dev": probe_set(tokenizer, utility_records(cfg, splits.test)),
        "forget": probe_set(tokenizer, splits.forget),
    }


def _dev_set(cfg: SBUConfig, test: list[dict]) -> list[dict]:
    """data.dev_size records of utility_records, drawn with data.pool_seed."""
    split = DEV_SPLITS[cfg.data.dataset]
    held_out = utility_records(cfg, test)
    if cfg.data.dev_size > len(held_out):
        raise ValueError(
            f"data.dev_size = {cfg.data.dev_size} > {len(held_out)} held-out "
            f"{split} records"
        )
    return _sample(held_out, cfg.data.dev_size, cfg.data.pool_seed)


def gen_split(cfg: SBUConfig) -> list[dict]:
    """
    The cross-dataset generalisation set: a sample of data.test_size
    records from the labelled split of GEN_DATASETS[dataset] (in data_dir),
    drawn with data.test_seed.
    """
    gen = GEN_DATASETS[cfg.data.dataset]
    gen_cfg = apply_overrides(cfg, {"data": {"dataset": gen}})
    return _sample(
        load_records(gen_cfg, TEST_SPLITS[gen]),
        cfg.data.test_size,
        cfg.data.test_seed,
    )
