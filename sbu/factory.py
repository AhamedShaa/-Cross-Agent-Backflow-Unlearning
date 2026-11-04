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
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sbu.config import SBUConfig, apply_overrides
from sbu.eval.judge import GENERATION_VERSION
from sbu.eval.mcq import format_mcq_prompt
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
from sbu.parameter.lora_utils import default_lora_config
from sbu.parameter.trainer import ParameterUnlearner

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Labelled held-out split per dataset (MedMCQA's test split has no labels;
# MedReason ships only a train split).
TEST_SPLITS = {"medqa": "test", "medmcqa": "validation", "medreason": None}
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


def load_model_and_tokenizer(cfg: SBUConfig, gpu: int = 0):
    """Load the pretrained student model and its tokenizer from the config
    (a 4-bit student without device_map goes on GPU `gpu`)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
        cfg.model.name,
        dtype=student_dtype(cfg),
        device_map=device_map,
        quantization_config=quantization_config,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if device_map is None:
        model.to(resolve_device())
    return model, tokenizer


def _run_settings(cfg: SBUConfig) -> dict:
    """Every setting that changes the trained adapters (not epochs)."""
    parameter = asdict(cfg.parameter)
    for key in (
        "epochs",
        "checkpoint_dir",
        "checkpoint_every",
        "gradient_checkpointing",
    ):
        del parameter[key]
    return {
        "model": cfg.model.name,
        "max_length": cfg.model.max_length,
        "quantization": asdict(cfg.quantization),
        "lora": asdict(cfg.lora),
        "parameter": parameter,
        "reference": cfg.reference.mode,
        "dataset": cfg.data.dataset,
        "qf": cfg.data.qf,
        "retain_size": cfg.data.retain_size,
        "seed": cfg.data.seed,
        "store_size": cfg.memory.store_size,  # the pool forget/retain come from
    }


def _digest(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[
        :10
    ]


def _project_path(path: str) -> Path:
    """Relative paths resolve against the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _eval_settings(cfg: SBUConfig) -> dict:
    """Every setting that changes what the ORIGINAL model is evaluated on."""
    return {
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
    }


def results_dir(cfg: SBUConfig, stage: str) -> Path:
    """
    Where a stage's evaluation results go (no I/O):

        <eval.results_dir>/<dataset>_<eval hash>/original
        <eval.results_dir>/<dataset>_<eval hash>/sbu_<training run>_e<epochs>

    The eval hash covers the model and every setting that changes the
    evaluation, so new training settings reuse the Original evaluation and
    changed eval settings never mix with old generations. The training run
    is the same id as the checkpoint folder; epochs are part of the name
    because more epochs give a different model.
    """
    if stage not in ("original", "sbu"):
        raise ValueError("stage must be 'original' or 'sbu'")
    folder = _project_path(cfg.eval.results_dir) / (
        f"{cfg.data.dataset}_{_digest(_eval_settings(cfg))}"
    )
    if stage == "original":
        return folder / "original"
    run = f"{cfg.data.dataset}_{_digest(_run_settings(cfg))}"
    return folder / f"sbu_{run}_e{cfg.parameter.epochs}"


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
        if k not in ("seed", "qf", "store_size")
    }
    folder = f"{cfg.data.dataset}_{_digest(settings)}"
    return (
        _project_path(cfg.eval.results_dir)
        / "shared"
        / folder
        / f"{split}_generations.jsonl"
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
    root = _project_path(cfg.parameter.checkpoint_dir)
    return root / f"{cfg.data.dataset}_{_digest(_run_settings(cfg))}"


def _existing(path: Path) -> Path:
    """The path itself or its nearest existing parent (it may not exist yet)."""
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def _device(path: Path) -> int:
    """The filesystem a path lives on."""
    return os.stat(_existing(path)).st_dev


def _free_gb(path: Path) -> float:
    return shutil.disk_usage(_existing(path)).free / 1e9


def check_disk_space(
    cfg: SBUConfig,
    min_container_gb: float = 60.0,
    min_volume_gb: float = 2.0,
    separate_volume: bool = True,
) -> dict:
    """
    Before a run on a machine with a separate results volume (Vast.ai):
    results, checkpoints and the judge cache must be on the volume (the
    filesystem of eval.results_dir) with >= min_volume_gb free; the HF model
    cache, the datasets and the temp dir (the ~16 GB random reference) must
    NOT be on it and need >= min_container_gb free. With separate_volume=False
    (Kaggle: one disk, saved output in /kaggle/working, scratch elsewhere)
    only the free space is checked. Raises RuntimeError with the fix; returns
    {name: (path, free GB)} for printing.
    """
    from huggingface_hub import constants

    volume = {
        "results": _project_path(cfg.eval.results_dir),
        "judge cache": _project_path(cfg.eval.judge_cache).parent,
    }
    if cfg.parameter.checkpoint_dir is not None:
        volume["checkpoints"] = _project_path(cfg.parameter.checkpoint_dir)
    container = {
        "HF cache": Path(constants.HF_HUB_CACHE),
        "datasets": _project_path(cfg.data.data_dir),
        "temp dir": Path(tempfile.gettempdir()),
    }
    volume_device = _device(volume["results"])
    errors = []
    for name, path in volume.items():
        if separate_volume and _device(path) != volume_device:
            errors.append(f"{name} ({path}) is not on the results volume")
        elif _free_gb(path) < min_volume_gb:
            errors.append(
                f"volume ({path}): {_free_gb(path):.1f} GB free, need "
                f">= {min_volume_gb:g} GB: copy finished runs off and delete them"
            )
    for name, path in container.items():
        if separate_volume and _device(path) == volume_device:
            fix = {
                "HF cache": "set HF_HOME=/root/.cache/huggingface",
                "datasets": "clone the repo outside the volume (e.g. /root)",
                "temp dir": "set TMPDIR=/tmp",
            }[name]
            errors.append(f"{name} ({path}) is on the results volume: {fix}")
        elif _free_gb(path) < min_container_gb:
            errors.append(
                f"container disk ({name}, {path}): {_free_gb(path):.1f} GB free, "
                f"need >= {min_container_gb:g} GB (model ~16 GB, random "
                "reference temp ~16 GB, datasets)"
            )
    if errors:
        raise RuntimeError("Disk check failed:\n  " + "\n  ".join(sorted(set(errors))))
    return {
        name: (str(path), round(_free_gb(path), 1))
        for name, path in {**volume, **container}.items()
    }


def build_parameter_unlearner(cfg: SBUConfig, model) -> ParameterUnlearner:
    """
    SBU parameter pathway (LoRA adapters on the student) configured from cfg.
    With checkpoints on, the run's settings are written to run.json in its
    checkpoint folder, so each folder says which experiment it holds.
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
        entropy_fallback=p.entropy_fallback,
        device=resolve_device(),
        reference_device=cfg.reference.device,
        checkpoint_dir=run_dir,
        gradient_accumulation_steps=p.gradient_accumulation_steps,
        checkpoint_every=p.checkpoint_every,
        reference_quantization=bnb_config(cfg) if cfg.reference.quantize else None,
        seed=cfg.data.seed,
    )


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


def build_dataloader(
    cfg: SBUConfig, tokenizer, retain: list[dict], forget: list[dict]
) -> DataLoader:
    """Mixed retain/forget DataLoader for the parameter pathway."""
    dataset = prepare_data(
        tokenizer,
        [{"prompt": user_prompt(r), "answer": target_answer(r)} for r in retain],
        [{"prompt": user_prompt(r)} for r in forget],
        max_length=cfg.model.max_length,
    )
    return create_dataloader(
        dataset,
        batch_size=cfg.parameter.batch_size,
        forget_per_batch=cfg.parameter.forget_per_batch,
        seed=cfg.data.seed,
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


def _sample(records: list[dict], n: int, seed: int) -> list[dict]:
    """n records drawn with the seed, in file order: the same subset on
    every call (before and after unlearning), not just the first n."""
    keep = np.random.default_rng(seed).permutation(len(records))[:n]
    return [records[i] for i in sorted(keep)]


def make_splits(cfg: SBUConfig) -> Splits:
    """
    Forget/retain splits drawn from the memory pool (the first
    memory.store_size training records), so every forget record has a
    memory ID. The test split is a sample of data.test_size records from
    the dataset's labelled held-out split, drawn with data.test_seed (the
    same for every run seed).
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
    test = (
        _sample(load_records(cfg, test_split), cfg.data.test_size, cfg.data.test_seed)
        if test_split
        else []
    )

    return Splits(
        memory_pool=pool,
        forget=[pool[i] for i in forget_idx],
        retain=[pool[i] for i in retain_idx],
        test=test,
        forget_ids=[memory_id(int(i)) for i in forget_idx],
    )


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
