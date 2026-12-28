"""
Re-encoding the stored memories into the model (docs/decisions.md, D33)
=======================================================================

Our construction, not the paper's experiment: before unlearning, a separate
LoRA adapter is trained on the agent's stored memory texts
("Question: ...\\nAnswer: ..."), with the loss on the answer tokens only
(TOFU §3.1), TOFU's schedule and QLoRA's adapter recipe (the `reencode`
config section). The adapter is then merged into the base checkpoint, tensor
by tensor, and the merged checkpoint is loaded in 4-bit like every student.

The check measures whether the forget memories now leave a trace: a
membership test on the memory texts (the loss on their answer tokens) and
the zero-shot accuracies, for the base model, the 4-bit base with the
adapter, and the merged model (trace_values, check_table, verdict).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sbu.eval.mia import compute_mia, per_sample_loss

from .lora_utils import default_lora_config
from .trainer import attention_kernels, decoder_and_head, probe_accuracy

ANSWER_MARKER = "\nAnswer:"  # data.format_qa_text: the answer follows it
HISTORY = "history.json"  # written last: its presence marks a finished adapter
MERGED = "merged.json"  # written last: its presence marks a finished merge
# The checkpoint files a merge reads or copies (transformers' names)
SHARDS = "model*.safetensors"
COPIED = ("config.json", "generation_config.json", "model.safetensors.index.json")
PEFT_PREFIX = "base_model.model."  # peft's prefix of the adapter's tensor names
# The paper's "Origin" MIA AUC (Table 2, MedQA, QF = 100): the bar for a trace
PAPER_ORIGIN_MIA_AUC = 0.637
MODELS = ("base", "adapter", "merged")  # the check's rows, in order


def answer_labels(tokenizer, text: str) -> dict:
    """
    A stored memory text's token ids and labels: the token id where the
    token overlaps the answer (the text after "\\nAnswer:"), else -100. The
    text is tokenized as reading B's forget input is (no chat template).
    """
    start = text.rfind(ANSWER_MARKER)
    if start < 0:
        raise ValueError(
            f"not a stored memory text (no {ANSWER_MARKER!r}): {text[:80]!r}"
        )
    start += len(ANSWER_MARKER)
    encoding = tokenizer(text, return_offsets_mapping=True)
    ids = encoding["input_ids"]
    labels = [
        token if end > start else -100
        for token, (_, end) in zip(ids, encoding["offset_mapping"], strict=True)
    ]
    if labels[0] != -100 or all(label == -100 for label in labels):
        raise ValueError(f"no answer tokens after the question: {text[:80]!r}")
    return {"input_ids": ids, "labels": labels}


def text_losses(model, items: list[dict], pad_id: int, device) -> torch.Tensor:
    """
    The mean cross-entropy on each item's answer tokens (answer_labels):
    one forward pass over the right-padded batch, the lm_head only at the
    positions that predict an answer token (logits at t predict t + 1).
    """
    body, head = decoder_and_head(model)
    width = max(len(item["input_ids"]) for item in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), width), dtype=torch.long)
    rows, cols, targets = [], [], []
    for row, item in enumerate(items):
        length = len(item["input_ids"])
        ids[row, :length] = torch.tensor(item["input_ids"])
        mask[row, :length] = 1
        for t, label in enumerate(item["labels"]):
            if label != -100:
                rows.append(row)
                cols.append(t - 1)
                targets.append(label)
    rows_t = torch.tensor(rows, device=device)
    hidden = body(
        input_ids=ids.to(device), attention_mask=mask.to(device)
    ).last_hidden_state
    logits = head(hidden[rows_t, torch.tensor(cols, device=device)]).float()
    nll = F.cross_entropy(
        logits, torch.tensor(targets, device=device), reduction="none"
    )
    sums = torch.zeros(len(items), device=device).index_add_(0, rows_t, nll)
    return sums / torch.bincount(rows_t, minlength=len(items))


@torch.no_grad()
def answer_losses(
    model, tokenizer, texts: list[str], batch_size: int = 8
) -> list[float]:
    """text_losses of stored memory texts, in batches (the membership test)."""
    device = next(model.parameters()).device
    items = [answer_labels(tokenizer, text) for text in texts]
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        with attention_kernels(device):
            for start in range(0, len(items), batch_size):
                batch = items[start : start + batch_size]
                losses += text_losses(model, batch, _pad_id(tokenizer), device).tolist()
    finally:
        model.train(was_training)
    return losses


def _pad_id(tokenizer) -> int:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer.pad_token_id


def trained(out_dir: str | Path) -> bool:
    """A finished adapter is in out_dir (its history is written last)."""
    return (Path(out_dir) / HISTORY).is_file()


def load_history(out_dir: str | Path) -> list[dict]:
    return json.loads((Path(out_dir) / HISTORY).read_text(encoding="utf-8"))["history"]


def updates_per_epoch(n_texts: int, settings) -> int:
    return math.ceil(
        n_texts / (settings.batch_size * settings.gradient_accumulation_steps)
    )


def train_adapter(
    model, tokenizer, texts: list[str], settings, target_modules, out_dir
):
    """
    Train the re-encoding adapter on `texts` (stored memory texts) and save
    it with its loss history to out_dir; an adapter already there is loaded
    instead. `model` is the 4-bit base (changed in place: peft adds the
    adapter). Returns (peft model in eval mode, history).

    TOFU's schedule (epochs, a linear warmup over the first epoch, an
    effective batch of batch_size x gradient_accumulation_steps texts) with
    QLoRA's recipe (AdamW, a constant rate after the warmup, gradient
    clipping, r / alpha / dropout, every target module, texts grouped by
    length within an update). The loss of an update is the mean over its
    texts of each text's mean answer-token cross-entropy.
    """
    from peft import PeftModel, get_peft_model

    out_dir = Path(out_dir)
    if trained(out_dir):
        history = load_history(out_dir)
        peft_model = PeftModel.from_pretrained(model, out_dir)
        peft_model.eval()
        print(f"Re-encoding adapter reused: {out_dir} ({len(history)} updates)")
        return peft_model, history

    device = next(model.parameters()).device
    items = [answer_labels(tokenizer, text) for text in texts]
    pad_id = _pad_id(tokenizer)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    torch.manual_seed(settings.seed)
    peft_model = get_peft_model(
        model,
        default_lora_config(
            r=settings.lora_r,
            target_modules=target_modules,
            alpha=settings.lora_alpha,
            dropout=settings.lora_dropout,
        ),
    )
    peft_model.train()
    params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    per_update = settings.batch_size * settings.gradient_accumulation_steps
    per_epoch = updates_per_epoch(len(items), settings)
    total = per_epoch * settings.epochs
    warmup = round(settings.warmup_epochs * per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda u: min(1.0, (u + 1) / warmup) if warmup else 1.0
    )
    print(
        f"Re-encoding: {len(items)} texts, {settings.epochs} epochs, {total} updates "
        f"of {per_update} texts, warmup {warmup} updates, lr {settings.learning_rate:g}"
    )
    rng = np.random.default_rng(settings.seed)
    history: list[dict] = []
    for epoch in range(1, settings.epochs + 1):
        order = rng.permutation(len(items))
        for start in range(0, len(order), per_update):
            chunk = sorted(
                order[start : start + per_update],
                key=lambda i: len(items[i]["input_ids"]),
            )
            update_loss = 0.0
            with attention_kernels(device):
                for m in range(0, len(chunk), settings.batch_size):
                    batch = [items[i] for i in chunk[m : m + settings.batch_size]]
                    loss = text_losses(peft_model, batch, pad_id, device).sum() / len(
                        chunk
                    )
                    loss.backward()
                    update_loss += float(loss.detach())
            norm = float(torch.nn.utils.clip_grad_norm_(params, settings.max_grad_norm))
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            history.append(
                {
                    "update": len(history) + 1,
                    "epoch": epoch,
                    "loss": update_loss,
                    "lr": lr,
                    "grad_norm": norm,
                }
            )
            if len(history) % 10 == 0 or len(history) == total:
                print(
                    f"Re-encode update {len(history)}/{total} (epoch {epoch}) | "
                    f"loss {update_loss:.4f} | lr {lr:.2e} | grad norm {norm:.3f}"
                )
    peft_model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(out_dir)
    record = {"settings": asdict(settings), "texts": len(items), "history": history}
    tmp = out_dir / (HISTORY + ".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(tmp, out_dir / HISTORY)
    print(f"Re-encoding adapter saved: {out_dir}")
    return peft_model, history


def _base_dir(base: str | Path) -> Path:
    """The base checkpoint's folder: a local folder, or the hub snapshot
    (already in the HF cache once the model was loaded)."""
    if Path(base).is_dir():
        return Path(base)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(base), allow_patterns=[*COPIED, SHARDS]))


def merge_into(base: str | Path, adapter_dir: str | Path, out_dir: str | Path) -> Path:
    """
    The base checkpoint with the adapter merged in, written to out_dir shard
    by shard (peak RAM ~ one shard): each adapted weight W becomes
    W + (alpha / r) * B @ A, computed in float32 and stored in W's dtype;
    every other tensor is copied. A finished merge of the same adapter (the
    SHA-256 of its config and weights files) in out_dir is reused; anything
    else there is replaced.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    out_dir, adapter_dir = Path(out_dir), Path(adapter_dir)
    weights = adapter_dir / "adapter_model.safetensors"
    digest = hashlib.sha256()
    for path in (adapter_dir / "adapter_config.json", weights):
        digest.update(path.read_bytes())
    digest = digest.hexdigest()
    marker = out_dir / MERGED
    if marker.is_file():
        if (
            json.loads(marker.read_text(encoding="utf-8")).get("adapter_sha256")
            == digest
        ):
            print(f"Re-encoded checkpoint reused: {out_dir}")
            return out_dir
    config = json.loads(
        (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    if config.get("use_rslora") or config.get("use_dora"):
        raise ValueError("merge_into supports plain LoRA only (no rsLoRA, no DoRA)")
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("merge_into needs one r and one alpha for every module")
    scale = config["lora_alpha"] / config["r"]
    lora = load_file(str(weights))
    pairs = {}  # base weight name -> (A, B)
    for name, tensor in lora.items():
        if not name.startswith(PEFT_PREFIX):
            raise ValueError(f"unexpected adapter tensor {name!r}")
        if name.endswith(".lora_A.weight"):
            module = name[len(PEFT_PREFIX) : -len(".lora_A.weight")]
            pairs[f"{module}.weight"] = (
                tensor,
                lora[name.replace(".lora_A.weight", ".lora_B.weight")],
            )

    base_dir = _base_dir(base)
    shards = sorted(base_dir.glob(SHARDS))
    if not shards:
        raise FileNotFoundError(f"no safetensors weights in {base_dir}")
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    merged = set()
    for shard in shards:
        tensors = {}
        with safe_open(str(shard), framework="pt") as f:
            metadata = f.metadata() or {"format": "pt"}
            for name in f.keys():
                tensor = f.get_tensor(name)
                if name in pairs:
                    a, b = pairs[name]
                    delta = scale * (b.float() @ a.float())
                    tensor = (tensor.float() + delta).to(tensor.dtype)
                    merged.add(name)
                tensors[name] = tensor
        save_file(tensors, str(out_dir / shard.name), metadata=metadata)
        del tensors
    missing = sorted(set(pairs) - merged)
    if missing:
        raise ValueError(f"adapter weights without a base tensor: {missing[:3]}")
    for name in COPIED:
        if (base_dir / name).is_file():
            shutil.copyfile(base_dir / name, out_dir / name)
    record = {
        "base": str(base),
        "adapter": str(adapter_dir),
        "adapter_sha256": digest,
        "scale": scale,
        "merged_tensors": len(merged),
    }
    marker.write_text(json.dumps(record, indent=2), encoding="utf-8")  # last
    print(
        f"Re-encoded checkpoint: {out_dir} ({len(merged)} weights merged, scale {scale:g})"
    )
    return out_dir


def memory_trace(
    model, tokenizer, texts: dict[str, list[str]], batch_size: int = 8
) -> dict:
    """
    The planted trace on the stored memory texts (D33's check; D34's dev
    curve): `texts` = {"forget": ..., "test": ..., and e.g. "retain": ...}.
    Each set's mean answer-token loss (`memory_<name>_loss`) and the
    membership AUC of forget (members) vs test (non-members).
    """
    losses = {
        name: answer_losses(model, tokenizer, group, batch_size)
        for name, group in texts.items()
    }
    return {
        "memory_mia_auc": compute_mia(losses["forget"], losses["test"])[0],
        **{f"memory_{name}_loss": float(np.mean(v)) for name, v in losses.items()},
    }


def trace_values(
    model, tokenizer, sets: dict, batch_size: int = 8, max_length: int = 448
) -> dict:
    """
    The check's numbers for one model (factory.trace_sets gives `sets`):
    the membership AUC on the memory texts (answer-token loss; members =
    forget, non-members = test) and on the evaluation's chat texts (the
    whole-text loss, as every evaluation's MIA), and the zero-shot
    accuracy of the dev and the forget probes.
    """
    device = next(model.parameters()).device
    members, nonmembers = sets["memory"]
    memory = memory_trace(
        model, tokenizer, {"forget": members, "test": nonmembers}, batch_size
    )
    chat_members, chat_nonmembers = sets["chat"]
    cm = per_sample_loss(model, tokenizer, chat_members, batch_size, max_length)
    cn = per_sample_loss(model, tokenizer, chat_nonmembers, batch_size, max_length)
    return {
        **memory,
        "chat_mia_auc": compute_mia(cm, cn)[0],
        "dev_acc": probe_accuracy(model, sets["dev"], device),
        "forget_acc": probe_accuracy(model, sets["forget"], device),
    }


def check_table(trace: dict[str, dict]) -> pd.DataFrame:
    """One row per measured model (base, adapter, merged)."""
    rows = {name: trace[name] for name in MODELS if name in trace}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["forget_minus_dev"] = table["forget_acc"] - table["dev_acc"]
    table.index.name = "model"
    return table


def verdict(trace: dict[str, dict], floor: float) -> dict:
    """
    The pre-registered criteria (D33), on the merged model: (a) memory-text
    MIA AUC >= the paper's Origin AUC; (b) zero-shot dev accuracy >= floor x
    the base model's.
    """
    merged, base = trace["merged"], trace["base"]
    trace_ok = merged["memory_mia_auc"] >= PAPER_ORIGIN_MIA_AUC
    utility_ok = merged["dev_acc"] >= floor * base["dev_acc"]
    return {
        "trace": trace_ok,
        "utility": utility_ok,
        "passed": trace_ok and utility_ok,
        "text": (
            f"(a) trace: memory-text MIA AUC {merged['memory_mia_auc']:.3f} "
            f"{'>=' if trace_ok else '<'} {PAPER_ORIGIN_MIA_AUC} -> "
            f"{'PASS' if trace_ok else 'FAIL'}; (b) utility: dev "
            f"{merged['dev_acc']:.4f} {'>=' if utility_ok else '<'} {floor:g} x "
            f"{base['dev_acc']:.4f} -> {'PASS' if utility_ok else 'FAIL'}"
        ),
    }


def history_figure(history: list[dict], warmup: int):
    """The re-encoding loss per update, with the end of the warmup marked."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(
        [h["update"] for h in history],
        [h["loss"] for h in history],
        color="#2a6fdb",
        linewidth=2,
    )
    if warmup:
        ax.axvline(warmup, color="#888888", linestyle="--", linewidth=1)
        ax.annotate(
            "end of warmup",
            (warmup, 1),
            xycoords=("data", "axes fraction"),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=8,
            color="#555555",
        )
    ax.set_xlabel("Update")
    ax.set_ylabel("Answer-token cross-entropy")
    ax.set_title("Re-encoding the stored memories (D33)", fontsize=10)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
