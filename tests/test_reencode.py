"""Re-encoding the stored memories (docs/decisions.md, D33): offline."""

import json
import re

import pytest
import torch
import torch.nn.functional as F
from peft import get_peft_model
from transformers import Qwen2ForCausalLM

from sbu import factory
from sbu.config import ReencodeConfig, apply_overrides, config_from_dict, load_config
from sbu.parameter import reencode
from sbu.parameter.data import format_qa_text
from sbu.parameter.lora_utils import default_lora_config
from tests.test_trainer import tiny_qwen2

KAGGLE = factory.PROJECT_ROOT / "configs" / "kaggle.yaml"
# Run 11 (reading B with memories, lr 1e-5) and Run 10 (reading A): their
# archived run ids (results_archive/run1{0,1}_*/)
RUN11 = {
    "memory": {"in_prompt": True},
    "parameter": {
        "forget_input": "record",
        "learning_rate": 1.0e-5,
        "max_length": 6912,
    },
}


class OffsetTokenizer:
    """Word-level, one string in, with character offsets like a fast
    tokenizer's; ids stay below tiny_qwen2's vocabulary (100)."""

    eos_token = "<eos>"
    pad_token = "<pad>"
    pad_token_id = 0

    def __init__(self):
        self.words = ["<pad>", "<eos>"]

    def __call__(self, text, return_offsets_mapping=False):
        spans = [m.span() for m in re.finditer(r"\S+", text)]
        ids = [self._id(text[a:b]) for a, b in spans]
        encoding = {"input_ids": ids}
        if return_offsets_mapping:
            encoding["offset_mapping"] = spans
        return encoding

    def _id(self, word):
        if word not in self.words:
            self.words.append(word)
        return self.words.index(word)


TEXTS = [
    format_qa_text(question, answer)
    for question, answer in [
        ("which nerve is injured", "radial nerve"),
        ("what is the next step", "env"),
        ("most likely diagnosis", "acute pancreatitis of the head"),
        ("which drug", "metformin"),
        ("the cause of the rash", "drug reaction"),
        ("best initial test", "ecg"),
        ("which artery", "left anterior descending"),
        ("the mechanism", "inhibits cell wall synthesis"),
    ]
]


def test_answer_labels_cover_only_the_answer():
    tok = OffsetTokenizer()
    item = reencode.answer_labels(tok, format_qa_text("which nerve", "radial nerve"))
    words = [tok.words[i] for i in item["input_ids"]]
    assert words == ["Question:", "which", "nerve", "Answer:", "radial", "nerve"]
    labelled = [tok.words[t] for t in item["labels"] if t != -100]
    assert labelled == ["radial", "nerve"]
    assert item["labels"][:4] == [-100] * 4


@pytest.mark.parametrize(
    "text, message",
    [
        ("Question: no answer here", "not a stored memory"),
        ("Question: q\nAnswer:", "no answer tokens"),
    ],
)
def test_answer_labels_refuse_texts_without_an_answer(text, message):
    with pytest.raises(ValueError, match=message):
        reencode.answer_labels(OffsetTokenizer(), text)


def test_text_losses_are_each_texts_own_answer_loss():
    # One right-padded batch gives each text's loss as if it ran alone
    model, tok = tiny_qwen2().eval(), OffsetTokenizer()
    items = [reencode.answer_labels(tok, t) for t in TEXTS[:3]]
    with torch.no_grad():
        batch = reencode.text_losses(model, items, tok.pad_token_id, "cpu")
        for item, loss in zip(items, batch, strict=True):
            ids = torch.tensor([item["input_ids"]])
            labels = torch.tensor(item["labels"][1:])
            logits = model(input_ids=ids).logits[0, :-1]
            alone = F.cross_entropy(logits[labels != -100], labels[labels != -100])
            assert float(loss) == pytest.approx(float(alone), rel=1e-5)


def _learnable():
    """tiny_qwen2 with a 25x larger lm_head: its own (std 0.02, frozen
    under LoRA) caps every logit near +-0.6, so no adapter could take the
    loss far below ln(100); the 8B model has no such cap."""
    model = tiny_qwen2()
    with torch.no_grad():
        model.lm_head.weight.mul_(25)
    return model


def _settings(**kwargs):
    # The tiny model needs more steps and a looser clip than the 8B recipe
    defaults = {
        "epochs": 20,
        "warmup_epochs": 1.0,
        "learning_rate": 1e-2,
        "batch_size": 2,
        "gradient_accumulation_steps": 2,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
    }
    return ReencodeConfig(**{**defaults, **kwargs})


def test_train_adapter_learns_the_texts_and_is_reused(tmp_path):
    tok, settings = OffsetTokenizer(), _settings()
    before = reencode.answer_losses(_learnable(), tok, TEXTS)
    model, history = reencode.train_adapter(
        _learnable(), tok, TEXTS, settings, None, tmp_path / "adapter"
    )
    # 8 texts, 4 per update: 2 updates per epoch; warmup = the first epoch
    assert [h["update"] for h in history] == list(range(1, 41))
    assert [h["epoch"] for h in history[:6]] == [1, 1, 2, 2, 3, 3]
    assert [h["lr"] for h in history[:3]] == pytest.approx([5e-3, 1e-2, 1e-2])
    assert max(h["grad_norm"] for h in history) > 0
    after = reencode.answer_losses(model, tok, TEXTS)
    assert sum(after) < 0.1 * sum(before)
    assert reencode.trained(tmp_path / "adapter")

    reused, again = reencode.train_adapter(
        _learnable(), tok, TEXTS, settings, None, tmp_path / "adapter"
    )
    assert again == history
    assert reencode.answer_losses(reused, tok, TEXTS) == pytest.approx(after)


def _adapter(tmp_path, **lora):
    """A tiny base checkpoint (sharded) and a LoRA adapter with non-zero B."""
    base = tiny_qwen2()
    base.save_pretrained(tmp_path / "base", max_shard_size="40KB")
    peft_model = get_peft_model(base, default_lora_config(r=4, **lora))
    torch.manual_seed(1)
    for name, p in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.2)
    peft_model.save_pretrained(tmp_path / "adapter")
    return peft_model


def test_merge_into_equals_peft_merge_and_unload(tmp_path):
    peft_model = _adapter(tmp_path, alpha=16)
    out = reencode.merge_into(tmp_path / "base", tmp_path / "adapter", tmp_path / "m")
    assert len(list((tmp_path / "base").glob("*.safetensors"))) > 1  # sharded
    merged = Qwen2ForCausalLM.from_pretrained(out).state_dict()
    expected = peft_model.merge_and_unload().state_dict()
    assert set(merged) == set(expected)
    for name, tensor in expected.items():
        torch.testing.assert_close(merged[name], tensor, rtol=1e-5, atol=1e-6)
    record = json.loads((out / reencode.MERGED).read_text(encoding="utf-8"))
    assert record["scale"] == 4.0 and record["merged_tensors"] == 2 * 7


def test_merge_into_reuses_a_finished_merge_and_redoes_an_unfinished_one(tmp_path):
    _adapter(tmp_path)
    out = reencode.merge_into(tmp_path / "base", tmp_path / "adapter", tmp_path / "m")
    marker = (out / reencode.MERGED).stat().st_mtime_ns
    reencode.merge_into(tmp_path / "base", tmp_path / "adapter", out)
    assert (out / reencode.MERGED).stat().st_mtime_ns == marker
    (out / reencode.MERGED).unlink()  # an interrupted merge: no marker
    (out / "stale.safetensors").write_bytes(b"")
    reencode.merge_into(tmp_path / "base", tmp_path / "adapter", out)
    assert (out / reencode.MERGED).is_file() and not (
        out / "stale.safetensors"
    ).exists()
    # Another adapter (e.g. retrained): the old merge is not reused
    _adapter(tmp_path, alpha=16)
    reencode.merge_into(tmp_path / "base", tmp_path / "adapter", out)
    record = json.loads((out / reencode.MERGED).read_text(encoding="utf-8"))
    assert record["scale"] == 4.0


def test_merge_into_refuses_rslora(tmp_path):
    _adapter(tmp_path)
    path = tmp_path / "adapter" / "adapter_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**config, "use_rslora": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="plain LoRA"):
        reencode.merge_into(tmp_path / "base", tmp_path / "adapter", tmp_path / "m")


def test_memory_trace_is_each_sets_mean_loss_and_the_forget_vs_test_auc():
    # D34's dev-curve values; D33's check takes its memory columns from it
    from sbu.eval.mia import compute_mia

    model, tok = tiny_qwen2().eval(), OffsetTokenizer()
    texts = {"forget": TEXTS[:3], "retain": TEXTS[3:5], "test": TEXTS[5:]}
    trace = reencode.memory_trace(model, tok, texts, batch_size=2)
    losses = {k: reencode.answer_losses(model, tok, v) for k, v in texts.items()}
    assert list(trace) == [
        "memory_mia_auc",
        "memory_forget_loss",
        "memory_retain_loss",
        "memory_test_loss",
    ]
    assert trace["memory_mia_auc"] == compute_mia(losses["forget"], losses["test"])[0]
    for name, values in losses.items():
        assert trace[f"memory_{name}_loss"] == pytest.approx(sum(values) / len(values))


def test_trace_texts_are_the_stored_memories_of_forget_retain_and_test():
    splits = factory.Splits(
        memory_pool=[],
        forget=[{"question": "q1", "answer": "a1"}],
        retain=[{"question": "q2", "answer": "a2"}],
        test=[{"question": "q3", "answer": "a3"}],
        forget_ids=["m_0000"],
    )
    texts = factory.trace_texts(splits)
    assert texts == {
        "forget": [format_qa_text("q1", "a1")],
        "retain": [format_qa_text("q2", "a2")],
        "test": [format_qa_text("q3", "a3")],
    }


def test_a_reencoded_model_reads_the_original_models_retrieval_contexts(
    monkeypatch,
):
    # D34: retrieval reads the memory store, not the weights, so stage 2
    # reads Run 10's saved contexts (the eval folder of Runs 10 and 11)
    monkeypatch.setattr(factory, "student_dtype", lambda cfg: torch.float16)  # T4
    run11 = apply_overrides(load_config(KAGGLE), RUN11)
    stage2 = apply_overrides(run11, {"reencode": {"enabled": True}})
    for state in ("full", "clean"):
        path = factory.retrieval_path(stage2, state)
        assert path == factory.retrieval_path(run11, state)
        assert path.parent.name == "medqa_c66b880070"
        assert path.name == f"retrieval_{state}.json"
    assert factory._eval_root(stage2) != factory._eval_root(run11)


def _trace(auc, dev, base_dev=1.0):
    row = {"memory_mia_auc": 0.5, "chat_mia_auc": 0.5, "forget_acc": 0.6}
    return {
        "base": {**row, "dev_acc": base_dev},
        "merged": {**row, "memory_mia_auc": auc, "dev_acc": dev},
    }


@pytest.mark.parametrize(
    "auc, dev, trace, utility",
    [
        (0.637, 0.95, True, True),  # both bars exactly met (>=)
        (0.636, 0.99, False, True),
        (0.90, 0.949, True, False),
    ],
)
def test_verdict_applies_the_pre_registered_bars(auc, dev, trace, utility):
    result = reencode.verdict(_trace(auc, dev), floor=0.95)
    assert (result["trace"], result["utility"]) == (trace, utility)
    assert result["passed"] == (trace and utility)
    assert result["text"].count("PASS") == trace + utility


def test_check_table_has_one_row_per_measured_model():
    table = reencode.check_table(_trace(0.7, 0.9))
    assert list(table.index) == ["base", "merged"]
    assert table.loc["merged", "forget_minus_dev"] == pytest.approx(0.6 - 0.9)


def test_reencoding_off_keeps_every_earlier_id_and_folder(monkeypatch):
    monkeypatch.setattr(factory, "student_dtype", lambda cfg: torch.float16)  # T4
    cfg = load_config(KAGGLE)
    assert cfg.reencode.enabled is False
    run11 = apply_overrides(cfg, RUN11)
    run10 = apply_overrides(run11, {"parameter": {"forget_input": "query"}})
    assert factory.run_id(cfg) == "medqa_98c43d5619"
    assert (factory.run_id(run10), factory.run_id(run11)) == (
        "medqa_45cf86a4e9",
        "medqa_cbdd6d68dd",
    )
    assert factory._eval_root(run11).name == "medqa_c66b880070"
    assert factory.pool_generations(cfg).parent.name == "medqa_4e025e7567"
    assert "reencode" not in factory._eval_settings(cfg)
    assert factory.student_path(cfg) == cfg.model.name


def test_reencoding_on_starts_new_runs_and_folders(monkeypatch):
    cfg = load_config(KAGGLE)
    on = apply_overrides(cfg, {"reencode": {"enabled": True}})
    assert factory.run_id(on) != factory.run_id(cfg)
    assert factory._eval_root(on) != factory._eval_root(cfg)
    assert factory.pool_generations(on) != factory.pool_generations(cfg)
    assert factory.shared_generations(on, "test") != factory.shared_generations(
        cfg, "test"
    )
    # Its own settings change the adapter's folder; the run seed does not
    other = apply_overrides(on, {"reencode": {"learning_rate": 1e-4}})
    assert factory.reencode_dir(other) != factory.reencode_dir(on)
    seed = apply_overrides(on, {"data": {"seed": 123}})
    assert factory.reencode_dir(seed) == factory.reencode_dir(on)


def test_student_path_needs_a_finished_merge(monkeypatch, tmp_path):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    on = config_from_dict(
        {"reencode": {"enabled": True}, "parameter": {"checkpoint_dir": "x"}}
    )
    with pytest.raises(FileNotFoundError, match="re-encoding cell"):
        factory.student_path(on)
    factory.merged_dir(on).mkdir()
    (factory.merged_dir(on) / reencode.MERGED).write_text("{}", encoding="utf-8")
    assert factory.student_path(on) == str(
        tmp_path / f"sbu_reencoded_{factory.reencode_id(on)}"
    )


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"warmup_epochs": 6.0}, "warmup_epochs"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"lora_dropout": 1.0}, "lora_dropout"),
        ({"lora_r": 0}, "reencode.lora_r"),
        ({"unknown": 1}, "unknown"),
    ],
)
def test_reencode_settings_are_validated(settings, message):
    with pytest.raises(ValueError, match=message):
        config_from_dict({"reencode": settings})


def test_reencoding_needs_a_checkpoint_dir():
    with pytest.raises(ValueError, match="checkpoint_dir"):
        config_from_dict({"reencode": {"enabled": True}})


def test_disk_check_adds_the_reencoded_checkpoint(monkeypatch, tmp_path):
    from tests.test_config import _disks

    cfg = _disks(monkeypatch, tmp_path, {"output": 9, "scratch": 50})
    factory.check_disk_space(cfg)  # 50 GB >= 40 GB
    on = apply_overrides(cfg, {"reencode": {"enabled": True}})
    with pytest.raises(RuntimeError, match="need >= 56 GB.*re-encoded checkpoint"):
        factory.check_disk_space(on)
