import json

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from sbu import factory
from sbu.config import SBUConfig, config_from_dict, load_config
from tests.test_data import TinyTokenizer

STAGE1 = factory.PROJECT_ROOT / "configs" / "stage1_colab_t4.yaml"
STAGE2 = factory.PROJECT_ROOT / "configs" / "stage2_a100.yaml"


def test_stage_configs_parse():
    s1, s2 = load_config(STAGE1), load_config(STAGE2)
    assert s1.model.name == "Qwen/Qwen2.5-0.5B"
    assert s2.model.name == "Intelligent-Internet/II-Medical-8B"
    assert s1.parameter.lambda_f == s2.parameter.lambda_f == 1.5
    assert s1.parameter.temperature == s2.parameter.temperature == 2.0


def test_stage_configs_share_one_schema():
    # Switching stages is a one-file change: identical keys in every section
    raw1 = load_config(STAGE1).__dict__
    raw2 = load_config(STAGE2).__dict__
    for section in raw1:
        assert raw1[section].__dict__.keys() == raw2[section].__dict__.keys()


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="lamda_f"):
        config_from_dict({"parameter": {"lamda_f": 1.0}})


def test_unknown_section_rejected():
    with pytest.raises(ValueError, match="baselines"):
        config_from_dict({"baselines": {}})


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"model": {"dtype": "int8"}}, "model.dtype"),
        ({"reference": {"mode": "pretrained"}}, "reference.mode"),
        ({"data": {"dataset": "pubmedqa"}}, "data.dataset"),
        ({"parameter": {"temperature": 0}}, "temperature"),
        ({"parameter": {"batch_size": 0}}, "parameter.batch_size"),
    ],
)
def test_invalid_values_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        config_from_dict(raw)


def test_empty_config_uses_paper_defaults():
    cfg = config_from_dict({})
    assert cfg == SBUConfig()
    assert cfg.memory.top_k == 5 and cfg.memory.index_rebuild_threshold == 100


def test_auto_dtype_on_cpu_is_float32(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert factory.resolve_dtype("auto") == torch.float32
    assert factory.resolve_dtype("bfloat16") == torch.bfloat16


def test_auto_dtype_by_gpu_capability(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))  # T4
    assert factory.resolve_dtype("auto") == torch.float32
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))  # A100
    assert factory.resolve_dtype("auto") == torch.bfloat16


def test_memory_system_uses_config_values(fake_embeddings):
    cfg = config_from_dict(
        {"memory": {"top_k": 2, "semantic_weight": 0.5, "index_rebuild_threshold": 7}}
    )
    mem = factory.build_memory_system(cfg)
    assert mem.retriever._top_k == 2
    assert mem.retriever._semantic_weight == 0.5
    assert mem.unlearner._rebuild_threshold == 7
    assert mem.writer._store is mem.store is mem.unlearner._store


def test_parameter_unlearner_from_config():
    cfg = config_from_dict(
        {"reference": {"mode": "uniform"}, "parameter": {"lambda_f": 0.5}}
    )
    model = GPT2LMHeadModel(
        GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=50, n_positions=16)
    )
    unlearner = factory.build_parameter_unlearner(cfg, model)
    assert unlearner.reference is None
    assert unlearner.lambda_f == 0.5


def _write_dataset(root, name, splits):
    folder = root / name
    folder.mkdir(parents=True)
    for split, n in splits.items():
        with open(folder / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for i in range(n):
                record = {"id": f"{split}{i}", "question": f"q {i}", "answer": "a"}
                f.write(json.dumps(record) + "\n")


def test_make_splits_draws_forget_from_memory_pool(tmp_path):
    _write_dataset(tmp_path, "medmcqa", {"train": 50, "validation": 20})
    cfg = config_from_dict(
        {
            "data": {
                "dataset": "medmcqa",
                "data_dir": str(tmp_path),
                "qf": 5,
                "retain_size": 10,
                "test_size": 8,
            },
            "memory": {"store_size": 30},
        }
    )
    splits = factory.make_splits(cfg)
    assert len(splits.memory_pool) == 30
    assert len(splits.forget) == 5 and len(splits.retain) == 10
    assert len(splits.test) == 8 and splits.test[0]["id"].startswith("validation")
    # Every forget record is in memory under its forget ID
    for record, mid in zip(splits.forget, splits.forget_ids, strict=True):
        assert splits.memory_pool[int(mid[2:])] is record
    assert not {r["id"] for r in splits.forget} & {r["id"] for r in splits.retain}
    # Deterministic for a fixed seed
    assert factory.make_splits(cfg).forget_ids == splits.forget_ids


def test_medreason_has_no_test_split(tmp_path):
    _write_dataset(tmp_path, "medreason", {"train": 20})
    cfg = config_from_dict(
        {
            "data": {"dataset": "medreason", "data_dir": str(tmp_path), "qf": 3},
            "memory": {"store_size": 20},
        }
    )
    assert factory.make_splits(cfg).test == []


def test_missing_data_explains_how_to_download(tmp_path):
    cfg = config_from_dict({"data": {"data_dir": str(tmp_path)}})
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        factory.make_splits(cfg)


def test_dataloader_from_config():
    cfg = config_from_dict(
        {"model": {"max_length": 12}, "parameter": {"batch_size": 3}}
    )
    retain = [{"question": "what is x", "answer": "y"}]
    forget = [{"question": "forget me"}, {"question": "and me"}]
    loader = factory.build_dataloader(cfg, TinyTokenizer(), retain, forget)
    batch = next(iter(loader))
    assert batch["input_ids"].shape == (3, 12)
    assert batch["is_forget"].sum() == 2
