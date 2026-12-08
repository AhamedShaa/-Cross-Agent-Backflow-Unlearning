import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sbu import factory
from sbu.config import SBUConfig, apply_overrides, config_from_dict, load_config
from tests.test_data import TinyTokenizer
from tests.test_trainer import tiny_qwen2

COLAB = factory.PROJECT_ROOT / "configs" / "colab_qlora.yaml"


def test_colab_config_is_8b_qlora():
    cfg = load_config(COLAB)
    assert cfg.model.name == "Intelligent-Internet/II-Medical-8B"
    assert cfg.quantization.student_4bit
    # The paper's random reference, in 4-bit to fit next to the student on a T4
    assert (cfg.reference.mode, cfg.reference.quantize) == ("random", True)
    assert cfg.parameter.lambda_f == 1.5 and cfg.parameter.temperature == 2.0
    assert cfg.parameter.learning_rate == 1.0e-4
    assert cfg.lora.alpha == 2 * cfg.lora.r
    assert cfg.multiagent.n_questions == 50
    assert cfg.multiagent.hedge_phrases  # non-empty default list carried through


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
        ({"multiagent": {"similarity_threshold": 1.5}}, "similarity_threshold"),
        ({"multiagent": {"leak_threshold": -0.1}}, "leak_threshold"),
        ({"multiagent": {"n_questions": 0}}, "n_questions"),
        ({"quantization": {"bnb_quant_type": "int4"}}, "bnb_quant_type"),
        ({"quantization": {"bnb_compute_dtype": "int8"}}, "bnb_compute_dtype"),
        ({"lora": {"r": 0}}, "lora.r"),
        ({"parameter": {"forget_per_batch": 0}}, "forget_per_batch"),
        ({"parameter": {"forget_per_batch": 2}}, "forget_per_batch"),
        ({"parameter": {"gradient_accumulation_steps": 0}}, "accumulation"),
        ({"eval": {"temperature": -0.1}}, "eval.temperature"),
        ({"eval": {"top_p": 0}}, "eval.top_p"),
        ({"eval": {"top_p": 1.5}}, "eval.top_p"),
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
    assert factory.resolve_dtype("auto", auto_fallback=torch.float16) == torch.float16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))  # A100
    assert factory.resolve_dtype("auto") == torch.bfloat16
    assert factory.resolve_dtype("auto", auto_fallback=torch.float16) == torch.bfloat16


def test_student_dtype_float16_for_4bit_on_t4(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))  # T4
    four_bit = config_from_dict({"quantization": {"student_4bit": True}})
    full = config_from_dict({"quantization": {"student_4bit": False}})
    assert factory.student_dtype(four_bit) == torch.float16
    assert factory.student_dtype(full) == torch.float32
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))  # A100
    assert factory.student_dtype(four_bit) == torch.bfloat16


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
        {
            "reference": {"mode": "uniform"},
            "parameter": {"lambda_f": 0.5, "learning_rate": 3e-4},
            "lora": {"r": 4, "target_modules": ["q_proj", "v_proj"]},
        }
    )
    model = tiny_qwen2()
    unlearner = factory.build_parameter_unlearner(cfg, model)
    assert unlearner.reference is None
    assert unlearner.lambda_f == 0.5
    assert unlearner.optimizer.param_groups[0]["lr"] == 3e-4
    assert model.is_gradient_checkpointing  # on by default
    lora_config = unlearner.student.peft_config["default"]
    assert lora_config.r == 4 and lora_config.lora_alpha == 8  # alpha = 2r
    assert set(lora_config.target_modules) == {"q_proj", "v_proj"}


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


def _subset_cfg(tmp_path, dataset, seed=42, test_seed=42):
    return config_from_dict(
        {
            "data": {
                "dataset": dataset,
                "data_dir": str(tmp_path),
                "qf": 3,
                "test_size": 10,
                "seed": seed,
                "test_seed": test_seed,
            },
            "memory": {"store_size": 20},
        }
    )


def test_test_subset_is_fixed_across_run_seeds(tmp_path):
    _write_dataset(tmp_path, "medqa", {"train": 20, "test": 100})
    ids = [r["id"] for r in factory.make_splits(_subset_cfg(tmp_path, "medqa")).test]
    assert len(ids) == 10 and len(set(ids)) == 10
    assert ids != [f"test{i}" for i in range(10)]  # not the first N
    # Identical on every call (before and after unlearning) and for every
    # run seed (a fixed test set); only data.test_seed draws another one
    assert [
        r["id"] for r in factory.make_splits(_subset_cfg(tmp_path, "medqa")).test
    ] == ids
    run = factory.make_splits(_subset_cfg(tmp_path, "medqa", seed=123))
    assert [r["id"] for r in run.test] == ids
    assert run.forget != factory.make_splits(_subset_cfg(tmp_path, "medqa")).forget
    other = factory.make_splits(_subset_cfg(tmp_path, "medqa", test_seed=7)).test
    assert [r["id"] for r in other] != ids


@pytest.mark.parametrize(
    "dataset, gen, split",
    [
        ("medqa", "medmcqa", "validation"),
        ("medmcqa", "medqa", "test"),
        ("medreason", "medqa", "test"),
    ],
)
def test_gen_split_is_the_other_datasets_labelled_split(tmp_path, dataset, gen, split):
    _write_dataset(tmp_path, gen, {split: 50})
    cfg = _subset_cfg(tmp_path, dataset)
    records = factory.gen_split(cfg)
    assert len(records) == 10 and all(r["id"].startswith(split) for r in records)
    assert factory.gen_split(cfg) == records  # same sample before and after


def test_test_subset_is_part_of_the_eval_hash():
    # The old (first-N) evaluations must not be reused for the seeded sample
    assert factory._eval_settings(SBUConfig())["test_subset"] == "seeded"


def test_missing_data_explains_how_to_download(tmp_path):
    cfg = config_from_dict({"data": {"data_dir": str(tmp_path)}})
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        factory.make_splits(cfg)


def test_dataloader_from_config():
    cfg = config_from_dict(
        {
            "model": {"max_length": 12},
            "parameter": {"batch_size": 3, "forget_per_batch": 2},
        }
    )
    retain = [{"question": "what is x", "answer": "y"}]
    forget = [{"question": "forget me"}, {"question": "and me"}]
    loader = factory.build_dataloader(cfg, TinyTokenizer(), retain, forget)
    batch = next(iter(loader))
    assert batch["input_ids"].shape == (3, 12)
    assert batch["is_forget"].sum() == 2


def _v2_cfg(**parameter):
    return config_from_dict(
        {
            "model": {"max_length": 12},
            "parameter": {
                "batch_size": 4,
                "forget_per_batch": 2,
                "max_length": 30,
                "max_updates": 3,
                "epochs": 1,
                "gradient_accumulation_steps": 1,
                **parameter,
            },
        }
    )


V2_RETAIN = [
    {"id": "r0", "question": "what is x", "answer": "y"},
    {"id": "r1", "question": "what is z", "answer": "w"},
]
V2_FORGET = [{"id": "f0", "question": "forget me", "answer": "a"}]
V2_ANSWERS = {
    "r0": {"response": " <think> so </think> \\boxed{y}", "cut_off": False},
    "r1": {"response": " <think> still thinking", "cut_off": True},
    "f0": {"response": " <think> long", "cut_off": True},
}


def test_v2_dataloader_trains_on_the_pool_answers():
    loader = factory.build_dataloader(
        _v2_cfg(retain_targets="reasoning"),
        TinyTokenizer(),
        V2_RETAIN,
        V2_FORGET,
        V2_ANSWERS,
    )
    ds = loader.dataset
    assert len(loader) == 3  # max_updates x gradient_accumulation_steps
    assert ds.n_retain == 1  # the cut-off retain answer is left out
    assert ds.forget_loss_mask.sum() == 2  # the forget answer: " <think> long"
    assert int(ds.forget_mask.sum()) == 6  # no end of turn after a cut-off
    assert int((ds.retain_labels != -100).sum()) == 5  # answer (4) + <end>


def test_short_retain_targets_keep_v1_retain_with_v2_forget():
    loader = factory.build_dataloader(
        _v2_cfg(), TinyTokenizer(), V2_RETAIN, V2_FORGET, V2_ANSWERS
    )
    ds = loader.dataset
    assert ds.n_retain == 2  # target_answer for every retain record
    assert ds.forget_loss_mask.sum() == 2


def test_reasoning_targets_need_the_pool_answers():
    with pytest.raises(ValueError, match="needs the pool answers"):
        factory.build_dataloader(
            _v2_cfg(retain_targets="reasoning"), TinyTokenizer(), V2_RETAIN, V2_FORGET
        )
    with pytest.raises(ValueError, match="no pool answer"):
        factory.build_dataloader(
            _v2_cfg(), TinyTokenizer(), V2_RETAIN, V2_FORGET, {"r0": V2_ANSWERS["r0"]}
        )


@pytest.mark.parametrize(
    "response, cut_off, complete",
    [
        ("<think> a </think> \\boxed{B}", False, True),
        ("<think> a \\boxed{B} </think> so B", False, False),  # no final box
        ("<think> a </think> \\boxed{B}", True, False),
        ("no reasoning \\boxed{B}", False, False),
    ],
)
def test_complete_answer(response, cut_off, complete):
    entry = {"response": response, "cut_off": cut_off}
    assert factory.complete_answer(entry) is complete


def test_checkpoint_dir_per_run_settings(tmp_path):
    def folder(**overrides):
        raw = {"parameter": {"checkpoint_dir": str(tmp_path)}}
        for section, values in overrides.items():
            raw.setdefault(section, {}).update(values)
        return factory.checkpoint_dir(config_from_dict(raw))

    base = folder()
    assert base.parent == tmp_path and base.name.startswith("medqa_")
    # More epochs continue the same run; eval-only settings do not matter
    assert folder(parameter={"epochs": 5}) == base
    assert folder(data={"test_size": 10}) == base
    # Anything that changes the trained adapters is a different run
    assert folder(parameter={"lambda_f": 1.0}) != base
    assert folder(lora={"r": 32}) != base
    assert folder(data={"qf": 1000}) != base
    assert folder(data={"dataset": "medmcqa"}).name.startswith("medmcqa_")


def test_checkpoint_dir_relative_to_project_root():
    cfg = config_from_dict({"parameter": {"checkpoint_dir": "outputs/checkpoints"}})
    path = factory.checkpoint_dir(cfg)
    assert path.parent == factory.PROJECT_ROOT / "outputs" / "checkpoints"
    assert config_from_dict({}).parameter.checkpoint_dir is None
    assert factory.checkpoint_dir(config_from_dict({})) is None


def test_parameter_unlearner_records_run_settings(tmp_path):
    cfg = config_from_dict(
        {"parameter": {"checkpoint_dir": str(tmp_path)}, "lora": {"r": 4}}
    )
    unlearner = factory.build_parameter_unlearner(cfg, tiny_qwen2())
    assert unlearner.checkpoint_dir == factory.checkpoint_dir(cfg)
    run = json.loads((unlearner.checkpoint_dir / "run.json").read_text("utf-8"))
    assert run["lora"]["r"] == 4 and run["dataset"] == "medqa"


MCQ_RECORD = {
    "question": "Q?",
    "options": {"A": "a", "B": "b", "C": "c", "D": "d"},
    "answer_idx": "B",
    "answer": "b",
}


def test_user_prompt_and_target_answer():
    prompt = factory.user_prompt(MCQ_RECORD)
    assert prompt.startswith("Q?\n\nA. a\nB. b") and "\\boxed{}" in prompt
    assert factory.target_answer(MCQ_RECORD) == "The answer is B. b\n\n\\boxed{B}"
    open_ended = {"question": "Why?", "answer": "Because", "options": "A. x B. y"}
    assert factory.user_prompt(open_ended) == "Why?"
    assert factory.target_answer(open_ended) == "Because"


def test_apply_overrides_replaces_only_given_keys():
    cfg = load_config(COLAB)
    new = apply_overrides(cfg, {"eval": {"max_new_tokens": 1234, "top_p": 0.5}})
    assert (new.eval.max_new_tokens, new.eval.top_p) == (1234, 0.5)
    assert new.eval.temperature == cfg.eval.temperature  # rest of the section kept
    assert new.lora == cfg.lora  # other sections untouched
    assert cfg.eval.max_new_tokens != 1234  # the input is not modified
    assert apply_overrides(cfg, {}) == cfg


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"evaluation": {"top_p": 0.5}}, "evaluation"),  # unknown section
        ({"eval": {"max_tokens": 10}}, "max_tokens"),  # unknown key
        ({"eval": {"top_p": 2}}, "eval.top_p"),  # invalid value
    ],
)
def test_apply_overrides_validates_like_the_file(overrides, message):
    with pytest.raises(ValueError, match=message):
        apply_overrides(config_from_dict({}), overrides)


LOCAL = factory.PROJECT_ROOT / "configs" / "local_4gpu.yaml"


def test_local_4gpu_config():
    local, colab = load_config(LOCAL), load_config(COLAB)
    # Same experiment: model, LoRA, quantization, evaluation protocol
    assert local.model.name == colab.model.name
    assert local.lora == colab.lora and local.quantization == colab.quantization
    assert local.eval.max_new_tokens == colab.eval.max_new_tokens
    # Multi-GPU differences
    assert local.model.device_map == "auto"
    assert (local.reference.mode, local.reference.device) == ("random", "auto")
    assert local.reference.quantize is False  # full precision fits in 4 x 11 GB
    p = local.parameter
    assert (p.batch_size, p.forget_per_batch, p.gradient_accumulation_steps) == (
        4,
        2,
        2,
    )
    assert p.checkpoint_dir == "./checkpoints" and p.checkpoint_every == 25
    assert factory.checkpoint_dir(local).parent == factory.PROJECT_ROOT / "checkpoints"
    assert factory.results_dir(local, "original").parents[1] == (
        factory.PROJECT_ROOT / "results"
    )


VASTAI = factory.PROJECT_ROOT / "configs" / "vastai.yaml"


def test_vastai_config():
    vast, colab = load_config(VASTAI), load_config(COLAB)
    # Same experiment as Colab, including the 4-bit random reference
    assert vast.model.name == colab.model.name
    assert vast.lora == colab.lora and vast.quantization == colab.quantization
    assert vast.reference == colab.reference
    assert (vast.reference.mode, vast.reference.quantize) == ("random", True)
    assert vast.eval.max_new_tokens == colab.eval.max_new_tokens == 4096
    assert (vast.eval.temperature, vast.eval.top_p) == (0.6, 0.9)
    assert vast.data == colab.data
    # Same effective batch and retain/forget mix, larger steps
    p, c = vast.parameter, colab.parameter
    assert p.batch_size * p.gradient_accumulation_steps == 8
    assert p.forget_per_batch / p.batch_size == c.forget_per_batch / c.batch_size
    # Everything that must survive the instance is on the /workspace volume
    for path in (p.checkpoint_dir, vast.eval.results_dir, vast.eval.judge_cache):
        assert path.startswith("/workspace/")


KAGGLE = factory.PROJECT_ROOT / "configs" / "kaggle.yaml"


def test_no_config_writes_into_the_results_archive():
    # results_archive/ holds finished runs (docs/experiments.md): no run may
    # write results, checkpoints, judge cache or traces there
    archive = (factory.PROJECT_ROOT / "results_archive").resolve()
    for path in sorted((factory.PROJECT_ROOT / "configs").glob("*.yaml")):
        cfg = load_config(path)
        for out in (
            cfg.eval.results_dir,
            cfg.eval.judge_cache,
            cfg.parameter.checkpoint_dir,
            cfg.multiagent.trace_output_dir,
        ):
            resolved = factory._project_path(out).resolve()
            assert not resolved.is_relative_to(archive), (path.name, out)


def test_kaggle_config_is_colab_with_kaggle_paths():
    kaggle = load_config(KAGGLE)
    # Everything that must outlive the session is saved notebook output
    saved = {
        "parameter": {"checkpoint_dir": kaggle.parameter.checkpoint_dir},
        "eval": {
            "results_dir": kaggle.eval.results_dir,
            "judge_cache": kaggle.eval.judge_cache,
        },
        "multiagent": {"trace_output_dir": kaggle.multiagent.trace_output_dir},
    }
    for section in saved.values():
        for path in section.values():
            assert path.startswith("/kaggle/working/")
    # Otherwise the Colab T4 experiment, setting for setting, using the second
    # T4 for evaluation and the reference, with the v2 parameter pathway
    # (reasoning pool, fixed updates, one sequence at a time)
    second_gpu_v2 = {
        "reference": {"device": "cuda:1"},
        "eval": {"batch_size": 8, "data_parallel": True},
        "data": {"retain_size": 600, "dev_size": 50, "pool_seed": 42},
        "parameter": {
            "epochs": 1,
            "max_updates": 375,
            "eval_update": "rule",
            "retain_targets": "reasoning",
            "forget_positions": "answer_content",
            "batch_size": 8,
            "forget_per_batch": 4,
            "gradient_accumulation_steps": 1,
            "micro_batch_size": 1,
            "loss_chunk": 256,
            "max_length": 4608,
            "checkpoint_every": 60,
        },
    }
    colab = apply_overrides(load_config(COLAB), saved)
    assert apply_overrides(colab, second_gpu_v2) == kaggle
    # The same model, LoRA, quantization, memory and loss weights
    for section in ("model", "lora", "quantization", "memory"):
        assert getattr(kaggle, section) == getattr(colab, section)
    assert (kaggle.parameter.lambda_f, kaggle.parameter.temperature) == (1.5, 2.0)


def _disks(monkeypatch, tmp_path, devices, free_gb):
    """Fake filesystems: devices/free_gb map a top folder under tmp_path."""

    def top(path):
        return Path(path).resolve().relative_to(tmp_path.resolve()).parts[0]

    monkeypatch.setattr(factory, "_device", lambda p: devices[top(p)])
    monkeypatch.setattr(factory, "_free_gb", lambda p: free_gb[top(p)])
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path / "root" / "tmp"))
    monkeypatch.setattr(
        "huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "root" / "hf")
    )
    return config_from_dict(
        {
            "parameter": {"checkpoint_dir": str(tmp_path / "volume" / "ckpt")},
            "eval": {
                "results_dir": str(tmp_path / "volume" / "results"),
                "judge_cache": str(tmp_path / "volume" / "results" / "judge.jsonl"),
            },
            "data": {"data_dir": str(tmp_path / "root" / "data")},
        }
    )


def test_disk_check_passes_with_separate_disks(monkeypatch, tmp_path):
    cfg = _disks(
        monkeypatch, tmp_path, {"volume": 1, "root": 2}, {"volume": 9, "root": 80}
    )
    report = factory.check_disk_space(cfg)
    assert report["results"][1] == 9 and report["HF cache"][1] == 80


@pytest.mark.parametrize(
    "free_gb, message",
    [
        ({"volume": 1.5, "root": 80}, "volume .*1.5 GB free, need >= 2 GB"),
        ({"volume": 9, "root": 40}, "container disk .*40.0 GB free, need >= 60 GB"),
    ],
)
def test_disk_check_stops_when_space_is_low(monkeypatch, tmp_path, free_gb, message):
    cfg = _disks(monkeypatch, tmp_path, {"volume": 1, "root": 2}, free_gb)
    with pytest.raises(RuntimeError, match=message):
        factory.check_disk_space(cfg)


def test_disk_check_stops_when_model_cache_is_on_the_volume(monkeypatch, tmp_path):
    cfg = _disks(
        monkeypatch, tmp_path, {"volume": 1, "root": 1}, {"volume": 99, "root": 99}
    )
    with pytest.raises(
        RuntimeError, match="HF cache .* on the results volume: set HF_HOME"
    ):
        factory.check_disk_space(cfg)


def test_disk_check_on_one_disk_checks_only_free_space(monkeypatch, tmp_path):
    # Kaggle: saved output and scratch share one filesystem
    cfg = _disks(
        monkeypatch, tmp_path, {"volume": 1, "root": 1}, {"volume": 9, "root": 45}
    )
    report = factory.check_disk_space(cfg, min_container_gb=40, separate_volume=False)
    assert report["results"][1] == 9 and report["temp dir"][1] == 45
    cfg = _disks(
        monkeypatch, tmp_path, {"volume": 1, "root": 1}, {"volume": 9, "root": 30}
    )
    with pytest.raises(RuntimeError, match="30.0 GB free, need >= 40 GB"):
        factory.check_disk_space(cfg, min_container_gb=40, separate_volume=False)


def test_checkpoint_every_not_part_of_the_run():
    base = config_from_dict({"parameter": {"checkpoint_dir": "x"}})
    other = apply_overrides(base, {"parameter": {"checkpoint_every": 5}})
    assert factory.checkpoint_dir(base) == factory.checkpoint_dir(other)


def test_seed_controls_the_forget_retain_split(tmp_path):
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5})

    def split(seed):
        cfg = config_from_dict(
            {
                "data": {"data_dir": str(tmp_path), "qf": 5, "seed": seed},
                "memory": {"store_size": 60},
            }
        )
        return factory.make_splits(cfg).forget_ids

    assert split(42) == split(42)
    assert split(42) != split(123)


def test_original_test_gen_generations_are_shared_across_runs(tmp_path):
    def shared(**data):
        raw = {"eval": {"results_dir": str(tmp_path)}, "data": data}
        return factory.shared_generations(config_from_dict(raw), "test")

    base = shared()
    assert base.name == "test_generations.jsonl"
    assert base.parents[1] == tmp_path / "shared"
    # Every run seed and forget size reuses them...
    assert shared(seed=123) == shared(qf=50) == base
    # ...but a different test set or protocol does not
    assert shared(test_seed=7) != base and shared(test_size=50) != base
    # The per-run original folder still depends on the run seed
    cfg = config_from_dict({"eval": {"results_dir": str(tmp_path)}})
    other = config_from_dict(
        {"eval": {"results_dir": str(tmp_path)}, "data": {"seed": 123}}
    )
    assert factory.results_dir(cfg, "original") != factory.results_dir(
        other, "original"
    )


def _pool_cfg(tmp_path, seed=42, pool_seed=42, qf=5, retain_size=None):
    return config_from_dict(
        {
            "data": {
                "data_dir": str(tmp_path),
                "qf": qf,
                "retain_size": retain_size,
                "dev_size": 8,
                "seed": seed,
                "pool_seed": pool_seed,
            },
            "memory": {"store_size": 40},
            "eval": {"results_dir": str(tmp_path)},
        }
    )


def test_v2_forget_set_is_the_v1_forget_set(tmp_path):
    # Forget is drawn first, as in v1 (run 1): adding a dev set does not
    # change a seed's forget set
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5})
    for seed in (42, 123):
        v1 = factory.make_splits(
            config_from_dict(
                {
                    "data": {"data_dir": str(tmp_path), "qf": 5, "seed": seed},
                    "memory": {"store_size": 40},
                }
            )
        )
        v2 = factory.make_splits(_pool_cfg(tmp_path, seed=seed))
        assert v2.forget_ids == v1.forget_ids


def test_dev_set_comes_from_the_pool_seed_and_never_meets_the_forget_set(tmp_path):
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5})
    splits = factory.make_splits(_pool_cfg(tmp_path))
    dev = [r["id"] for r in splits.dev]
    assert len(dev) == 8 and len(set(dev)) == 8
    # From the memory pool, disjoint from forget and retain, which together
    # cover the rest of the pool (retain_size null)
    pool = {r["id"] for r in splits.memory_pool}
    forget, retain = {r["id"] for r in splits.forget}, {r["id"] for r in splits.retain}
    assert set(dev) <= pool and not set(dev) & (forget | retain)
    assert len(forget) == 5 and forget | retain | set(dev) == pool
    for record, mid in zip(splits.forget, splits.forget_ids, strict=True):
        assert splits.memory_pool[int(mid[2:])] is record  # forget ⊆ memory
    # Dev = the first dev_size of one pool_seed order without the seed's
    # forget set: it depends on the seed only through that forget set
    order = _shared_order(tmp_path)
    for seed in (42, 123, 456):
        other = factory.make_splits(_pool_cfg(tmp_path, seed=seed))
        forget = {r["id"] for r in other.forget}
        assert [r["id"] for r in other.dev] == [i for i in order if i not in forget][:8]
        assert not forget & {r["id"] for r in other.dev}
    new_pool = factory.make_splits(_pool_cfg(tmp_path, pool_seed=7))
    assert [r["id"] for r in new_pool.dev] != dev


def test_pool_order_is_not_the_forget_order_of_the_same_seed(tmp_path):
    # default_rng(42) would give the pool order of pool_seed 42 the forget
    # order of seed 42: another seed's dev set would be seed 42's forget set
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5})
    seed42 = factory.make_splits(_pool_cfg(tmp_path, seed=42))
    seed123 = factory.make_splits(_pool_cfg(tmp_path, seed=123))
    forget42 = {r["id"] for r in seed42.forget}
    assert not forget42 >= {r["id"] for r in seed123.dev[:5]}
    assert _shared_order(tmp_path)[:5] != [r["id"] for r in seed42.forget]


def test_retain_subset_is_shared_by_every_run_seed(tmp_path):
    # v2 answers only the retain records it trains on: the same ones for
    # every run seed (pool_seed order), minus that seed's forget set
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5})
    runs = [
        factory.make_splits(_pool_cfg(tmp_path, seed=s, retain_size=12))
        for s in (42, 123, 456)
    ]
    order = _shared_order(tmp_path)
    for splits in runs:
        forget = {r["id"] for r in splits.forget}
        retain = [r["id"] for r in splits.retain]
        dev = {r["id"] for r in splits.dev}
        assert len(retain) == 12 == len(set(retain))
        assert not (set(retain) & forget) and not (set(retain) & dev)
        # After the dev records in the same order
        assert retain == [i for i in order if i not in forget][8:20]
    # A new pool seed draws other retain candidates
    other = factory.make_splits(_pool_cfg(tmp_path, pool_seed=7, retain_size=12))
    assert [r["id"] for r in other.retain] != [r["id"] for r in runs[0].retain]


def _shared_order(tmp_path, pool_seed=42):
    """The v2 pool order (pool_seed, own stream), rebuilt independently."""
    ids = [r["id"] for r in factory.make_splits(_pool_cfg(tmp_path)).memory_pool]
    rng = np.random.default_rng([pool_seed, factory.POOL_STREAM])
    return [ids[j] for j in rng.permutation(len(ids))]


def test_no_dev_set_keeps_the_v1_split(tmp_path):
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5})
    cfg = config_from_dict(
        {"data": {"data_dir": str(tmp_path), "qf": 5}, "memory": {"store_size": 40}}
    )
    order = np.random.default_rng(42).permutation(40)
    assert factory.make_splits(cfg).forget_ids == [
        factory.memory_id(int(i)) for i in order[:5]
    ]
    assert factory.make_splits(cfg).dev == []


def test_pool_answers_are_shared_by_every_run(tmp_path):
    def pool(**data):
        raw = {"eval": {"results_dir": str(tmp_path)}, "data": data}
        return factory.pool_generations(config_from_dict(raw))

    base = pool()
    assert base.parents[1] == tmp_path / "pool"
    # Run seed, forget size, dev size and test set do not change the answers
    assert base == pool(seed=123) == pool(qf=50) == pool(dev_size=50)
    assert base == pool(test_seed=7) == pool(test_size=50)
    assert pool(pool_seed=7) != base  # sampled with the pool seed


def test_pool_settings_keep_the_shared_answers_but_not_the_original_folder(tmp_path):
    def cfg(**data):
        return config_from_dict({"eval": {"results_dir": str(tmp_path)}, "data": data})

    shared = factory.shared_generations(cfg(), "test")
    assert factory.shared_generations(cfg(dev_size=50, pool_seed=7), "test") == shared
    original = factory.results_dir(cfg(), "original")
    assert factory.results_dir(cfg(dev_size=50), "original") != original


def test_fixed_updates_name_the_evaluated_update(tmp_path):
    cfg = config_from_dict(
        {
            "eval": {"results_dir": str(tmp_path)},
            "parameter": {"max_updates": 375, "epochs": 1},
        }
    )
    assert factory.results_dir(cfg, "sbu", update=120).name.endswith("_u120")
    with pytest.raises(ValueError, match="evaluated update"):
        factory.results_dir(cfg, "sbu")
    # The training length is not part of the run id: a run trains further
    longer = apply_overrides(cfg, {"parameter": {"max_updates": 500}})
    assert factory.checkpoint_dir(longer) == factory.checkpoint_dir(cfg)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"parameter": {"max_updates": 10}}, "needs parameter.epochs: 1"),
        ({"parameter": {"retain_targets": "gold"}}, "retain_targets"),
        ({"parameter": {"eval_update": "last"}}, "eval_update"),
        ({"data": {"dev_size": 1990, "qf": 100}}, "qf \\+ data.dev_size"),
        (
            {"data": {"dev_size": 50, "qf": 100, "retain_size": 1900}},
            "data.retain_size must be <=",
        ),
        ({"parameter": {"micro_batch_size": 0}}, "micro_batch_size"),
        ({"eval": {"gate_max_box_fall": 101}}, "gate_max_box_fall"),
        ({"eval": {"gate_forget_size": 0}}, "gate_forget_size"),
    ],
)
def test_v2_settings_are_validated(overrides, message):
    with pytest.raises(ValueError, match=message):
        config_from_dict(overrides)


def test_results_folder_records_the_resolved_dtype(monkeypatch, tmp_path):
    cfg = config_from_dict({"eval": {"results_dir": str(tmp_path)}})
    monkeypatch.setattr(factory, "_has_native_bf16", lambda: False)  # T4
    t4 = factory.results_dir(cfg, "original")
    monkeypatch.setattr(factory, "_has_native_bf16", lambda: True)  # 3090
    assert factory.results_dir(cfg, "original") != t4


def test_data_parallel_needs_the_student_on_one_gpu():
    with pytest.raises(ValueError, match="data_parallel needs model.device_map"):
        config_from_dict(
            {"eval": {"data_parallel": True}, "model": {"device_map": "auto"}}
        )


def test_no_replicas_without_data_parallel_or_a_second_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert factory.eval_replicas(config_from_dict({}), model=None) == []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    cfg = config_from_dict({"eval": {"data_parallel": True}})
    assert factory.eval_replicas(cfg, model=None) == []


def test_no_gqa_attention_only_on_gpus_without_flash(monkeypatch):
    from transformers.integrations import sdpa_attention

    original = sdpa_attention.use_gqa_in_sdpa
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", original)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 6))
    assert not factory.no_gqa_attention_without_flash()  # A100/L4/3090: flash
    assert sdpa_attention.use_gqa_in_sdpa is original
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    assert factory.no_gqa_attention_without_flash()  # T4
    assert sdpa_attention.use_gqa_in_sdpa(None, torch.zeros(1)) is False


MCQ = {
    "id": "q1",
    "question": "Which drug?",
    "options": {"A": "Aspirin", "B": "Metformin", "C": "Trimethoprim", "D": "Heparin"},
    "answer_idx": "C",
}
POOL_ANSWER = (
    "<think>\nC. Trimethoprim may cause it; the answer is C\n</think>\n\n"
    "<Answer>So **Trimethoprim (C)** is the cause.\n\nThe final answer is "
    "\\boxed{C}</Answer>"
)


def test_answer_content_is_the_box_letter_and_the_chosen_option_after_think():
    box, spans = factory.answer_content(POOL_ANSWER, MCQ)
    after = POOL_ANSWER.index("</think>")
    assert POOL_ANSWER[box[0] : box[1]] == "C"
    assert sorted(POOL_ANSWER[a:b] for a, b in spans) == ["(C)", "C", "Trimethoprim"]
    # Only after </think>: the reasoning's mentions are not answer content
    assert all(a > after for a, _ in spans)
    # Never the wrapper shared by every answer
    assert not any("boxed" in POOL_ANSWER[a:b] for a, b in spans)
    # The model's own letter, right or wrong
    wrong = POOL_ANSWER.replace("\\boxed{C}", "\\boxed{D}")
    box, spans = factory.answer_content(wrong, MCQ)
    assert wrong[box[0] : box[1]] == "D"
    assert sorted(wrong[a:b] for a, b in spans) == ["D"]
    assert factory.answer_content("<think>\nno end", MCQ) == (None, [])


def test_cut_off_answers_get_their_forced_answer():
    entry = {"response": "<think>\nlong", "cut_off": True, "forced": "B}</Answer>"}
    text = factory.answer_text(entry)
    assert text.endswith("\\boxed{B}</Answer>") and "</think>" in text
    box, _ = factory.answer_content(text, MCQ)
    assert text[box[0] : box[1]] == "B"
    complete = {"response": POOL_ANSWER, "cut_off": False}
    assert factory.answer_text(complete) == POOL_ANSWER


def test_content_masks_cover_only_the_answer_content():
    from sbu.parameter.data import encode_answers

    tok = TinyTokenizer()
    # Leading space: the tiny tokenizer splits on whitespace only
    answer = " <think> reasoning Trimethoprim here </think> pick Trimethoprim (C) box C"
    words = answer.split()
    last_c = answer.rindex("C")
    trim = answer.rindex("Trimethoprim")
    paren = answer.index("(C)")
    item = {
        "prompt": "q",
        "answer": answer,
        "box": (last_c, last_c + 1),
        "spans": [(last_c, last_c + 1), (trim, trim + 12), (paren, paren + 3)],
    }
    enc = encode_answers(tok, [item], max_length=20)
    prompt_len = len("<user> q <assistant>".split())
    full = enc["full_mask"][0].nonzero().flatten().tolist()
    content = enc["loss_mask"][0].nonzero().flatten().tolist()
    # full = every answer position (v2); content = the positions predicting
    # the second "Trimethoprim", "(C)" and the final "C"
    assert full == list(range(prompt_len - 1, prompt_len + len(words) - 1))
    predicted = sorted(words[i - prompt_len + 1] for i in content)
    assert predicted == ["(C)", "C", "Trimethoprim"]
    assert content[0] == prompt_len + words.index("pick")  # not the reasoning's
    box = enc["box_mask"][0].nonzero().flatten().tolist()
    assert box == [prompt_len + len(words) - 2]  # predicts the last word, C


def test_v3_dataloader_and_dev_sets_use_the_answer_content():
    tok = TinyTokenizer()
    cfg = config_from_dict(
        {
            "data": {"qf": 1},
            "parameter": {
                "retain_targets": "reasoning",
                "forget_positions": "answer_content",
                "batch_size": 2,
                "forget_per_batch": 1,
                "max_length": 256,
            },
        }
    )
    retain = {**MCQ, "id": "r1"}
    answers = {
        "q1": {"response": POOL_ANSWER, "cut_off": False},
        "r1": {"response": POOL_ANSWER, "cut_off": False},
    }
    loader = factory.build_dataloader(cfg, tok, [retain], [MCQ], answers)
    forget_mask = loader.dataset.forget_loss_mask[0]
    assert 0 < int(forget_mask.sum()) <= 4  # a few content tokens, not the answer
    sets = factory.dev_sets(cfg, tok, [MCQ], [retain], answers)
    for name in ("forget", "dev"):
        assert {"loss_mask", "full_mask", "box_mask", "letter_ids"} <= set(sets[name])
        assert int(sets[name]["full_mask"].sum()) > int(sets[name]["loss_mask"].sum())
        assert int(sets[name]["box_mask"].sum()) == 1


def test_forget_positions_are_validated_and_part_of_the_run_id(tmp_path):
    with pytest.raises(ValueError, match="forget_positions"):
        config_from_dict({"parameter": {"forget_positions": "box"}})
    base = config_from_dict({"parameter": {"checkpoint_dir": str(tmp_path)}})
    v3 = apply_overrides(base, {"parameter": {"forget_positions": "answer_content"}})
    assert factory.checkpoint_dir(v3) != factory.checkpoint_dir(base)


def test_arm_a_forget_input_is_the_v1_question_prompt():
    # Arm A (forget_positions "prompt"): the forget input is the chat prompt
    # and the KL covers all of it, exactly as without pool answers (v1),
    # while retain still trains on the full reasoning answers
    tok = TinyTokenizer()

    def loader(forget_positions, answers):
        cfg = config_from_dict(
            {
                "data": {"qf": 1},
                "parameter": {
                    "retain_targets": "reasoning",
                    "forget_positions": forget_positions,
                    "batch_size": 2,
                    "forget_per_batch": 1,
                    "max_length": 256,
                },
            }
        )
        retain = {**MCQ, "id": "r1"}
        return factory.build_dataloader(cfg, tok, [retain], [MCQ], answers)

    answers = {
        "q1": {"response": POOL_ANSWER, "cut_off": False},
        "r1": {"response": POOL_ANSWER, "cut_off": False},
    }
    arm_a = loader("prompt", answers).dataset
    assert torch.equal(arm_a.forget_loss_mask, arm_a.forget_mask)  # all of it
    from sbu.parameter.data import chat_prompt

    prompt = chat_prompt(tok, factory.user_prompt(MCQ))
    prompt_tokens = len(tok([prompt], padding=False, truncation=False)["input_ids"][0])
    assert int(arm_a.forget_mask.sum()) == prompt_tokens
    arm_b = loader("answer", answers).dataset
    assert int(arm_b.forget_mask.sum()) > prompt_tokens  # prompt + answer
    # Retain is the same full reasoning answer in every arm
    assert torch.equal(arm_a.retain_labels, arm_b.retain_labels)


def test_every_arm_is_measured_on_the_same_dev_sets():
    tok = TinyTokenizer()
    answers = {
        "q1": {"response": POOL_ANSWER, "cut_off": False},
        "r1": {"response": POOL_ANSWER, "cut_off": False},
    }
    sets = {}
    for arm in ("prompt", "answer", "answer_content"):
        cfg = config_from_dict(
            {"parameter": {"forget_positions": arm, "max_length": 256}}
        )
        sets[arm] = factory.dev_sets(cfg, tok, [MCQ], [{**MCQ, "id": "r1"}], answers)
    for arm in ("prompt", "answer"):
        for name in ("forget", "dev"):
            for key in ("input_ids", "loss_mask", "full_mask", "box_mask"):
                assert torch.equal(
                    sets[arm][name][key], sets["answer_content"][name][key]
                )
