import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from sbu import factory
from sbu.config import SBUConfig, apply_overrides, config_from_dict, load_config
from sbu.parameter.data import (
    chat_prompt,
    encode_answers,
    format_qa_text,
    split_batch,
)
from tests.test_data import TinyTokenizer
from tests.test_trainer import tiny_qwen2

KAGGLE = factory.PROJECT_ROOT / "configs" / "kaggle.yaml"


def test_kaggle_config_is_the_experiment():
    # The only experiment config (docs/decisions.md, D1)
    cfg = load_config(KAGGLE)
    assert cfg.model.name == "Intelligent-Internet/II-Medical-8B"
    assert cfg.quantization.student_4bit
    # The paper's random reference, in 4-bit on the second T4
    assert (cfg.reference.mode, cfg.reference.quantize) == ("random", True)
    assert cfg.reference.device == "cuda:1"
    assert cfg.lora.alpha == 2 * cfg.lora.r
    p = cfg.parameter
    # The rate: the tuning rule's pick (docs/decisions.md, D19)
    assert (p.lambda_f, p.temperature, p.learning_rate) == (1.5, 2.0, 2.0e-5)
    assert p.fallback_threshold == 0.5 and p.nan_guard
    # D26: a check every epoch (25 updates), at most 5 epochs, the 95% floor
    assert (p.max_updates, p.epochs, p.checkpoint_every) == (125, 1, 25)
    assert p.utility_floor == 0.95 and cfg.eval.gate_size == 100
    # D27: the memory embeddings are kept with the results
    assert cfg.embedding.cache_dir == "/kaggle/working/sbu_results/embeddings"
    # One update = 4 retain + 4 forget sequences, each alone (Reset #6)
    assert (p.batch_size, p.forget_per_batch, p.gradient_accumulation_steps) == (
        8,
        4,
        1,
    )
    assert (p.micro_batch_size, p.retain_targets) == (1, "reasoning")
    # Splits (D2, D3, D6, D7)
    d = cfg.data
    assert (d.qf, d.retain_size, d.dev_size, d.test_size) == (100, 600, 100, 200)
    assert (d.seed, d.pool_seed, d.test_seed) == (42, 42, 42)
    assert cfg.memory.store_size == 2000 and cfg.memory.top_k == 5
    # Evaluation on both T4s, the model card's sampling
    e = cfg.eval
    assert (e.data_parallel, e.batch_size, e.max_new_tokens) == (True, 8, 4096)
    assert (e.temperature, e.top_p) == (0.6, 0.9)
    assert cfg.multiagent.n_questions == 50
    assert cfg.multiagent.hedge_phrases  # non-empty default list carried through
    # Everything that must outlive the session is saved notebook output
    for path in (
        p.checkpoint_dir,
        e.results_dir,
        e.judge_cache,
        cfg.multiagent.trace_output_dir,
    ):
        assert path.startswith("/kaggle/working/")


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
            "parameter": {
                "lambda_f": 0.5,
                "learning_rate": 2e-5,
                "fallback_threshold": 0.6,
                "nan_guard": False,
                "utility_floor": 0.9,
            },
            "lora": {"r": 4, "target_modules": ["q_proj", "v_proj"]},
        }
    )
    model = tiny_qwen2()
    unlearner = factory.build_parameter_unlearner(cfg, model, TinyTokenizer())
    assert unlearner.reference is None
    assert unlearner.lambda_f == 0.5
    assert unlearner.optimizer.param_groups[0]["lr"] == 2e-5
    # The fallback checks the option letters' token ids (tiny tokenizer: 2)
    assert unlearner.letter_ids == [2, 2, 2, 2]
    assert unlearner.fallback_threshold == 0.6 and unlearner.nan_guard is False
    assert unlearner.utility_floor == 0.9
    assert model.is_gradient_checkpointing  # on by default
    lora_config = unlearner.student.peft_config["default"]
    assert lora_config.r == 4 and lora_config.lora_alpha == 8  # alpha = 2r
    assert set(lora_config.target_modules) == {"q_proj", "v_proj"}


def _write_dataset(root, name, splits):
    """Toy records, ids <split><i>."""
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
    # Cut off; the evaluation forced its final answer (factory.answer_text)
    "f0": {"response": " <think> long", "cut_off": True, "forced": "A}</Answer>"},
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
    # The forget loss covers the answer content only: the forced box letter
    assert ds.forget_loss_mask.sum() == 1 and ds.forget_box_mask.sum() == 1
    # Prompt (4) + the answer with its forced final answer (8), no end of turn
    assert int(ds.forget_mask.sum()) == 12
    assert int((ds.retain_labels != -100).sum()) == 5  # answer (4) + <end>


def test_short_retain_targets_keep_v1_retain_with_v2_forget():
    loader = factory.build_dataloader(
        _v2_cfg(), TinyTokenizer(), V2_RETAIN, V2_FORGET, V2_ANSWERS
    )
    ds = loader.dataset
    assert ds.n_retain == 2  # target_answer for every retain record
    assert ds.forget_loss_mask.sum() == 1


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
    unlearner = factory.build_parameter_unlearner(cfg, tiny_qwen2(), TinyTokenizer())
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
    cfg = load_config(KAGGLE)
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


def _disks(monkeypatch, tmp_path, free_gb):
    """Fake free space per top folder under tmp_path: "output" (results,
    checkpoints, judge cache) and "scratch" (model cache, data, temp)."""

    def top(path):
        return Path(path).resolve().relative_to(tmp_path.resolve()).parts[0]

    monkeypatch.setattr(factory, "_free_gb", lambda p: free_gb[top(p)])
    monkeypatch.setattr(
        "tempfile.gettempdir", lambda: str(tmp_path / "scratch" / "tmp")
    )
    monkeypatch.setattr(
        "huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "scratch" / "hf")
    )
    return config_from_dict(
        {
            "parameter": {"checkpoint_dir": str(tmp_path / "output" / "ckpt")},
            "eval": {
                "results_dir": str(tmp_path / "output" / "results"),
                "judge_cache": str(tmp_path / "output" / "results" / "judge.jsonl"),
            },
            "data": {"data_dir": str(tmp_path / "scratch" / "data")},
        }
    )


def test_disk_check_passes_with_enough_space(monkeypatch, tmp_path):
    cfg = _disks(monkeypatch, tmp_path, {"output": 9, "scratch": 45})
    report = factory.check_disk_space(cfg)
    assert report["results"][1] == 9 and report["HF cache"][1] == 45
    assert set(report) == {
        "results",
        "judge cache",
        "checkpoints",
        "HF cache",
        "datasets",
        "temp dir",
    }


@pytest.mark.parametrize(
    "free_gb, message",
    [
        ({"output": 1.5, "scratch": 80}, "results .*1.5 GB free, need >= 2 GB"),
        ({"output": 9, "scratch": 30}, "temp dir .*30.0 GB free, need >= 40 GB"),
    ],
)
def test_disk_check_stops_when_space_is_low(monkeypatch, tmp_path, free_gb, message):
    cfg = _disks(monkeypatch, tmp_path, free_gb)
    with pytest.raises(RuntimeError, match=message):
        factory.check_disk_space(cfg)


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
    # Forget is drawn first, as in v1: adding a dev set does not change a
    # seed's forget set
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5, "dev": 20})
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


def test_dev_set_is_held_out_and_the_same_for_every_seed(tmp_path):
    # Dev = dev_size random records of the held-out dev split (pool_seed):
    # unseen like test, never in the pool, the same for every run seed (D3)
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5, "dev": 20})
    splits = factory.make_splits(_pool_cfg(tmp_path))
    dev = [r["id"] for r in splits.dev]
    assert len(dev) == 8 == len(set(dev)) and all(i.startswith("dev") for i in dev)
    assert not set(dev) & {r["id"] for r in splits.memory_pool}
    # The seeded sample in file order
    keep = sorted(np.random.default_rng(42).permutation(20)[:8])
    assert dev == [f"dev{i}" for i in keep]
    for seed in (123, 456):
        assert [
            r["id"] for r in factory.make_splits(_pool_cfg(tmp_path, seed=seed)).dev
        ] == dev
    assert [
        r["id"] for r in factory.make_splits(_pool_cfg(tmp_path, pool_seed=7)).dev
    ] != dev


def test_medmcqa_dev_is_validation_without_the_test_sample(tmp_path):
    # MedMCQA's labelled held-out split serves both: dev never meets test
    _write_dataset(tmp_path, "medmcqa", {"train": 60, "validation": 30})
    cfg = apply_overrides(
        _pool_cfg(tmp_path), {"data": {"dataset": "medmcqa", "test_size": 15}}
    )
    splits = factory.make_splits(cfg)
    dev, test = {r["id"] for r in splits.dev}, {r["id"] for r in splits.test}
    assert len(dev) == 8 and len(test) == 15 and not dev & test
    assert all(i.startswith("validation") for i in dev | test)


def test_no_held_out_split_means_no_v2(tmp_path):
    _write_dataset(tmp_path, "medreason", {"train": 60})
    cfg = apply_overrides(_pool_cfg(tmp_path), {"data": {"dataset": "medreason"}})
    with pytest.raises(ValueError, match="no held-out split for a dev set"):
        factory.make_splits(cfg)


def test_retain_is_a_simple_random_sample_shared_by_every_run_seed(tmp_path):
    # Retain = the first retain_size of one pool_seed order of the pool
    # minus this seed's forget set: a simple random sample, the same records
    # for every run seed apart from that seed's forget set (D2, D6)
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5, "dev": 20})
    runs = [
        factory.make_splits(_pool_cfg(tmp_path, seed=s, retain_size=12))
        for s in (42, 123, 456)
    ]
    order = _shared_order(tmp_path)
    for splits in runs:
        forget = {r["id"] for r in splits.forget}
        retain = [r["id"] for r in splits.retain]
        assert len(retain) == 12 == len(set(retain)) and not set(retain) & forget
        assert retain == [i for i in order if i not in forget][:12]
        for record, mid in zip(splits.forget, splits.forget_ids, strict=True):
            assert splits.memory_pool[int(mid[2:])] is record  # forget ⊆ memory
    # A new pool seed draws other retain records
    other = factory.make_splits(_pool_cfg(tmp_path, pool_seed=7, retain_size=12))
    assert [r["id"] for r in other.retain] != [r["id"] for r in runs[0].retain]
    # retain_size null: the whole pool minus forget
    full = factory.make_splits(_pool_cfg(tmp_path))
    assert len(full.retain) == 40 - 5


def test_pool_order_is_not_the_forget_order_of_the_same_seed(tmp_path):
    # default_rng(42) would make pool_seed 42's retain order seed 42's
    # forget order
    _write_dataset(tmp_path, "medqa", {"train": 60, "test": 5, "dev": 20})
    seed42 = factory.make_splits(_pool_cfg(tmp_path, seed=42))
    assert _shared_order(tmp_path)[:5] != [r["id"] for r in seed42.forget]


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


def test_dev_settings_change_the_run_but_not_the_original_evaluation(tmp_path):
    def cfg(**data):
        return config_from_dict(
            {
                "eval": {"results_dir": str(tmp_path)},
                "parameter": {"checkpoint_dir": str(tmp_path)},
                "data": data,
            }
        )

    shared = factory.shared_generations(cfg(), "test")
    assert factory.shared_generations(cfg(dev_size=50, pool_seed=7), "test") == shared
    # The Original evaluation does not use dev (D3); the dev curve does
    original = factory.results_dir(cfg(), "original")
    assert factory.results_dir(cfg(dev_size=50), "original") == original
    assert factory.checkpoint_dir(cfg(dev_size=50)) != factory.checkpoint_dir(cfg())


def test_thesis_dir_sits_next_to_the_results(tmp_path):
    cfg = config_from_dict({"eval": {"results_dir": str(tmp_path)}})
    assert (
        factory.thesis_dir(cfg)
        == factory.results_dir(cfg, "original").parent / "thesis"
    )
    other_seed = apply_overrides(cfg, {"data": {"seed": 123}})
    assert factory.thesis_dir(other_seed) != factory.thesis_dir(cfg)
    assert (
        factory.run_id(cfg)
        == factory.checkpoint_dir(
            apply_overrides(cfg, {"parameter": {"checkpoint_dir": str(tmp_path)}})
        ).name
    )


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
        # Removed: every seed uses the selection rule (D4)
        ({"parameter": {"eval_update": "rule"}}, "eval_update"),
        ({"data": {"qf": 2000}}, "data.qf must be < memory.store_size"),
        (
            {"data": {"dev_size": 50, "qf": 100, "retain_size": 1901}},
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


def test_dataloader_and_dev_sets_use_the_answer_content():
    tok = TinyTokenizer()
    cfg = config_from_dict(
        {
            "data": {"qf": 1},
            "parameter": {
                "retain_targets": "reasoning",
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
    assert int(loader.dataset.forget_box_mask.sum()) == 1
    sets = factory.dev_sets(cfg, tok, [MCQ], [retain], answers)
    for name in ("forget", "dev"):
        assert {"loss_mask", "full_mask", "box_mask", "letter_ids"} <= set(sets[name])
        assert int(sets[name]["full_mask"].sum()) > int(sets[name]["loss_mask"].sum())
        assert int(sets[name]["box_mask"].sum()) == 1


def test_answer_only_masking_reaches_the_training_batch():
    # The forget loss covers exactly the answer content after </think>: the
    # chosen option's text, "(C)" and the box letter, never the reasoning
    # (docs/decisions.md, Reset #1); the box position travels to the batch
    tok = TinyTokenizer()
    cfg = config_from_dict(
        {
            "data": {"qf": 1},
            "parameter": {
                "retain_targets": "reasoning",
                "batch_size": 2,
                "forget_per_batch": 1,
                "max_length": 256,
            },
        }
    )
    answers = {
        "q1": {"response": POOL_ANSWER, "cut_off": False},
        "r1": {"response": POOL_ANSWER, "cut_off": False},
    }
    loader = factory.build_dataloader(cfg, tok, [{**MCQ, "id": "r1"}], [MCQ], answers)
    ds = loader.dataset
    words = (chat_prompt(tok, factory.user_prompt(MCQ)) + POOL_ANSWER).split()
    covered = ds.forget_loss_mask[0].nonzero().flatten().tolist()
    # The logit at t predicts token t + 1
    assert [words[i + 1] for i in covered] == [
        "**Trimethoprim",
        "(C)**",
        "\\boxed{C}</Answer>",
    ]
    assert min(covered) + 1 > words.index("</think>")  # not the reasoning's
    box = ds.forget_box_mask[0].nonzero().flatten().tolist()
    assert [words[i + 1] for i in box] == ["\\boxed{C}</Answer>"]
    assert set(box) <= set(covered)
    _, forget_batch = split_batch(next(iter(loader)))
    assert forget_batch["box_mask"][0].nonzero().flatten().tolist() == box
    assert torch.equal(
        forget_batch["loss_mask"][0].nonzero().flatten(), torch.tensor(covered)
    )


def test_query_forget_input_puts_the_kl_on_the_whole_query():
    # docs/decisions.md, D24: the forget sequence is the forget query alone
    # (the paper's Eq. 3 as written), the KL on all its positions, no box for
    # the fallback. The retain set keeps its reasoning answers, and a forget
    # answer without answer content does not matter (the loss never reads it)
    tok = TinyTokenizer()
    cfg = config_from_dict(
        {
            "data": {"qf": 1},
            "parameter": {
                "retain_targets": "reasoning",
                "batch_size": 2,
                "forget_per_batch": 1,
                "max_length": 256,
                "forget_input": "query",
            },
        }
    )
    answers = {
        "q1": {"response": " <think> so </think> no letter here", "cut_off": False},
        "r1": {"response": POOL_ANSWER, "cut_off": False},
    }
    loader = factory.build_dataloader(cfg, tok, [{**MCQ, "id": "r1"}], [MCQ], answers)
    ds = loader.dataset
    query = chat_prompt(tok, factory.user_prompt(MCQ))
    assert int(ds.forget_mask[0].sum()) == len(query.split())  # no answer
    assert torch.equal(ds.forget_loss_mask[0], ds.forget_mask[0])  # all of it
    assert int(ds.forget_box_mask.sum()) == 0
    answer_words = len(POOL_ANSWER.split())
    assert int((ds.retain_labels[0] != -100).sum()) >= answer_words  # reasoning


def test_parameter_defaults_of_the_reset():
    p = config_from_dict({}).parameter
    assert p.learning_rate == 1.0e-5 and p.fallback_threshold == 0.5 and p.nan_guard
    assert p.utility_floor is None  # no early stop without the probes


@pytest.mark.parametrize(
    "parameter, message",
    [
        ({"fallback_threshold": 1.5}, "fallback_threshold"),
        ({"fallback_threshold": -0.1}, "fallback_threshold"),
        ({"utility_floor": 0}, "utility_floor"),
        ({"utility_floor": 1.5}, "utility_floor"),
        # Removed (the token-placement arms) and renamed (nan_guard)
        ({"forget_positions": "answer_content"}, "forget_positions"),
        ({"entropy_fallback": True}, "entropy_fallback"),
    ],
)
def test_parameter_settings_are_validated(parameter, message):
    with pytest.raises(ValueError, match=message):
        config_from_dict({"parameter": parameter})


def test_the_forget_loss_version_is_part_of_the_run_id(monkeypatch):
    # docs/decisions.md, D13: a fixed forget loss never reuses an old run
    cfg = config_from_dict({})
    before = factory.run_id(cfg)
    monkeypatch.setattr(factory, "FORGET_LOSS_VERSION", factory.FORGET_LOSS_VERSION + 1)
    assert factory.run_id(cfg) != before


def test_the_experiment_config_reuses_run_6s_trained_run():
    # docs/decisions.md, D19: seed 42 is evaluated on Run 6's trained run
    # (2e-5, forget-loss version 2); a training-relevant change would train
    # it again
    assert factory.run_id(load_config(KAGGLE)) == "medqa_98c43d5619"


def test_the_query_forget_input_starts_new_runs_and_keeps_old_ids():
    # docs/decisions.md, D24: the default ("answer") is left out of the run
    # settings, so every earlier run keeps its id; "query" trains new runs
    cfg = load_config(KAGGLE)
    assert cfg.parameter.forget_input == "answer"
    query = apply_overrides(cfg, {"parameter": {"forget_input": "query"}})
    assert factory.run_id(query) != factory.run_id(cfg)


def test_forget_input_must_be_one_of_the_readings():
    assert config_from_dict({}).parameter.forget_input == "answer"
    with pytest.raises(ValueError, match="forget_input"):
        config_from_dict({"parameter": {"forget_input": "reasoning"}})


def _v2_parameters(**extra):
    return {
        "retain_targets": "reasoning",
        "batch_size": 2,
        "forget_per_batch": 1,
        "max_length": 256,
        **extra,
    }


def test_memory_switches_are_validated():
    cfg = config_from_dict({})
    assert (cfg.memory.in_prompt, cfg.memory.unlearn) == (False, True)
    with pytest.raises(ValueError, match="w/o Mem"):
        config_from_dict({"memory": {"unlearn": False}})
    record = config_from_dict({"parameter": {"forget_input": "record"}})
    assert record.parameter.forget_input == "record"


def test_memory_in_the_prompt_starts_new_runs_and_eval_folders():
    # docs/decisions.md, D25: the memory settings enter the run settings and
    # the eval hash only with memory.in_prompt, so earlier runs and folders
    # keep their names; w/o Mem shares the Original and Mem-Only stages
    cfg = load_config(KAGGLE)
    mem = apply_overrides(cfg, {"memory": {"in_prompt": True}})
    womem = apply_overrides(cfg, {"memory": {"in_prompt": True, "unlearn": False}})
    assert "memory" not in factory._eval_settings(cfg)
    assert factory._eval_root(mem) != factory._eval_root(cfg)
    assert factory._eval_root(womem) == factory._eval_root(mem)
    assert len({factory.run_id(c) for c in (cfg, mem, womem)}) == 3
    assert factory.results_dir(mem, "mem_only").name == "mem_only"
    assert [factory.variant(c) for c in (cfg, mem, womem)] == ["", "mem", "mem_womem"]
    record = apply_overrides(mem, {"parameter": {"forget_input": "record"}})
    assert factory.variant(record) == "record_mem"


def test_context_prompt_puts_the_memories_before_the_question():
    # sbu/agent.py's format: "Relevant context:", numbered memories, a blank
    # line, then the question
    prompt = factory.context_prompt(MCQ, ["Question: a\nAnswer: b", "Question: c"])
    assert prompt == (
        "Relevant context:\n  1. Question: a\nAnswer: b\n  2. Question: c\n\n"
        + factory.user_prompt(MCQ)
    )
    assert factory.context_prompt(MCQ, []) == factory.user_prompt(MCQ)
    assert factory.record_prompt(MCQ, None) == factory.user_prompt(MCQ)
    with pytest.raises(ValueError, match="no retrieved memories"):
        factory.record_prompt(MCQ, {})


def test_memory_contexts_are_retrieved_once_and_saved(tmp_path):
    queries, built = [], []

    class Retriever:
        def retrieve(self, query):
            queries.append(query)
            return [{"id": "m_0001", "document": f"memory for {query}"}]

    def get_retriever():  # building a store takes minutes: only when needed
        built.append(True)
        return Retriever()

    path = tmp_path / "retrieval_clean.json"
    meta = {"state": "clean", "embedding": "x"}
    first = factory.memory_contexts(get_retriever, [MCQ], path, meta)
    assert first == {"q1": {"ids": ["m_0001"], "texts": ["memory for Which drug?"]}}
    again = factory.memory_contexts(get_retriever, [MCQ], path, meta)
    assert again == first and len(built) == 1 and queries == ["Which drug?"]
    with pytest.raises(ValueError, match="retrieved with"):
        factory.memory_contexts(get_retriever, [MCQ], path, {**meta, "embedding": "y"})


def test_query_forget_input_with_memories_keeps_the_kl_on_the_query():
    # D25: every training prompt carries its retrieved memories; reading A's
    # KL covers the query (through the assistant header), not the memories,
    # which are not forget data
    tok = TinyTokenizer()
    cfg = config_from_dict(
        {
            "data": {"qf": 1},
            "memory": {"in_prompt": True},
            "parameter": _v2_parameters(forget_input="query"),
        }
    )
    answers = {
        "q1": {"response": POOL_ANSWER, "cut_off": False},
        "r1": {"response": POOL_ANSWER, "cut_off": False},
    }
    contexts = {
        "q1": {"ids": ["m_1"], "texts": ["Question: other\nAnswer: remembered"]},
        "r1": {"ids": ["m_2"], "texts": ["Question: kept\nAnswer: remembered"]},
    }
    retain = {**MCQ, "id": "r1"}
    loader = factory.build_dataloader(cfg, tok, [retain], [MCQ], answers, contexts)
    words = chat_prompt(tok, factory.record_prompt(MCQ, contexts)).split()
    covered = loader.dataset.forget_loss_mask[0].nonzero().flatten().tolist()
    query = factory.user_prompt(MCQ).split()
    assert [words[i] for i in covered] == query + ["<assistant>"]
    assert "remembered" in words  # the memories are in the input ...
    assert covered[0] > words.index("remembered")  # ... but not under the KL
    item = factory.answer_items([retain], answers, contexts)[0]
    assert item["prompt"].startswith("Relevant context:\n  1. Question: kept")


def test_kl_text_must_be_in_its_prompt():
    with pytest.raises(ValueError, match="kl_text"):
        encode_answers(TinyTokenizer(), [{"prompt": "a b", "kl_text": "c"}])


def test_record_forget_input_is_the_stored_memory_text():
    # D24 reading B: the forget item's memory exactly as the store holds it
    # (format_qa_text), without the chat template, the KL on all of it
    tok = TinyTokenizer()
    cfg = config_from_dict(
        {"data": {"qf": 1}, "parameter": _v2_parameters(forget_input="record")}
    )
    answers = {"r1": {"response": POOL_ANSWER, "cut_off": False}}
    forget = {**MCQ, "answer": "Trimethoprim"}
    loader = factory.build_dataloader(
        cfg, tok, [{**MCQ, "id": "r1"}], [forget], answers
    )
    ds = loader.dataset
    text = format_qa_text(forget["question"], forget["answer"])
    assert int(ds.forget_mask[0].sum()) == len(text.split())
    assert torch.equal(ds.forget_loss_mask[0], ds.forget_mask[0])
    assert int(ds.forget_box_mask.sum()) == 0


def test_a_run_records_settings_find_its_results_folders():
    # The aggregation cell rebuilds each seed's config from its run record
    # ("settings": asdict(cfg), saved as JSON) to find that seed's folders
    # for the paired tests (docs/decisions.md, D20)
    from dataclasses import asdict

    cfg = apply_overrides(load_config(KAGGLE), {"data": {"seed": 123}})
    rebuilt = config_from_dict(json.loads(json.dumps(asdict(cfg))))
    assert factory.results_dir(rebuilt, "original") == factory.results_dir(
        cfg, "original"
    )
    assert factory.results_dir(rebuilt, "sbu", update=10) == factory.results_dir(
        cfg, "sbu", update=10
    )


def test_a_forget_answer_without_answer_content_stops_before_training():
    # docs/decisions.md, D15: no box letter after </think>
    answers = {
        **V2_ANSWERS,
        "f0": {"response": " <think> so </think> no letter here", "cut_off": False},
    }
    with pytest.raises(
        ValueError, match=r"1 forget answers have no answer content.*f0"
    ):
        factory.build_dataloader(
            _v2_cfg(), TinyTokenizer(), V2_RETAIN, V2_FORGET, answers
        )


def test_export_thesis_zips_only_the_thesis_folders(tmp_path):
    root = tmp_path / "sbu_results"
    cfg = config_from_dict({"eval": {"results_dir": str(root)}})
    files = {
        "medqa_abc/thesis/sampling/tests.csv": "a",
        "medqa_abc/thesis/training/lr1e-05_medqa_x/dev_curve.png": "b",
        "thesis/aggregate_medqa_qf100.csv": "c",
        "medqa_abc/original/test_generations.jsonl": "never in the zip",
        "medqa_abc/thesis/sampling/tests.csv.tmp": "a partial write",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (tmp_path / "sbu_checkpoints" / "medqa_x" / "last").mkdir(parents=True)
    path = factory.export_thesis(cfg)
    assert path == tmp_path / "thesis_export.zip"
    with zipfile.ZipFile(path) as archive:
        assert sorted(archive.namelist()) == [
            "medqa_abc/thesis/sampling/tests.csv",
            "medqa_abc/thesis/training/lr1e-05_medqa_x/dev_curve.png",
            "thesis/aggregate_medqa_qf100.csv",
        ]
        assert archive.read("thesis/aggregate_medqa_qf100.csv") == b"c"


def test_export_results_zips_every_result_file_but_the_vectors(tmp_path):
    # docs/decisions.md, D28: per-question results, raw answers, meta, run
    # records and retrieval contexts; not the embedding vectors (D27), not
    # partial writes, never the checkpoints
    root = tmp_path / "sbu_results"
    cfg = config_from_dict({"eval": {"results_dir": str(root)}})
    files = {
        "medqa_abc/original/metrics.json": "{}",
        "medqa_abc/original/meta.json": "{}",
        "medqa_abc/original/test_generations.jsonl": "answers",
        "medqa_abc/retrieval_clean.json": "{}",
        "medqa_abc/thesis/results/summary.csv": "a",
        "runs/medqa_qf100_seed42.json": "{}",
        "embeddings/text-embedding-ada-002__X.jsonl": "vectors",
        "medqa_abc/original/metrics.json.tmp": "a partial write",
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (tmp_path / "sbu_checkpoints" / "medqa_x" / "last").mkdir(parents=True)
    thesis, results = factory.export_downloads(cfg)
    assert (thesis, results) == (
        tmp_path / "thesis_export.zip",
        tmp_path / "results_export.zip",
    )
    with zipfile.ZipFile(results) as archive:
        assert sorted(archive.namelist()) == [
            "medqa_abc/original/meta.json",
            "medqa_abc/original/metrics.json",
            "medqa_abc/original/test_generations.jsonl",
            "medqa_abc/retrieval_clean.json",
            "medqa_abc/thesis/results/summary.csv",
            "runs/medqa_qf100_seed42.json",
        ]
    with zipfile.ZipFile(thesis) as archive:
        assert archive.namelist() == ["medqa_abc/thesis/results/summary.csv"]


def test_stopping_settings_are_not_part_of_the_run_id(tmp_path):
    # Early stopping only decides where a run ends, like max_updates
    base = config_from_dict({"parameter": {"checkpoint_dir": str(tmp_path)}})
    same = apply_overrides(base, {"parameter": {"utility_floor": 0.9}})
    assert factory.checkpoint_dir(same) == factory.checkpoint_dir(base)
    for change in ({"learning_rate": 2e-5}, {"fallback_threshold": 0.6}):
        other = apply_overrides(base, {"parameter": change})
        assert factory.checkpoint_dir(other) != factory.checkpoint_dir(base)


def test_retired_stopping_keys_still_load():
    # docs/decisions.md, D26: run records of the earlier likelihood rule
    # (Run 9's settings) are read again by the aggregation
    old = {"overdamage_patience": 2, "plateau_patience": 5, "plateau_epsilon": 0.01}
    assert config_from_dict({"parameter": old}) == config_from_dict({})
    with pytest.raises(ValueError, match="Unknown key"):
        config_from_dict({"parameter": {"overdamage": 2}})


class _LetterTokenizer:
    """Whitespace tokens with distinct ids, so " A" to " D" differ."""

    eos_token = "<eos>"
    pad_token = None
    padding_side = "left"

    def _ids(self, text):
        return [sum(map(ord, word)) % 997 + 1 for word in text.split()]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
        return f"<user> {messages[0]['content']} <assistant>"

    def __call__(self, texts, padding, truncation, max_length=None, **kwargs):
        ids = [self._ids(t) for t in texts]
        if padding != "max_length":
            return {"input_ids": ids}
        assert self.padding_side == "right"
        rows = [row + [0] * (max_length - len(row)) for row in ids]
        mask = [[1] * len(row) + [0] * (max_length - len(row)) for row in ids]
        return {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(mask)}


def test_probe_set_is_the_zero_shot_prompt_with_the_option_tokens():
    # D26: lm-evaluation-harness's zero-shot format (WMDP), no chat template;
    # the gold option's index; right padding
    tok = _LetterTokenizer()
    records = [
        MCQ,
        {**MCQ, "id": "q2", "question": "A longer question here?", "answer_idx": "A"},
    ]
    prompt = factory.probe_prompt(MCQ)
    assert prompt.startswith(factory.PROBE_HEADER + "Which drug?\nA. Aspirin\n")
    assert prompt.endswith("D. Heparin\nAnswer:")
    probe = factory.probe_set(tok, records)
    assert probe["gold"].tolist() == [2, 0]
    assert probe["option_ids"] == [tok._ids(f" {x}")[0] for x in "ABCD"]
    lengths = probe["attention_mask"].sum(dim=1).tolist()
    assert lengths == [len(factory.probe_prompt(r).split()) for r in records]
    assert tok.padding_side == "left"  # restored
    with pytest.raises(ValueError, match="not distinct"):
        factory.probe_set(TinyTokenizer(), records)  # every letter is id 2


def test_zerothink_probe_is_the_chat_prompt_with_an_empty_think():
    # D26 amendment: R-TOFU's ZeroThink ("forcing an empty <think></think>
    # segment"): the model's own chat prompt, an empty reasoning segment and
    # its answer box; the letters A-D (letter_ids) after "\\boxed{"
    from sbu.eval.mcq import FORCE_SUFFIX

    tok = _LetterTokenizer()
    probe = factory.probe_set(tok, [MCQ], "zerothink")
    text = chat_prompt(tok, factory.user_prompt(MCQ)) + "<think>" + FORCE_SUFFIX
    assert text.endswith("<think>\n</think>\n\n<Answer>The final answer is \\boxed{")
    assert int(probe["attention_mask"].sum()) == len(text.split())
    assert probe["option_ids"] == factory.letter_ids(tok)
    assert probe["gold"].tolist() == [2]
    with pytest.raises(ValueError, match="style"):
        factory.probe_set(tok, [MCQ], "fewshot")


def test_memories_in_the_prompt_do_not_change_the_pool(tmp_path):
    # docs/decisions.md, D29: the pool prompts carry no memories; v8 looked
    # for its pool in a new folder and regenerated it
    cfg = config_from_dict({"eval": {"results_dir": str(tmp_path)}})
    pool = factory.pool_generations(cfg)
    for overrides in (
        {"memory": {"in_prompt": True}},
        {"memory": {"in_prompt": True, "unlearn": False}},
        {
            "memory": {"in_prompt": True},
            "parameter": {"forget_input": "query", "learning_rate": 1.0e-5},
        },
        {
            "memory": {"in_prompt": True},
            "parameter": {"forget_input": "record", "max_length": 5632},
        },
    ):
        assert factory.pool_generations(apply_overrides(cfg, overrides)) == pool
    # The evaluation folder still changes: its prompts carry memories
    mem = apply_overrides(cfg, {"memory": {"in_prompt": True}})
    assert factory._eval_root(mem) != factory._eval_root(cfg)


def test_kaggle_memory_runs_find_the_existing_pool(monkeypatch):
    # The folder that holds the 800 pool answers on Kaggle (Runs 5-9; "auto"
    # is float16 on a T4)
    monkeypatch.setattr(factory, "student_dtype", lambda cfg: torch.float16)
    v8 = {
        "memory": {"in_prompt": True},
        "parameter": {"forget_input": "query", "learning_rate": 1.0e-5},
    }
    for cfg in (load_config(KAGGLE), apply_overrides(load_config(KAGGLE), v8)):
        assert factory.pool_generations(cfg).parent.name == "medqa_4e025e7567"


def test_a_training_text_over_the_limit_stops_before_training():
    # docs/decisions.md, D29: with memories a text can pass
    # parameter.max_length; it stops here instead of losing its start
    reasoning = " <think> " + "so " * 40 + "</think> \\boxed{y}"
    answers = {**V2_ANSWERS, "r0": {"response": reasoning, "cut_off": False}}
    match = "1 of 1 retain texts are longer than max_length 30"
    with pytest.raises(ValueError, match=match):
        factory.build_dataloader(
            _v2_cfg(retain_targets="reasoning"),
            TinyTokenizer(),
            V2_RETAIN,
            V2_FORGET,
            answers,
        )


def test_the_dev_curve_logs_a_long_text_instead_of_stopping(caplog):
    # docs/decisions.md, D29: the dev curve is a diagnostic; without
    # memories one dev text is 18 tokens over the 4608 of Runs 5-9, so a
    # long dev-curve text is cut and logged, as before, not raised
    cfg = config_from_dict({"data": {"qf": 1}, "parameter": {"max_length": 60}})
    long_answer = POOL_ANSWER.replace("</think>", "so " * 40 + "</think>", 1)
    answers = {
        "q1": {"response": POOL_ANSWER, "cut_off": False},
        "r1": {"response": long_answer, "cut_off": False},
    }
    with caplog.at_level("WARNING", logger="sbu.parameter.data"):
        sets = factory.dev_sets(
            cfg, TinyTokenizer(), [MCQ], [{**MCQ, "id": "r1"}], answers
        )
    assert sets["dev"]["input_ids"].shape[1] == 60
    assert "1 of 1 dev curve dev texts are longer than max_length 60" in caplog.text
    assert "dev curve forget" not in caplog.text
