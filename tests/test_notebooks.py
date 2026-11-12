"""Notebook cells that run before the GPU work, executed with a toy setup."""

import importlib.util
from pathlib import Path

from sbu import factory
from sbu.config import config_from_dict
from tests.test_data import TinyTokenizer


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate_notebooks = _script("generate_notebooks")


class DecodingTokenizer(TinyTokenizer):
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(i)) for i in ids)


RETAIN = [{"id": "r0", "question": "what is x", "answer": "y"}]
FORGET = [{"id": "f0", "question": "forget me", "answer": "a"}]


def _run_inspect(cfg, splits, capsys):
    namespace = {
        "cfg": cfg,
        "factory": factory,
        "tokenizer": DecodingTokenizer(),
        "splits": splits,
    }
    exec(generate_notebooks.INSPECT_TRAINING_CELL, namespace)
    return namespace, capsys.readouterr().out


class _Splits:
    retain, forget = RETAIN, FORGET


def test_inspect_cell_waits_for_the_pool_under_v2(monkeypatch, capsys):
    cfg = config_from_dict(
        {
            "data": {"dev_size": 4, "qf": 5, "retain_size": None},
            "parameter": {"retain_targets": "reasoning"},
            "memory": {"store_size": 20},
        }
    )

    def no_dataloader(*args, **kwargs):
        raise AssertionError("v2 has no pool answers yet at this cell")

    monkeypatch.setattr(factory, "build_dataloader", no_dataloader)
    namespace, out = _run_inspect(cfg, _Splits, capsys)
    assert "shown in the SBU cell" in out
    # The SBU cell shows the real v2 inputs with the same function
    answers = {
        "r0": {"response": " <think> so </think> \\boxed{y}", "cut_off": False},
        "f0": {"response": " <think> long", "cut_off": True},
    }
    monkeypatch.undo()
    v2 = config_from_dict(
        {"parameter": {"retain_targets": "reasoning", "max_length": 30}}
    )
    loader = factory.build_dataloader(
        v2, namespace["tokenizer"], RETAIN, FORGET, answers
    )
    namespace["show_training_inputs"](loader.dataset)
    out = capsys.readouterr().out
    assert "KL on the 2 answer tokens" in out and "RETAIN LABELS" in out


def test_inspect_cell_shows_the_v1_inputs(capsys):
    cfg = config_from_dict({"model": {"max_length": 12}})
    _, out = _run_inspect(cfg, _Splits, capsys)
    assert "must end at the assistant header" in out and "RETAIN LABELS" in out


def test_kaggle_requirements_assert_torch_instead_of_installing_it():
    root = Path(__file__).resolve().parent.parent
    lines = (root / "requirements-kaggle.txt").read_text(encoding="utf-8").splitlines()
    pins = [line for line in lines if line and not line.startswith("#")]
    # Every installed package has an exact version; torch is never installed
    assert pins and all("==" in line for line in pins)
    assert not any(line.split("==")[0] in ("torch", "triton") for line in pins)
    asserted = [line for line in lines if line.startswith("# assert ")]
    assert asserted == ["# assert torch==2.11.0+cu130"]
    setup = (root / "notebooks" / "03_medqa_experiments.ipynb").read_text(
        encoding="utf-8"
    )
    assert "requirements-kaggle.txt" in setup and "check_asserted" in setup
