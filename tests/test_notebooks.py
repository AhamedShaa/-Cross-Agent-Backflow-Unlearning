"""Notebook cells that run before the GPU work, executed with a toy setup."""

import importlib.util
from pathlib import Path

import pytest

from sbu import factory
from sbu.config import config_from_dict
from tests.test_data import WordTokenizer


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate_notebooks = _script("generate_notebooks")


RETAIN = [{"id": "r0", "question": "what is x", "answer": "y"}]
FORGET = [{"id": "f0", "question": "forget me", "answer": "a"}]


def _run_inspect(cfg, splits, capsys, thesis):
    namespace = {
        "cfg": cfg,
        "factory": factory,
        "tokenizer": WordTokenizer(),
        "splits": splits,
        "THESIS": thesis,
        "display": lambda *args: None,
    }
    exec(generate_notebooks.INSPECT_TRAINING_CELL, namespace)
    return namespace, capsys.readouterr().out


class _Splits:
    retain, forget = RETAIN, FORGET


def test_inspect_cell_waits_for_the_pool_under_v2(monkeypatch, capsys, tmp_path):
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
    namespace, out = _run_inspect(cfg, _Splits, capsys, tmp_path)
    assert "shown in the SBU cell" in out
    # The SBU cell shows the real v2 inputs with the same function
    answers = {
        "r0": {"response": " <think> so </think> \\boxed{y}", "cut_off": False},
        "f0": {"response": " <think> long", "cut_off": True, "forced": "A}</Answer>"},
    }
    monkeypatch.undo()
    v2 = config_from_dict(
        {"parameter": {"retain_targets": "reasoning", "max_length": 30}}
    )
    loader = factory.build_dataloader(
        v2, namespace["tokenizer"], RETAIN, FORGET, answers
    )
    namespace["show_training_inputs"](loader.dataset, FORGET[0])
    out = capsys.readouterr().out
    # The forget loss on the answer content only: the forced box letter
    # (docs/decisions.md, D32)
    assert "Marked: fallback check 1 token\n" in out
    assert "Entropy fallback: checked at the box letter" in out
    assert "Marked: CE" in out and "Evaluation prompt of f0" in out
    page = tmp_path / "results" / "what_the_model_sees.html"
    assert page.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_inspect_cell_shows_the_v1_inputs(capsys, tmp_path):
    cfg = config_from_dict({"model": {"max_length": 12}})
    _, out = _run_inspect(cfg, _Splits, capsys, tmp_path)
    assert "prompt up to the assistant header; the KL on all of it" in out
    assert "Marked: KL" in out and "Marked: CE" in out
    assert "so it cannot fire" in out  # no box letter in the prompt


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


def test_sampling_cell_shows_and_saves_the_checks(tmp_path, capsys):
    # Section 1b on a toy MedQA: every check runs and the thesis files exist
    import json
    import random

    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from tests.test_config import _write_dataset

    _write_dataset(tmp_path, "medqa", {"train": 300, "test": 40, "dev": 40})
    rng = random.Random(0)
    for split in ("train", "test", "dev"):
        path = tmp_path / "medqa" / f"{split}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        for r in records:
            r["answer_idx"] = rng.choice("ABCD")
            r["question"] += " x" * rng.randint(0, 40)
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n", "utf-8")
    cfg = config_from_dict(
        {
            "data": {
                "data_dir": str(tmp_path),
                "qf": 10,
                "dev_size": 20,
                "retain_size": 40,
                "test_size": 20,
            },
            "memory": {"store_size": 100},
            "eval": {"results_dir": str(tmp_path / "results")},
        }
    )
    namespace = {
        "cfg": cfg,
        "factory": factory,
        "splits": factory.make_splits(cfg),
        "pd": pd,
        "display": lambda *args: None,
    }
    exec(generate_notebooks.SAMPLING_CELL, namespace)
    out = capsys.readouterr().out
    assert "VERDICTS" in out and "pool vs rest of train" in out
    assert (
        "dev unseen (no overlap with train): shared ids / shared question texts: no overlap"
        in out
    )
    folder = factory.thesis_dir(cfg) / "sampling"
    names = {p.name for p in folder.iterdir()}
    for stem in ("letter_shares", "question_lengths"):
        assert {f"{stem}.png", f"{stem}.pdf"} <= names
    assert {"letter_shares.csv", "tests.csv", "order_blocks.csv"} <= names
    # One download for the thesis files (next to the results root)
    import zipfile

    with zipfile.ZipFile(tmp_path / "thesis_export.zip") as archive:
        zipped = {Path(n).name for n in archive.namelist()}
    assert {"tests.csv", "letter_shares.png"} <= zipped


@pytest.mark.parametrize(
    "dataset, dev, test, gen",
    [
        (
            "medqa",
            "MedQA `dev` split |",
            "MedQA `test` split |",
            "MedMCQA `validation`",
        ),
        (
            "medmcqa",
            "MedMCQA `validation` split minus the test sample",
            "MedMCQA `validation` split |",
            "MedQA `test`",
        ),
    ],
)
def test_section_1b_names_this_notebooks_own_sources(dataset, dev, test, gen):
    # Run 4: notebook 03 showed MedMCQA's dev note and had no gen row
    text = generate_notebooks.sampling_md(dataset)
    assert f"| Dev | {dev}" in text
    assert f"| Test | {test}" in text
    assert f"| Gen | {gen}" in text
    if dataset == "medqa":
        assert "MedMCQA `validation` split minus" not in text


def test_lr_comparison_leaves_out_older_forget_loss_versions():
    # docs/decisions.md, D13: Run 4 (version 1, the NaN-guard bug) is never
    # compared with fixed runs
    cell = generate_notebooks.SBU_CELL
    assert '"forget_loss_version": FORGET_LOSS_VERSION' in cell
    assert 'info.get("forget_loss_version") != FORGET_LOSS_VERSION' in cell


def test_outside_kaggle_only_the_smoke_config_runs(monkeypatch):
    import os

    monkeypatch.delenv("SBU_CONFIG", raising=False)
    namespace = {"os": os, "IN_KAGGLE": False}
    with pytest.raises(RuntimeError, match="Run this notebook on Kaggle"):
        exec(generate_notebooks.ENV_CELL, namespace)
