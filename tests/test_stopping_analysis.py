"""The stopping rule's sensitivity analysis (scripts/stopping_analysis.py, D22)."""

import importlib.util
import math
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "stopping_analysis",
    Path(__file__).resolve().parents[1] / "scripts" / "stopping_analysis.py",
)
stopping_analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stopping_analysis)


def _curve(dev_full_drops, forget_drops):
    return [
        {
            "update": 10 * i,
            "forget": -1.0 - f,
            "dev": -1.0 - d,
            "dev_full": -1.0 - d,
            "forget_letter_conf": 0.995 - 0.001 * i,
        }
        for i, (d, f) in enumerate(zip(dev_full_drops, forget_drops, strict=True))
    ]


def test_sensitivity_applies_the_rule_at_each_limit():
    # dev perplexity x1.02, x1.04, x1.08 at updates 10, 20, 30
    curve = _curve(
        [0.0, math.log(1.02), math.log(1.04), math.log(1.08)],
        [0.0, 0.01, 0.02, 0.04],
    )
    table = stopping_analysis.sensitivity({"run": curve}).set_index("limit_pct")
    assert list(table["update"]) == [10, 20, 30]  # +3%, +5%, +10%
    assert table.loc[5.0, "forget_drop"] == pytest.approx(0.02)
    assert table.loc[5.0, "forget_letter_conf"] == pytest.approx(0.993)


def test_sensitivity_leaves_a_limit_without_a_pick_empty():
    curve = _curve([0.0, math.log(1.20)], [0.0, 0.05])
    table = stopping_analysis.sensitivity({"run": curve})
    assert table["update"].isna().all()
    assert table["forget_drop"].isna().all()


def test_rise_pct_is_the_perplexity_rise():
    assert stopping_analysis.rise_pct(math.log(1.05)) == pytest.approx(5.0)
    assert stopping_analysis.rise_pct(0.0) == 0.0


def test_the_analysis_only_reads_the_archive():
    # Archived folders are never written (CLAUDE.md, "Research log")
    assert stopping_analysis.ARCHIVE.name == "results_archive"
    assert stopping_analysis.OUT.parts[-2:] == ("docs", "figures")


def test_likelihood_choice_reproduces_run_6s_pick():
    # The rule Runs 5-9 were chosen by stays in the script (D26): on the
    # archived Run 6 curve (2e-5) it picks update 10, as recorded
    name, folder, training, *_ = stopping_analysis.RUNS[1]
    path = (
        stopping_analysis.ARCHIVE / folder / stopping_analysis.TRAINING / training
    ) / "dev_curve.csv"
    curve = stopping_analysis.load_curve(path)
    assert name.startswith("Run 6")
    assert stopping_analysis.likelihood_choice(curve)["update"] == 10
