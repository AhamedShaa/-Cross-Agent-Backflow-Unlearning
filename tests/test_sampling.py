"""The sampling checks (docs/decisions.md, D2, D3, D9) and the thesis savers."""

import random

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from sbu.eval.results import save_csv, save_figure  # noqa: E402
from sbu.eval.sampling import (  # noqa: E402
    check_splits,
    compare_lengths,
    compare_letters,
    letter_counts,
    letter_shares,
    order_check,
    overlap,
)
from sbu.factory import Splits  # noqa: E402


def _records(prefix, n, letters="ABCD", length=lambda i: 50 + (i * 37) % 100):
    return [
        {
            "id": f"{prefix}{i}",
            "question": f"{prefix} q{i} " + "x" * length(i),
            "answer_idx": letters[i % len(letters)],
        }
        for i in range(n)
    ]


def test_letter_counts_and_shares():
    records = _records("a", 8, letters="AABC") + [{"id": "z", "question": "q"}]
    assert letter_counts(records) == {"A": 4, "B": 2, "C": 2}  # no letter: skipped
    (row,) = letter_shares({"set": records})
    assert row["n"] == 9 and row["A"] == 0.5 and row["B"] == 0.25


def test_compare_letters_detects_a_different_mix():
    same = compare_letters(_records("a", 400), _records("b", 400))
    assert same["p"] == pytest.approx(1.0) and same["dof"] == 3
    skewed = compare_letters(_records("a", 400), _records("b", 400, letters="AAAB"))
    assert skewed["p"] < 1e-6
    assert (
        compare_letters(_records("a", 4), [{"id": "x", "question": "q"}])["p"] is None
    )


def test_compare_lengths_detects_longer_questions():
    a = _records("a", 300)
    assert compare_lengths(a, _records("b", 300))["p"] == pytest.approx(1.0)
    longer = _records("b", 300, length=lambda i: 150 + (i * 37) % 100)
    assert compare_lengths(a, longer)["p"] < 1e-6
    assert compare_lengths(a, [])["p"] is None


def test_order_check_sees_a_sorted_file_but_not_a_shuffled_one():
    records = _records("t", 600)
    random.Random(0).shuffle(records)
    shuffled = order_check(records, block=200)
    assert abs(shuffled["rho"]) < 0.15 and shuffled["p"] > 0.01
    assert len(shuffled["blocks"]) == 3 and shuffled["blocks"][0]["records"] == "0-199"
    by_length = order_check(sorted(records, key=lambda r: len(r["question"])), 200)
    assert by_length["rho"] > 0.9 and by_length["p"] < 1e-6
    # Letters grouped by position: the block test sees it
    grouped = sorted(records, key=lambda r: r["answer_idx"])
    assert order_check(grouped, block=200)["blocks_p"] < 1e-6


def test_overlap_by_id_and_by_question_text():
    a = _records("a", 5)
    b = [dict(a[0]), {**a[1], "id": "other"}]  # same id; same question
    assert overlap(a, b) == {"ids": 1, "questions": 2}
    assert overlap(a, _records("b", 5)) == {"ids": 0, "questions": 0}


def _splits(train, dev, test):
    pool = train[:400]
    return Splits(
        memory_pool=pool,
        forget=pool[:50],
        retain=pool[50:200],
        test=test,
        forget_ids=[f"m_{i:04d}" for i in range(50)],
        dev=dev,
    )


def test_check_splits_covers_the_design():
    train = _records("train", 1000)
    random.Random(1).shuffle(train)
    rows = check_splits(
        train, _splits(train, _records("dev", 80), _records("test", 120)), 400
    )
    checks = {(r["check"], r["test"]) for r in rows}
    for check in (
        "pool vs rest of train",
        "forget vs rest of pool",
        "retain vs rest of pool",
        "dev vs test",
    ):
        assert (check, "answer letters, χ²") in checks
        assert (check, "question length, KS") in checks
    assert ("train file order is random", "letter mix across blocks, χ²") in checks
    unseen = {r["check"]: r["verdict"] for r in rows if "unseen" in r["check"]}
    assert unseen == {
        "dev unseen (no overlap with train)": "no overlap",
        "test unseen (no overlap with train)": "no overlap",
        "dev unseen (no overlap with test)": "no overlap",
    }
    # Retain is compared with what it was drawn from: pool - forget - retain
    retain_row = next(r for r in rows if r["check"] == "retain vs rest of pool")
    assert retain_row["a"] == "retain (150)" and retain_row["b"].endswith("(200)")


def test_check_splits_flags_a_dev_question_seen_in_train():
    train = _records("train", 1000)
    dev = _records("dev", 80)
    dev[0] = {**dev[0], "question": train[5]["question"]}
    rows = check_splits(train, _splits(train, dev, _records("test", 120)), 400)
    verdicts = {r["check"]: r["verdict"] for r in rows if "unseen" in r["check"]}
    assert verdicts["dev unseen (no overlap with train)"] == "OVERLAP"


def test_check_splits_without_dev_or_letters():
    train = [{"id": f"t{i}", "question": "q" * (i % 50 + 1)} for i in range(500)]
    rows = check_splits(train, _splits(train, [], []), 400)
    assert not any("dev" in r["check"] for r in rows)
    letters = [r for r in rows if r["test"] == "answer letters, χ²"]
    assert letters and all(r["verdict"] == "not applicable" for r in letters)


def test_save_csv_and_figure_write_the_thesis_files(tmp_path):
    path = save_csv(pd.DataFrame({"a": [1, 2]}), tmp_path / "thesis", "table")
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",a"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    paths = save_figure(fig, tmp_path / "thesis" / "figures", "curve")
    plt.close(fig)
    assert [p.name for p in paths] == ["curve.png", "curve.pdf"]
    assert all(p.stat().st_size > 0 for p in paths)
    assert not list((tmp_path / "thesis").rglob("*.tmp*"))  # atomic writes
