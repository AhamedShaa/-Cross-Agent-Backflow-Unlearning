import pytest

from sbu.eval import holm, paired_test, paired_tests


def predictions(correct: list[bool]) -> list[dict]:
    return [{"id": f"q{i}", "correct": c} for i, c in enumerate(correct)]


def test_paired_test_counts_the_changed_questions_by_id():
    before = predictions([True, True, False, False, True])
    # The same questions in another order: q0 right->wrong, q2 wrong->right
    after = list(reversed(predictions([False, True, True, False, True])))
    result = paired_test(before, after)
    assert (result["n"], result["b"], result["c"]) == (5, 1, 1)
    assert result["p"] == pytest.approx(1.0)


def test_paired_test_is_mcnemars_exact_test():
    # 10 right->wrong, 2 wrong->right, 88 unchanged: two-sided binomial
    # p = 2 * P(X <= 2 | n = 12, 0.5) = 2 * 79 / 4096
    before = predictions([True] * 10 + [False] * 2 + [True] * 80 + [False] * 8)
    after = predictions([False] * 10 + [True] * 2 + [True] * 80 + [False] * 8)
    result = paired_test(before, after)
    assert (result["n"], result["b"], result["c"]) == (100, 10, 2)
    assert result["p"] == pytest.approx(2 * 79 / 4096)


def test_paired_test_without_changed_answers_gives_p_1():
    same = predictions([True, False, True])
    assert paired_test(same, same) == {"n": 3, "b": 0, "c": 0, "p": 1.0}


def test_paired_test_needs_the_same_questions():
    with pytest.raises(ValueError, match="different questions"):
        paired_test(predictions([True, True]), predictions([True, True, False]))
    duplicated = predictions([True]) * 2
    with pytest.raises(ValueError, match="duplicate"):
        paired_test(duplicated, duplicated)


def test_holm_adjusts_in_the_input_order():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_paired_tests_cover_the_splits_both_stages_have():
    def metrics(**splits):
        return {name: {"predictions": predictions(c)} for name, c in splits.items()}

    before = metrics(forget=[True] * 6, test=[True, False], gen=[True, True])
    after = metrics(forget=[False] * 6, test=[True, False])  # no gen
    rows = paired_tests(before, after)
    assert [row["split"] for row in rows] == ["forget", "test"]
    assert (rows[0]["b"], rows[0]["c"]) == (6, 0)
    assert rows[0]["p"] == pytest.approx(2 / 64)
    assert [row["p_holm"] for row in rows] == pytest.approx([4 / 64, 1.0])
