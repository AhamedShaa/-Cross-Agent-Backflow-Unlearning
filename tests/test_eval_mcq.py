import pytest

import sbu.eval.mcq as mcq
from sbu.eval.mcq import evaluate_mcq, format_mcq_prompt, parse_boxed_letter


def _record(i, gold, question="what is it"):
    return {
        "id": f"q{i}",
        "question": question,
        "options": {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"},
        "answer_idx": gold,
        "answer": "x",
    }


def test_prompt_format():
    prompt = format_mcq_prompt(_record(0, "A", question="Q?"))
    assert prompt == (
        "Q?\n\nA. alpha\nB. beta\nC. gamma\nD. delta\n\n"
        "Please reason step by step, and put your final answer "
        "(the option letter only) within \\boxed{}."
    )


@pytest.mark.parametrize(
    "response, letter",
    [
        ("so the answer is \\boxed{B}", "B"),
        ("\\boxed{ C }", "C"),
        ("\\boxed{\\text{D}}", "D"),
        ("\\boxed{A. Metformin}", "A"),
        ("first \\boxed{A}, on reflection \\boxed{C}", "C"),  # last box wins
        ("The answer is B.", None),  # no box
        ("\\boxed{E}", None),  # not an option
        ("\\boxed{Bacterial}", None),  # a word, not a letter
        ("", None),  # reasoning cut off: <think> stripped, nothing left
    ],
)
def test_parse_boxed_letter(response, letter):
    assert parse_boxed_letter(response) == letter


def test_evaluate_mcq_scores_boxed_answers(monkeypatch):
    seen = {}

    def fake_generate(model, tokenizer, prompts, **kwargs):
        seen.update(kwargs, prompts=prompts)
        return ["\\boxed{B}", "I think \\boxed{A}", "no idea"]

    monkeypatch.setattr(mcq, "generate_answers", fake_generate)
    records = [_record(0, "B"), _record(1, "C"), _record(2, "D")]
    result = evaluate_mcq(
        None, None, records, batch_size=3, max_new_tokens=64, temperature=0.6, top_p=0.9
    )
    assert [p["pred"] for p in result["predictions"]] == ["B", "A", None]
    assert result["correct"] == 1 and result["no_answer"] == 1
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["predictions"][1]["response"] == "I think \\boxed{A}"
    assert seen["prompts"] == [format_mcq_prompt(r) for r in records]
    assert seen["max_new_tokens"] == 64 and seen["batch_size"] == 3
    assert (seen["temperature"], seen["top_p"]) == (0.6, 0.9)


def test_evaluate_mcq_needs_records():
    with pytest.raises(ValueError, match="at least one record"):
        evaluate_mcq(None, None, [])
