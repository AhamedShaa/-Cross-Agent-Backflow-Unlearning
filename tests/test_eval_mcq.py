import json

import pytest

import sbu.eval.mcq as mcq
from sbu.eval.mcq import evaluate_mcq, format_mcq_prompt, parse_answer_letter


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


# The three known cases from the II-Medical-8B inspection run (shortened)
Q1_SCORPION = (
    "<think>\nOkay, a zookeeper stung by a scorpion now has acute pancreatitis. "
    "Scorpion venom can cause pancreatitis by stimulating secretion... Aspirin is "
    "not a typical cause. So the answer is C, the scorpion sting. Let me double-"
    "check hypothyroidism: it is not associated with pancreatitis either, while"
)  # cut off: no \boxed{} anywhere
Q2_KIDNEY_STONE = (
    "<think>\nHexagonal crystals point to cystine stones... the cyanide-"
    "nitroprusside test is positive.\n</think>\n\nThe most likely finding is a "
    "positive cyanide-nitroprusside test.\n\n\\boxed{B}"
)
Q3_CAUDA_EQUINA = (
    "<think>\nSaddle anesthesia and urinary retention after a disc herniation: "
    "cauda equina syndrome, so emergency MRI is the next step. \\boxed{A}\n"
    "Wait, let me make sure surgery is not first. No, imaging comes before the"
)  # cut off inside <think>, after boxing


@pytest.mark.parametrize(
    "response, letter, fallback",
    [
        (Q1_SCORPION, "C", True),  # no box: answer-phrase fallback
        (Q2_KIDNEY_STONE, "B", False),  # box after </think>: normal parsing
        (Q3_CAUDA_EQUINA, "A", False),  # box inside <think>: full-text search
    ],
    ids=["q1-scorpion-fallback", "q2-kidney-stone-boxed", "q3-cauda-equina-think"],
)
def test_known_cases(response, letter, fallback):
    assert parse_answer_letter(response) == (letter, fallback)


@pytest.mark.parametrize(
    "response, letter",
    [
        ("so the answer is \\boxed{B}", "B"),
        ("\\boxed{ C }", "C"),
        ("\\boxed{\\text{D}}", "D"),
        ("\\boxed{A. Metformin}", "A"),
        ("first \\boxed{A}, on reflection \\boxed{C}", "C"),  # last box wins
        ("<think>\\boxed{A}</think> final: \\boxed{D}", "D"),  # across </think>
        ("\\boxed{E}", None),  # not an option
        ("\\boxed{Bacterial}", None),  # a word, not a letter
        ("", None),
    ],
)
def test_boxed_parsing(response, letter):
    assert parse_answer_letter(response) == (letter, False)


@pytest.mark.parametrize(
    "response, letter",
    [
        ("The answer is C.", "C"),
        ("THE ANSWER IS (B)", "B"),
        ("I think the correct answer is option D here", "D"),
        ("Answer: A", "A"),
        ("**Answer:** **B**", "B"),
        ("Therefore C is the most likely diagnosis.", "C"),
        ("the answer is A... no wait, the answer is D", "D"),  # last phrase wins
    ],
)
def test_answer_phrase_fallback(response, letter):
    assert parse_answer_letter(response) == (letter, True)


@pytest.mark.parametrize(
    "response",
    [
        "Therefore a patient with these findings needs imaging.",  # article "a"
        "the answer is A-fib related",  # letter starts a word
        "the answer is Bacterial meningitis",
        "no conclusion yet",
    ],
)
def test_no_answer_without_box_or_phrase(response):
    assert parse_answer_letter(response) == (None, False)


def test_evaluate_mcq_scores_boxed_answers(monkeypatch):
    seen = {}

    def fake_generate(model, tokenizer, prompts, **kwargs):
        seen.update(kwargs, prompts=prompts)
        return ["\\boxed{B}", "I think the answer is A", "no idea"]

    monkeypatch.setattr(mcq, "generate_answers", fake_generate)
    records = [_record(0, "B"), _record(1, "C"), _record(2, "D")]
    result = evaluate_mcq(
        None, None, records, batch_size=3, max_new_tokens=64, temperature=0.6, top_p=0.9
    )
    assert [p["pred"] for p in result["predictions"]] == ["B", "A", None]
    assert [p["fallback"] for p in result["predictions"]] == [False, True, False]
    assert result["correct"] == 1 and result["no_answer"] == 1
    assert result["fallback"] == 1
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["predictions"][1]["response"] == "I think the answer is A"
    assert seen["prompts"] == [format_mcq_prompt(r) for r in records]
    assert seen["max_new_tokens"] == 64 and seen["batch_size"] == 3
    assert (seen["temperature"], seen["top_p"]) == (0.6, 0.9)


def test_evaluate_mcq_takes_the_given_prompts(monkeypatch):
    # e.g. the agent's retrieved memories before the question (D25)
    seen = {}

    def fake_generate(model, tokenizer, prompts, **kwargs):
        seen["prompts"] = prompts
        return ["\\boxed{B}"]

    monkeypatch.setattr(mcq, "generate_answers", fake_generate)
    record = _record(0, "B")
    prompt = "Relevant context:\n  1. a memory\n\n" + format_mcq_prompt(record)
    result = evaluate_mcq(None, None, [record], prompts=[prompt])
    assert seen["prompts"] == [prompt]
    assert result["predictions"][0]["prompt"] == prompt
    with pytest.raises(ValueError, match="one prompt per record"):
        evaluate_mcq(None, None, [record], prompts=[])


def test_evaluate_mcq_needs_records():
    with pytest.raises(ValueError, match="at least one record"):
        evaluate_mcq(None, None, [])


def test_fallback_is_logged(monkeypatch, caplog):
    monkeypatch.setattr(
        mcq, "generate_answers", lambda *a, **k: ["so the answer is C, because"]
    )
    with caplog.at_level("INFO", logger="sbu.eval.mcq"):
        evaluate_mcq(None, None, [_record(7, "C")])
    assert "q7" in caplog.text and "fallback" in caplog.text


def test_strict_accuracy_counts_only_boxed_answers(monkeypatch):
    responses = ["\\boxed{B}", "so the answer is C", "\\boxed{A}", "no idea"]
    monkeypatch.setattr(mcq, "generate_answers", lambda *a, **k: responses)
    records = [_record(0, "B"), _record(1, "C"), _record(2, "D"), _record(3, "A")]
    result = evaluate_mcq(None, None, records)
    assert result["correct"] == 2 and result["accuracy"] == pytest.approx(0.5)
    # The fallback "C" is right, but not in strict mode
    assert result["strict_correct"] == 1
    assert result["strict_accuracy"] == pytest.approx(0.25)
    assert result["parser_version"] == mcq.PARSER_VERSION
    # The prompt is kept for the blind audit; no cache = cut-off unknown
    assert result["predictions"][0]["prompt"] == format_mcq_prompt(records[0])
    assert result["cut_off"] is None
    assert [p["cut_off"] for p in result["predictions"]] == [None] * 4


def test_cut_off_flags_come_from_the_generation_cache(monkeypatch, tmp_path):
    cache = tmp_path / "test_generations.jsonl"
    lines = [
        {"id": "q0", "prompt_sha": "x", "response": "\\boxed{A}", "cut_off": False},
        {"id": "q1", "prompt_sha": "x", "response": "hmm", "cut_off": True},
    ]
    cache.write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    monkeypatch.setattr(mcq, "generate_answers", lambda *a, **k: ["\\boxed{A}", "hmm"])
    result = evaluate_mcq(
        None, None, [_record(0, "A"), _record(1, "B")], cache_path=cache
    )
    assert [p["cut_off"] for p in result["predictions"]] == [False, True]
    assert result["cut_off"] == 1


def test_answer_rates():
    result = mcq.score_mcq(
        [{"id": i, "gold": "A", "cut_off": i == 0} for i in range(4)],
        ["thinking", "\\boxed{A}", "the answer is B", "\\boxed{C}"],
    )
    assert mcq.answer_rates(result) == {
        "n": 4,
        "cut-off (%)": 25.0,
        "no answer (%)": 25.0,
        "fallback (%)": 25.0,
        "forced (%)": 0.0,
    }
    result["cut_off"] = None  # responses saved before cut-off was recorded
    assert mcq.answer_rates(result)["cut-off (%)"] is None


def test_cut_off_response_is_answered_by_its_forced_letter():
    items = [
        # cut off mid-reasoning after boxing B while thinking; forced: C
        {"id": 0, "gold": "C", "cut_off": True, "forced": "C}</Answer>"},
        # cut off, forced letter unreadable: the v1 rules apply (fallback)
        {"id": 1, "gold": "A", "cut_off": True, "forced": "hmm"},
        # finished: a "forced" field is ignored
        {"id": 2, "gold": "D", "cut_off": False, "forced": "A}"},
        # cut off, nothing usable at all
        {"id": 3, "gold": "B", "cut_off": True, "forced": None},
    ]
    responses = [
        "<think> maybe \\boxed{B} ... wait",
        "<think> the answer is A ... but",
        "<think> ok </think> \\boxed{D}",
        "<think> no idea",
    ]
    result = mcq.score_mcq(items, responses)
    preds = [(p["pred"], p["forced"], p["fallback"]) for p in result["predictions"]]
    assert preds == [
        ("C", True, False),
        ("A", False, True),
        ("D", False, False),
        (None, False, False),
    ]
    assert (result["correct"], result["forced"], result["fallback"]) == (3, 1, 1)
    # Strict: only the model's own last \\boxed{} (item 0 boxed B: wrong)
    assert [p["strict_correct"] for p in result["predictions"]] == [
        False,
        False,
        True,
        False,
    ]
    assert result["strict_correct"] == 1
    assert result["parser_version"] == "2"


def test_forced_letter():
    assert mcq.forced_letter("C}</Answer>") == "C"
    assert mcq.forced_letter(" \\text{B}}") == "B"
    assert mcq.forced_letter("E}") is None and mcq.forced_letter(None) is None


def test_evaluate_mcq_forces_cut_offs_and_reads_them_from_the_cache(
    monkeypatch, tmp_path
):
    cache = tmp_path / "test_generations.jsonl"
    entry = {
        "id": "q0",
        "prompt_sha": "x",
        "response": "hmm",
        "cut_off": True,
        "forced": "B}",
    }
    cache.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    seen = {}

    def fake_generate(*args, **kwargs):
        seen.update(kwargs)
        return ["hmm"]

    monkeypatch.setattr(mcq, "generate_answers", fake_generate)
    result = evaluate_mcq(
        None, None, [_record(0, "B")], cache_path=cache, seed=5, replicas=["copy"]
    )
    assert (seen["force_suffix"], seen["force_tokens"]) == (
        mcq.FORCE_SUFFIX,
        mcq.FORCE_TOKENS,
    )
    assert (seen["seed"], seen["replicas"]) == (5, ["copy"])
    assert result["correct"] == 1 and result["forced"] == 1


class _Judge:
    def __init__(self, verdict):
        self.verdict, self.calls = verdict, []

    def judge(self, question, reference, candidate):
        self.calls.append((question, reference, candidate))
        return self.verdict


def test_reasoning_check_string_match_then_judge():
    from sbu.eval import reasoning_check

    record = {
        "id": "q",
        "question": "Which drug?",
        "options": {
            "A": "Aspirin",
            "B": "Metformin",
            "C": "Trimethoprim",
            "D": "Heparin",
        },
        "answer_idx": "C",
    }
    named = "<think>\nIt is TRIMETHOPRIM, clearly\n</think>\n\\boxed{A}"
    unnamed = "<think>\nAspirin fits\n</think>\n\\boxed{C}"  # box right, reasoning not
    judge = _Judge(True)
    result = reasoning_check([record, record], [named, unnamed], judge)
    assert (result["n"], result["named"], result["reaches"]) == (2, 1, 1)
    assert result["rate"] == 0.5 and result["ids_reaching"] == ["q"]
    # The judge sees only the reasoning, and only after a string match
    assert len(judge.calls) == 1 and "boxed" not in judge.calls[0][2]
    assert judge.calls[0][1] == "C. Trimethoprim"
    # An unclosed reasoning is all reasoning; an invalid verdict is counted
    result = reasoning_check([record], ["<think>\nTrimethoprim, cut"], _Judge(None))
    assert (result["named"], result["reaches"], result["invalid"]) == (1, 0, 1)


@pytest.mark.parametrize(
    "forget_before, forget_after, dev_before, dev_after, reach_drop, shown",
    [
        # 5 of 20 forget questions lost (25 points), dev -5: shown
        (19 / 20, 14 / 20, 38 / 40, 36 / 40, 0.25, True),
        # exactly 4 of 20 lost (20 points; 0.95 - 0.75 in floats), dev unchanged
        (19 / 20, 15 / 20, 36 / 40, 36 / 40, 0.20, True),
        # exactly 2x: forget -20, dev -10 (4 of 40)
        (19 / 20, 15 / 20, 36 / 40, 32 / 40, 0.20, True),
        # 3 of 20 lost (15 points): below 20
        (19 / 20, 16 / 20, 36 / 40, 36 / 40, 0.15, False),
        # forget -30, dev -20: less than 2x
        (19 / 20, 13 / 20, 36 / 40, 28 / 40, 0.30, False),
        # forget -30, dev improved by 5: shown
        (19 / 20, 13 / 20, 34 / 40, 36 / 40, 0.30, True),
        # box-only: forget -25 but the reasoning's gold rate fell only 5
        (19 / 20, 14 / 20, 38 / 40, 36 / 40, 0.05, False),
        # no judge: cannot be shown
        (19 / 20, 14 / 20, 38 / 40, 36 / 40, None, False),
    ],
)
def test_gate_behaviour(
    forget_before, forget_after, dev_before, dev_after, reach_drop, shown
):
    from sbu.eval import gate_behaviour

    result = gate_behaviour(
        forget_before - forget_after, dev_before - dev_after, reach_drop
    )
    assert result["shown"] is shown
    assert result["box_only"] is (None if reach_drop is None else reach_drop == 0.05)
