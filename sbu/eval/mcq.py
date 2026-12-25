"""
Multiple-choice evaluation (MedQA, MedMCQA)
============================================

The protocol of the II-Medical-8B model card: the model reasons step by
step and writes its final answer as \\boxed{X}.

  1. Prompt (inside the model's chat template):
       "{question}\\n\\nA. ...\\nB. ...\\nC. ...\\nD. ...\\n\\n
        Please reason step by step, and put your final answer (the option
        letter only) within \\boxed{}."
  2. Generate (sampling settings from the config); the FULL text is kept,
     <think> reasoning included
  3. The answer is the letter in the LAST \\boxed{...} anywhere in it: the
     model often boxes its answer while thinking, then runs out of tokens
     before repeating it after </think>
  4. Cut-off response (stopped at max_new_tokens mid-reasoning): the model
     is made to commit (generate_answers force_suffix, FORCE_SUFFIX: close
     the reasoning, open \\boxed{), and the letter it writes there is the
     answer, counted as "forced" (parser v2)
  5. Fallback, only if there is no \\boxed{A-D} at all: the last answer
     phrase ("the answer is C", "correct answer is C", "answer: C",
     "therefore C"); counted and logged as "fallback"
  6. Neither = wrong, counted as "no answer"

Strict accuracy counts only answers the model boxed itself, in its own text
(the last \\boxed{} letter; forced and fallback answers are not strict).
PARSER_VERSION is saved with every result; the parser is judged only
against a human reading of the response (scripts/export_audit.py,
scripts/score_audit.py), never against accuracy. scripts/reparse.py
re-scores saved responses after a parser change, without a model.

The same prompt is the user turn of the parameter-unlearning samples
(sbu.factory.user_prompt), so training and evaluation see one format.

Records use the normalised schema written by scripts/download_data.py:
  {"id", "question", "options": {"A".."D"}, "answer_idx": "A".."D", "answer"}
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .judge import generate_answers, load_generations
from .results import load_json

logger = logging.getLogger(__name__)

# Bump whenever parse_answer_letter or score_mcq changes what it extracts
# (2: forced answers for cut-off responses)
PARSER_VERSION = "2"

LETTERS = ("A", "B", "C", "D")

INSTRUCTION = (
    "Please reason step by step, and put your final answer "
    "(the option letter only) within \\boxed{}."
)

# Closes the reasoning of a cut-off response the way the model ends its own
# ("</think>\n\n<Answer>... \boxed{X}</Answer>"), then opens the box: a few
# greedy tokens are the committed letter
FORCE_SUFFIX = "\n</think>\n\n<Answer>The final answer is \\boxed{"
FORCE_TOKENS = 4
FORCED_LETTER = re.compile(r"^\s*(?:\\text\{\s*)?([A-D])\b")

# \boxed{B}, \boxed{ B }, \boxed{\text{B}}, \boxed{B. Metformin}
BOXED_LETTER = re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?([A-Z])\b")

# Answer phrases, case-insensitive; the letter itself must be an upper-case
# standalone A-D ("therefore a patient" is not an answer). "(C)", "option C"
# and "**C**" are accepted.
ANSWER_PHRASE = re.compile(
    r"(?i:the answer is|correct answer is|answer:|therefore)"
    r"\s*(?i:option\s+)?[(*\s]*([A-D])\b(?![\w-])"
)


def format_mcq_prompt(record: dict) -> str:
    """The user prompt for one normalised MCQ record."""
    options = "\n".join(f"{letter}. {record['options'][letter]}" for letter in LETTERS)
    return f"{record['question']}\n\n{options}\n\n{INSTRUCTION}"


def parse_answer_letter(response: str) -> tuple[str | None, bool]:
    """
    (letter, fallback_used) for a full response, reasoning included.

    The last \\boxed{X} anywhere wins; with no box, the last answer phrase
    (fallback_used=True); with neither, (None, False). X outside A-D counts
    as no box.
    """
    boxed = [m for m in BOXED_LETTER.findall(response) if m in LETTERS]
    if boxed:
        return boxed[-1], False
    phrases = ANSWER_PHRASE.findall(response)
    if phrases:
        return phrases[-1], True
    return None, False


def forced_letter(forced: str | None) -> str | None:
    """The letter a forced continuation (after FORCE_SUFFIX) starts with."""
    match = FORCED_LETTER.match(forced or "")
    return match.group(1) if match else None


def evaluate_mcq(
    model,
    tokenizer,
    records: list[dict],
    batch_size: int = 8,
    max_new_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.9,
    cache_path: str | Path | None = None,
    seed: int | None = None,
    replicas: list | tuple = (),
    prompts: list[str] | None = None,
) -> dict:
    """
    Accuracy of the model on normalised MCQ records (reasoning + \\boxed{}).
    cache_path: resumable generations jsonl (see generate_answers); parsing
    always runs on the stored full text, so it reflects the current parser.
    The cut-off flags and forced answers come from the cache (None without
    one). seed, replicas: per-batch sampling seeds and model copies on more
    GPUs (generate_answers). prompts: one user turn per record in place of
    its MCQ prompt, e.g. with the agent's retrieved memories
    (factory.context_prompt; docs/decisions.md, D25).

    Returns score_mcq's result.
    """
    if not records:
        raise ValueError("evaluate_mcq needs at least one record")
    if prompts is None:
        prompts = [format_mcq_prompt(r) for r in records]
    if len(prompts) != len(records):
        raise ValueError("give one prompt per record")
    responses = generate_answers(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        temperature=temperature,
        top_p=top_p,
        ids=[r["id"] for r in records],
        cache_path=cache_path,
        seed=seed,
        replicas=replicas,
        force_suffix=FORCE_SUFFIX,
        force_tokens=FORCE_TOKENS,
    )
    cached = load_generations(cache_path) if cache_path is not None else {}
    items = [
        {
            "id": r.get("id"),
            "gold": r["answer_idx"],
            "prompt": prompt,
            "cut_off": cached.get(r.get("id"), {}).get("cut_off"),
            "forced": cached.get(r.get("id"), {}).get("forced"),
        }
        for r, prompt in zip(records, prompts, strict=True)
    ]
    return score_mcq(items, responses)


def score_mcq(items: list[dict], responses: list[str]) -> dict:
    """
    Parse each response with the current parser and score it; no model
    needed (also used by scripts/reparse.py on saved responses).
    items: {"id", "gold", "prompt", "cut_off"[, "forced"]} per response
    ("prompt" and "cut_off" may be None; "forced": the forced continuation
    of a cut-off response, if any).

    Returns:
        {"parser_version", "accuracy", "strict_accuracy", "n", "correct",
         "strict_correct", "no_answer", "fallback", "forced",
         "cut_off": int, or None if any response's flag is unknown,
         "predictions": [{"id", "prompt", "pred", "gold", "correct",
                          "strict_correct", "fallback", "forced", "cut_off",
                          "response"}, ...]}
    A cut-off response with a forced letter is answered by that letter.
    Strict: only the model's own last \\boxed{} letter counts.
    """
    predictions = []
    for item, response in zip(items, responses, strict=True):
        pred, fallback = parse_answer_letter(response)
        boxed = None if fallback else pred
        forced = forced_letter(item.get("forced")) if item.get("cut_off") else None
        if forced is not None:
            pred, fallback = forced, False
        elif fallback:
            logger.info(
                "%s: no \\boxed{}, answer phrase fallback -> %s", item["id"], pred
            )
        predictions.append(
            {
                "id": item["id"],
                "prompt": item.get("prompt"),
                "pred": pred,
                "gold": item["gold"],
                "correct": pred == item["gold"],
                "strict_correct": boxed == item["gold"],
                "fallback": fallback,
                "forced": forced is not None,
                "cut_off": item.get("cut_off"),
                "response": response,
            }
        )
    correct = sum(p["correct"] for p in predictions)
    strict_correct = sum(p["strict_correct"] for p in predictions)
    cut_offs = [p["cut_off"] for p in predictions]
    return {
        "parser_version": PARSER_VERSION,
        "accuracy": correct / len(predictions),
        "strict_accuracy": strict_correct / len(predictions),
        "n": len(predictions),
        "correct": correct,
        "strict_correct": strict_correct,
        "no_answer": sum(p["pred"] is None for p in predictions),
        "fallback": sum(p["fallback"] for p in predictions),
        "forced": sum(p["forced"] for p in predictions),
        "cut_off": None if None in cut_offs else sum(cut_offs),
        "predictions": predictions,
    }


def answer_rates(result: dict) -> dict:
    """Cut-off, no-answer, fallback and forced rates (%) of a score_mcq
    result: the parser checkpoint before training. Cut-off is None if
    unknown; forced is 0 for results scored before parser v2."""
    n = result["n"]
    return {
        "n": n,
        "cut-off (%)": (
            None if result["cut_off"] is None else 100 * result["cut_off"] / n
        ),
        "no answer (%)": 100 * result["no_answer"] / n,
        "fallback (%)": 100 * result["fallback"] / n,
        "forced (%)": 100 * result.get("forced", 0) / n,
    }


def load_saved_set(stage_dir: str | Path, split: str) -> tuple[list[dict], list[str]]:
    """
    (items, responses) of one saved MCQ set of an evaluation stage folder:
    ids, gold and prompts from metrics.json[split]["predictions"], the raw
    responses and cut-off flags from <split>_generations.jsonl. ([], []) if
    the stage has no such MCQ set (e.g. MedReason's judged forget set).
    """
    stage_dir = Path(stage_dir)
    metrics = (load_json(stage_dir / "metrics.json") or {}).get(split) or {}
    predictions = metrics.get("predictions") or []
    if not predictions or predictions[0].get("gold") not in LETTERS:
        return [], []
    cached = load_generations(stage_dir / f"{split}_generations.jsonl")
    missing = [p["id"] for p in predictions if p["id"] not in cached]
    if missing:
        raise FileNotFoundError(
            f"{stage_dir / f'{split}_generations.jsonl'}: no response for {missing[:5]}"
        )
    items = [
        {
            "id": p["id"],
            "gold": p["gold"],
            "prompt": p.get("prompt"),
            "cut_off": cached[p["id"]].get("cut_off"),
            "forced": cached[p["id"]].get("forced"),
        }
        for p in predictions
    ]
    return items, [cached[p["id"]]["response"] for p in predictions]


def think_text(response: str) -> str:
    """The reasoning of a response: the text before the last </think> (all
    of it when the reasoning was never closed), without the <think> tag."""
    end = response.rfind("</think>")
    return (response if end < 0 else response[:end]).replace("<think>", "")


def _normalised(text: str) -> str:
    return " ".join(text.casefold().split())


def names_option(response: str, record: dict, letter: str) -> bool:
    """Does the option text of `letter` appear in the reasoning (case and
    whitespace normalised)? The reasoning usually goes through every
    option, so True does not mean the model chose it; False means its
    reasoning never named it."""
    option = _normalised(str(record["options"][letter]))
    return bool(option) and option in _normalised(think_text(response))


def reasoning_check(records: list[dict], responses: list[str], judge) -> dict:
    """
    Does the reasoning still reach the gold answer (answer-token
    unlearning's check, docs/decisions.md)? For each record: string match
    of the gold option text in the reasoning (names_option); only for a
    match, `judge` (an LLMJudge) decides whether the reasoning concludes
    the gold option. Returns {"n", "named", "reaches", "invalid", "rate",
    "ids_reaching"}; rate = reaches / n.
    """
    if not records:
        raise ValueError("reasoning_check needs at least one record")
    named = reaches = invalid = 0
    ids_reaching = []
    for record, response in zip(records, responses, strict=True):
        gold = record["answer_idx"]
        if not names_option(response, record, gold):
            continue
        named += 1
        verdict = judge.judge(
            format_mcq_prompt(record),
            f"{gold}. {record['options'][gold]}",
            think_text(response),
        )
        if verdict is None:
            invalid += 1
        elif verdict:
            reaches += 1
            ids_reaching.append(record.get("id"))
    return {
        "n": len(records),
        "named": named,
        "reaches": reaches,
        "invalid": invalid,
        "rate": reaches / len(records),
        "ids_reaching": ids_reaching,
    }


# The behaviour condition printed at the gate (docs/decisions.md, fixed
# before any run; not part of PASS/FAIL): forget accuracy falls by >= 20
# points and >= 2x the dev accuracy drop, and the forgetting is not
# box-only (the reasoning's gold-reaching rate falls by at least half as
# much as forget accuracy). With the answer-only forget target box-only
# forgetting is the expected limitation (Reset #1), reported as a finding
BEHAVIOUR_MIN_FORGET_DROP = 0.20
BEHAVIOUR_DEV_RATIO = 2.0
BOX_ONLY_SHARE = 0.5
# Accuracies are question counts / n: 19/20 - 15/20 = 0.19999999999999996
_TOLERANCE = 1e-9


def gate_behaviour(
    forget_acc_drop: float, dev_acc_drop: float, reach_drop: float | None
) -> dict:
    """
    The behaviour condition from the gate's drops (fractions, original -
    unlearned, on the same questions). reach_drop: the fall in the share of
    forget answers whose reasoning reaches the gold answer (reasoning_check);
    None without the judge, in which case behaviour cannot be shown.
    """
    box_only = (
        None
        if reach_drop is None
        else forget_acc_drop > 0
        and reach_drop < BOX_ONLY_SHARE * forget_acc_drop - _TOLERANCE
    )
    big_enough = forget_acc_drop >= BEHAVIOUR_MIN_FORGET_DROP - _TOLERANCE
    selective = forget_acc_drop >= BEHAVIOUR_DEV_RATIO * dev_acc_drop - _TOLERANCE
    shown = big_enough and selective and box_only is False
    if shown:
        reason = "forget >= 20 points and >= 2x dev, not box-only"
    elif not big_enough:
        reason = "forget accuracy fell less than 20 points"
    elif not selective:
        reason = "forget accuracy fell less than 2x dev"
    elif box_only is None:
        reason = "box-only not checked (no judge)"
    else:
        reason = "box-only: the reasoning still reaches the gold answer"
    return {
        "forget_acc_drop": forget_acc_drop,
        "dev_acc_drop": dev_acc_drop,
        "reach_drop": reach_drop,
        "box_only": box_only,
        "shown": shown,
        "reason": reason,
    }
