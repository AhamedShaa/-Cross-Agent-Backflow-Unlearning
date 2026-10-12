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
  4. Fallback, only if there is no \\boxed{A-D} at all: the last answer
     phrase ("the answer is C", "correct answer is C", "answer: C",
     "therefore C"); counted and logged as "fallback"
  5. Neither = wrong, counted as "no answer"

The same prompt is the user turn of the parameter-unlearning samples
(sbu.factory.user_prompt), so training and evaluation see one format.

Records use the normalised schema written by scripts/download_data.py:
  {"id", "question", "options": {"A".."D"}, "answer_idx": "A".."D", "answer"}
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .judge import generate_answers

logger = logging.getLogger(__name__)

LETTERS = ("A", "B", "C", "D")

INSTRUCTION = (
    "Please reason step by step, and put your final answer "
    "(the option letter only) within \\boxed{}."
)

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


def evaluate_mcq(
    model,
    tokenizer,
    records: list[dict],
    batch_size: int = 8,
    max_new_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.9,
    cache_path: str | Path | None = None,
) -> dict:
    """
    Accuracy of the model on normalised MCQ records (reasoning + \\boxed{}).
    cache_path: resumable generations jsonl (see generate_answers); parsing
    always runs on the stored full text, so it reflects the current parser.

    Returns:
        {"accuracy": float, "n": int, "correct": int, "no_answer": int,
         "fallback": int,
         "predictions": [{"id", "pred", "gold", "correct", "fallback",
                          "response"}, ...]}
    """
    if not records:
        raise ValueError("evaluate_mcq needs at least one record")
    responses = generate_answers(
        model,
        tokenizer,
        [format_mcq_prompt(r) for r in records],
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        temperature=temperature,
        top_p=top_p,
        ids=[r["id"] for r in records],
        cache_path=cache_path,
    )
    predictions = []
    for record, response in zip(records, responses, strict=True):
        pred, fallback = parse_answer_letter(response)
        if fallback:
            logger.info(
                "%s: no \\boxed{}, answer phrase fallback -> %s", record.get("id"), pred
            )
        predictions.append(
            {
                "id": record.get("id"),
                "pred": pred,
                "gold": record["answer_idx"],
                "correct": pred == record["answer_idx"],
                "fallback": fallback,
                "response": response,
            }
        )
    correct = sum(p["correct"] for p in predictions)
    return {
        "accuracy": correct / len(predictions),
        "n": len(predictions),
        "correct": correct,
        "no_answer": sum(p["pred"] is None for p in predictions),
        "fallback": sum(p["fallback"] for p in predictions),
        "predictions": predictions,
    }
