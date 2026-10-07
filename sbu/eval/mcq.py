"""
Multiple-choice evaluation (MedQA, MedMCQA)
============================================

The protocol of the II-Medical-8B model card: the model reasons step by
step and writes its final answer as \\boxed{X}.

  1. Prompt (inside the model's chat template):
       "{question}\\n\\nA. ...\\nB. ...\\nC. ...\\nD. ...\\n\\n
        Please reason step by step, and put your final answer (the option
        letter only) within \\boxed{}."
  2. Generate (sampling settings from the config; <think> blocks stripped)
  3. The answer is the letter in the LAST \\boxed{...} of the response
  4. No \\boxed{A-D} (e.g. generation cut off mid-reasoning) = wrong, and
     counted separately as "no answer"

The same prompt is the user turn of the parameter-unlearning samples
(sbu.factory.user_prompt), so training and evaluation see one format.

Records use the normalised schema written by scripts/download_data.py:
  {"id", "question", "options": {"A".."D"}, "answer_idx": "A".."D", "answer"}
"""

from __future__ import annotations

import re

from .judge import generate_answers

LETTERS = ("A", "B", "C", "D")

INSTRUCTION = (
    "Please reason step by step, and put your final answer "
    "(the option letter only) within \\boxed{}."
)

# \boxed{B}, \boxed{ B }, \boxed{\text{B}}, \boxed{B. Metformin}
BOXED_LETTER = re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?([A-Z])\b")


def format_mcq_prompt(record: dict) -> str:
    """The user prompt for one normalised MCQ record."""
    options = "\n".join(f"{letter}. {record['options'][letter]}" for letter in LETTERS)
    return f"{record['question']}\n\n{options}\n\n{INSTRUCTION}"


def parse_boxed_letter(response: str) -> str | None:
    """Option letter in the last \\boxed{...}; None if there is no A-D answer."""
    matches = BOXED_LETTER.findall(response)
    if not matches or matches[-1] not in LETTERS:
        return None
    return matches[-1]


def evaluate_mcq(
    model,
    tokenizer,
    records: list[dict],
    batch_size: int = 8,
    max_new_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.9,
) -> dict:
    """
    Accuracy of the model on normalised MCQ records (reasoning + \\boxed{}).

    Returns:
        {"accuracy": float, "n": int, "correct": int, "no_answer": int,
         "predictions": [{"id", "pred", "gold", "correct", "response"}, ...]}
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
    )
    predictions = []
    for record, response in zip(records, responses, strict=True):
        pred = parse_boxed_letter(response)
        predictions.append(
            {
                "id": record.get("id"),
                "pred": pred,
                "gold": record["answer_idx"],
                "correct": pred == record["answer_idx"],
                "response": response,
            }
        )
    correct = sum(p["correct"] for p in predictions)
    return {
        "accuracy": correct / len(predictions),
        "n": len(predictions),
        "correct": correct,
        "no_answer": sum(p["pred"] is None for p in predictions),
        "predictions": predictions,
    }
