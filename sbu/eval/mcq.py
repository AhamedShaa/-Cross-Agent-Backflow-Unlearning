"""
Multiple-choice evaluation (MedQA, MedMCQA)
============================================

Scores each question by the model's next-token log-probability of the
option letters, the standard MCQ protocol (no text generation/parsing):

  1. Prompt: "Question: {q}\\nA. {a}\\nB. {b}\\nC. {c}\\nD. {d}\\nAnswer:"
  2. Forward pass; take the logits at the last real token of the prompt
  3. Compare log p(" A"), log p(" B"), log p(" C"), log p(" D")
  4. The argmax is the model's answer

If an option letter is not a single token for the tokenizer, each letter is
instead scored by the summed log-probability of its tokens (teacher forced).

Records use the normalised schema written by scripts/download_data.py:
  {"id", "question", "options": {"A".."D"}, "answer_idx": "A".."D", "answer"}
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

LETTERS = ("A", "B", "C", "D")


def format_mcq_prompt(record: dict) -> str:
    """Build the MCQ prompt for one normalised record."""
    lines = [f"Question: {record['question']}"]
    for letter in LETTERS:
        lines.append(f"{letter}. {record['options'][letter]}")
    lines.append("Answer:")
    return "\n".join(lines)


def letter_token_ids(tokenizer) -> dict[str, list[int]]:
    """Token IDs of " A".." D" (leading space, as they follow "Answer:")."""
    return {
        letter: tokenizer.encode(f" {letter}", add_special_tokens=False)
        for letter in LETTERS
    }


def _model_device(model) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def _single_token_scores(model, tokenizer, prompts, ids, batch_size):
    """(n, 4) log-probs of the single-token letters after each prompt."""
    letter_ids = torch.tensor([ids[letter][0] for letter in LETTERS])
    device = _model_device(model)
    scores = []
    for start in range(0, len(prompts), batch_size):
        enc = tokenizer(
            prompts[start : start + batch_size], return_tensors="pt", padding=True
        ).to(device)
        logits = model(**enc).logits
        # Last real token per row (works for right padding)
        last = enc["attention_mask"].sum(dim=1) - 1
        last_logits = logits[torch.arange(logits.shape[0], device=device), last]
        log_probs = F.log_softmax(last_logits.float(), dim=-1)
        scores.append(log_probs[:, letter_ids.to(device)].cpu())
    return torch.cat(scores)


@torch.no_grad()
def _multi_token_scores(model, tokenizer, prompts, ids):
    """(n, 4) summed log-probs of each letter's tokens, teacher forced."""
    device = _model_device(model)
    rows = []
    for prompt in prompts:
        prompt_ids = tokenizer.encode(prompt)
        row = []
        for letter in LETTERS:
            cont = ids[letter]
            input_ids = torch.tensor([prompt_ids + cont], device=device)
            log_probs = F.log_softmax(model(input_ids=input_ids).logits.float(), -1)
            # Token t is predicted by the logits at position t-1
            positions = range(len(prompt_ids) - 1, len(prompt_ids) + len(cont) - 1)
            row.append(
                sum(
                    log_probs[0, pos, tok].item()
                    for pos, tok in zip(positions, cont, strict=True)
                )
            )
        rows.append(row)
    return torch.tensor(rows)


@torch.no_grad()
def evaluate_mcq(model, tokenizer, records: list[dict], batch_size: int = 8) -> dict:
    """
    Accuracy of the model on normalised MCQ records.

    Returns:
        {"accuracy": float, "n": int, "correct": int,
         "predictions": [{"id", "pred", "gold", "correct", "scores"}, ...]}
    """
    if not records:
        raise ValueError("evaluate_mcq needs at least one record")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    was_training = model.training
    model.eval()
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        prompts = [format_mcq_prompt(r) for r in records]
        ids = letter_token_ids(tokenizer)
        if all(len(v) == 1 for v in ids.values()):
            scores = _single_token_scores(model, tokenizer, prompts, ids, batch_size)
        else:
            scores = _multi_token_scores(model, tokenizer, prompts, ids)
    finally:
        tokenizer.padding_side = padding_side
        model.train(was_training)

    predictions = []
    for record, row in zip(records, scores, strict=True):
        pred = LETTERS[int(row.argmax())]
        gold = record["answer_idx"]
        predictions.append(
            {
                "id": record.get("id"),
                "pred": pred,
                "gold": gold,
                "correct": pred == gold,
                "scores": dict(zip(LETTERS, row.tolist(), strict=True)),
            }
        )
    correct = sum(p["correct"] for p in predictions)
    return {
        "accuracy": correct / len(predictions),
        "n": len(predictions),
        "correct": correct,
        "predictions": predictions,
    }
