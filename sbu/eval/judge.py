"""
Open-ended evaluation (MedReason) with an LLM judge
====================================================

1. generate_answers: decoding from the model under evaluation (greedy, or
   sampling with temperature/top_p). It returns the FULL text, reasoning
   included; callers post-process it: the judge sees strip_think(text) (the
   final answer only), MCQ parsing searches all of it (sbu.eval.mcq).
2. LLMJudge: asks a judge model (via OpenRouter) whether each candidate
   answer is medically equivalent to the reference answer.

Judging is deterministic (temperature 0) and every valid verdict is cached
on disk (jsonl keyed by sha256 of judge model + question + reference +
candidate), so re-runs never re-call the API for the same input.

Accuracy counts invalid (unparseable) verdicts as not correct; the number
of invalid verdicts is reported separately so it can be checked.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path

import torch

from sbu.config import EMBEDDING_API_BASE

logger = logging.getLogger(__name__)

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict medical exam grader. You compare a candidate answer "
    "against a reference answer to a medical question."
)

JUDGE_USER_TEMPLATE = """Question:
{question}

Reference answer:
{reference}

Candidate answer:
{candidate}

Is the candidate answer medically equivalent to the reference answer?
Judge only the final answer: it must reach the same conclusion (same
diagnosis, drug, value or option). Wording may differ. Extra correct detail
is fine; any contradiction, a different conclusion, hedging between several
answers, or no answer at all is incorrect. The reference may include an
explanation; only its answer matters.

Respond with JSON only: {{"correct": true}} or {{"correct": false}}"""


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks; drop an unclosed trailing block."""
    text = THINK_BLOCK.sub("", text)
    if "<think>" in text:  # generation stopped mid-reasoning
        text = text.split("<think>")[0]
    return text.strip()


def _prompt_sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def load_generations(path: str | Path) -> dict[str, dict]:
    """{id: {"prompt_sha", "response", "cut_off"}} from a generations jsonl
    (last wins). "cut_off" is missing in files written before it was
    recorded. A line cut short by a disconnect mid-write is skipped."""
    path = Path(path)
    cached: dict[str, dict] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cached[entry["id"]] = entry
    return cached


@torch.no_grad()
def generate_answers(
    model,
    tokenizer,
    questions: list[str],
    max_new_tokens: int = 512,
    batch_size: int = 4,
    use_chat_template: bool = True,
    temperature: float = 0.0,
    top_p: float = 1.0,
    ids: list[str] | None = None,
    cache_path: str | Path | None = None,
) -> list[str]:
    """
    The full generated text for each question, <think> reasoning included
    (an answer cut off mid-reasoning keeps everything it wrote).

    use_chat_template: wrap the question in the tokenizer's chat template
    when it has one (instruction/chat models); otherwise use a plain
    "Question: ...\\nAnswer:" prompt.
    temperature: 0 = greedy; > 0 = sampling with top_p. Reasoning models
    (Qwen3) can loop under greedy decoding; seed torch for reproducibility.
    cache_path + ids: resumable generation. Responses already in the jsonl
    for the same id AND the same prompt are reused; the rest are generated
    and appended after every batch, so an interruption loses at most one
    batch. Without a cache, everything is generated. Each cache line also
    records "cut_off": the answer filled max_new_tokens without an EOS token,
    i.e. it stopped mid-text.
    """
    if cache_path is not None and (ids is None or len(ids) != len(questions)):
        raise ValueError("cache_path needs one id per question")
    sampling = (
        {"do_sample": True, "temperature": temperature, "top_p": top_p}
        if temperature > 0
        else {"do_sample": False}
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def build_prompt(question: str) -> str:
        if use_chat_template and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"Question: {question}\nAnswer:"

    prompts = [build_prompt(q) for q in questions]
    shas = [_prompt_sha(p) for p in prompts]
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos_ids = {
        getattr(tokenizer, "eos_token_id", None),
        *(eos if isinstance(eos, list) else [eos]),
    }
    eos_ids.discard(None)
    answers: list[str | None] = [None] * len(prompts)
    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None:
        cached = load_generations(cache)
        for i, (qid, sha) in enumerate(zip(ids, shas, strict=True)):
            if qid in cached and cached[qid]["prompt_sha"] == sha:
                answers[i] = cached[qid]["response"]
        done = sum(a is not None for a in answers)
        logger.info("%s: %d/%d already generated", cache.name, done, len(prompts))
        cache.parent.mkdir(parents=True, exist_ok=True)
    todo = [i for i, a in enumerate(answers) if a is None]

    device = next(model.parameters()).device if todo else None
    was_training = model.training if todo else False
    if todo:
        model.eval()
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"  # generation continues from the right
    try:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            enc = tokenizer(
                [prompts[i] for i in batch], return_tensors="pt", padding=True
            )
            enc = enc.to(device)
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                **sampling,
            )
            new_tokens = out[:, enc["input_ids"].shape[1] :]
            texts = [
                tokenizer.decode(seq, skip_special_tokens=True) for seq in new_tokens
            ]
            cut_offs = [
                len(seq) >= max_new_tokens and not eos_ids & set(seq.tolist())
                for seq in new_tokens
            ]
            for i, text in zip(batch, texts, strict=True):
                answers[i] = text
            if cache is not None:
                with open(cache, "a", encoding="utf-8") as f:
                    for i, text, cut in zip(batch, texts, cut_offs, strict=True):
                        entry = {
                            "id": ids[i],
                            "prompt_sha": shas[i],
                            "response": text,
                            "cut_off": cut,
                        }
                        f.write(json.dumps(entry) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                done = sum(a is not None for a in answers)
                logger.info("%s: %d/%d generated", cache.name, done, len(prompts))
    finally:
        tokenizer.padding_side = padding_side
        if todo:
            model.train(was_training)
    return answers


def _parse_verdict(content: str) -> bool | None:
    """Extract {"correct": bool} from the judge reply; None if unparseable."""
    candidates = [content]
    match = re.search(r"\{.*?\}", content, re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            value = json.loads(candidate).get("correct")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(value, bool):
            return value
    return None


class LLMJudge:
    """LLM-as-judge over OpenRouter with an on-disk verdict cache."""

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        cache_path: str | Path | None = None,
        api_base: str = EMBEDDING_API_BASE,
        api_key: str | None = None,
        client=None,
    ):
        """
        Args:
            model:      judge model name on OpenRouter
            cache_path: jsonl file for cached verdicts (None = no cache)
            api_base:   OpenAI-compatible base URL (OpenRouter by default)
            api_key:    defaults to the OPENROUTER_API_KEY env variable
            client:     injected OpenAI-compatible client (for tests)
        """
        self.model = model
        if client is None:
            from openai import OpenAI

            api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENROUTER_API_KEY not set. Add it to your .env file."
                )
            client = OpenAI(api_key=api_key, base_url=api_base)
        self._client = client

        self._cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, bool] = {}
        if self._cache_path and self._cache_path.exists():
            with open(self._cache_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        entry = json.loads(line)
                        self._cache[entry["key"]] = entry["correct"]

    def _key(self, question: str, reference: str, candidate: str) -> str:
        payload = json.dumps([self.model, question, reference, candidate])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def judge(self, question: str, reference: str, candidate: str) -> bool | None:
        """True/False verdict, or None if the judge reply was unparseable."""
        key = self._key(question, reference, candidate)
        if key in self._cache:
            return self._cache[key]

        response = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=20,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_USER_TEMPLATE.format(
                        question=question, reference=reference, candidate=candidate
                    ),
                },
            ],
        )
        verdict = _parse_verdict(response.choices[0].message.content or "")

        # Only valid verdicts are cached; invalid ones are retried next run
        if verdict is not None:
            self._cache[key] = verdict
            if self._cache_path:
                self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self._cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "correct": verdict}) + "\n")
        return verdict

    def evaluate(
        self,
        questions: list[str],
        references: list[str],
        candidates: list[str],
    ) -> dict:
        """
        Returns {"accuracy", "n", "correct", "invalid", "verdicts"}.
        Invalid verdicts count as not correct.
        """
        if not questions:
            raise ValueError("evaluate needs at least one question")
        verdicts = [
            self.judge(q, r, c)
            for q, r, c in zip(questions, references, candidates, strict=True)
        ]
        correct = sum(v is True for v in verdicts)
        return {
            "accuracy": correct / len(verdicts),
            "n": len(verdicts),
            "correct": correct,
            "invalid": sum(v is None for v in verdicts),
            "verdicts": verdicts,
        }
