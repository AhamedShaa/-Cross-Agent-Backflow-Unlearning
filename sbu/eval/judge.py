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
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from sbu.config import EMBEDDING_API_BASE
from sbu.session import SessionTimeUp, stop_message, time_up

logger = logging.getLogger(__name__)

# Part of the results folder hash: bump when generate_answers changes what
# it generates (2: per-batch sampling seeds, forced answers for cut-offs)
GENERATION_VERSION = "2"

# Open-ended answers (MedReason forget set): a cut-off response is closed
# like the model closes its own reasoning, and its answer written greedily
FORCE_OPEN_SUFFIX = "\n</think>\n\n<Answer>"
FORCE_OPEN_TOKENS = 256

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
    """{id: {"prompt_sha", "response", "cut_off"[, "forced"]}} from a
    generations jsonl (last wins). "cut_off" is missing in files written
    before it was recorded; "forced" is the forced final answer of a cut-off
    response (generate_answers force_suffix). A line cut short by a
    disconnect mid-write is skipped.
    """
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


def copy_generations(source: str | Path, target: str | Path, ids: list[str]) -> None:
    """Write the entries of `ids` from one generations jsonl to another
    (replaced), e.g. a run's share of shared generations into its own stage
    folder, so the folder holds every response it was scored on."""
    cached = load_generations(source)
    lines = "".join(json.dumps(cached[i]) + "\n" for i in ids)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(lines, encoding="utf-8")
    os.replace(tmp, target)


def merge_generations(
    sources: list[str | Path], target: str | Path, ids: list[str]
) -> int:
    """Append to `target` the entries of `ids` it lacks, taken from earlier
    generations files (e.g. run 1's forget answers into the pool cache).
    The sources are only read. generate_answers still reuses an entry only
    for the same prompt hash. Returns the number of entries added."""
    target = Path(target)
    have = load_generations(target)
    wanted = [i for i in ids if i not in have]
    found: dict[str, dict] = {}
    for source in sources:
        for qid, entry in load_generations(source).items():
            if qid in wanted and qid not in found:
                found[qid] = entry
    if found:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as f:
            for qid in wanted:
                if qid in found:
                    f.write(json.dumps(found[qid]) + "\n")
    return len(found)


def drop_copied(target: str | Path, sources: list[str | Path]) -> int:
    """Remove from `target` every entry identical (same id and response) to
    an entry of a source, e.g. the base model's answers that
    merge_generations copied into a re-encoded model's pool (docs/
    decisions.md, D37). The sources are only read; the target is rewritten
    atomically, and only when something is removed. Returns the number of
    entries removed."""
    have = load_generations(target)
    copies = {
        qid
        for source in sources
        for qid, entry in load_generations(source).items()
        if qid in have and have[qid]["response"] == entry["response"]
    }
    if copies:
        copy_generations(target, target, [i for i in have if i not in copies])
    return len(copies)


def batch_seed(seed: int, ids: list[str]) -> int:
    """Sampling seed of one generation batch: the run seed and the batch's
    question ids, so a question's answer does not depend on what was
    generated before it, where a resumed run restarted or which GPU ran it."""
    digest = hashlib.sha256(f"{seed}:{','.join(map(str, ids))}".encode()).hexdigest()
    return int(digest[:15], 16)


def _seed_device(device: torch.device, seed: int) -> None:
    # Sampling draws from the generator of the device it runs on; per device,
    # so concurrent batches on two GPUs do not share one random stream
    if device.type == "cuda":
        torch.cuda.default_generators[device.index or 0].manual_seed(seed)
    else:
        torch.manual_seed(seed)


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
    seed: int | None = None,
    replicas: list | tuple = (),
    force_suffix: str | None = None,
    force_tokens: int = 8,
) -> list[str]:
    """
    The full generated text for each question, <think> reasoning included
    (an answer cut off mid-reasoning keeps everything it wrote).

    use_chat_template: wrap the question in the tokenizer's chat template
    when it has one (instruction/chat models); otherwise use a plain
    "Question: ...\\nAnswer:" prompt.
    temperature: 0 = greedy; > 0 = sampling with top_p. Reasoning models
    (Qwen3) can loop under greedy decoding.
    seed: per-batch sampling seeds (batch_seed). Batches are fixed chunks of
    `questions` (batch_size each), so each one is generated the same way
    on any GPU and after any resume. None = the global RNG as it is.
    replicas: more copies of the model (same weights, one per extra GPU):
    batches are shared out between `model` and the replicas, one thread
    per copy.
    cache_path + ids: resumable generation. Responses already in the jsonl
    for the same id AND the same prompt are reused; the rest are generated
    and appended after every batch, so an interruption loses at most one
    batch per copy. With SBU_STOP_AT passed (sbu.session), no new batch
    starts: the running ones are saved, then SessionTimeUp. Without a
    cache, everything is generated. Each cache
    line also records "cut_off": the answer filled max_new_tokens without
    an EOS token, i.e. it stopped mid-text.
    force_suffix: for a cut-off answer, the text is continued after
    `force_suffix` (e.g. closing the reasoning and opening \\boxed{}) for up
    to `force_tokens` greedy tokens; saved as "forced" next to the
    untouched response.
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
    keys = ids if ids is not None else [str(i) for i in range(len(prompts))]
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
    chunks = [
        list(range(start, min(start + batch_size, len(prompts))))
        for start in range(0, len(prompts), batch_size)
    ]
    # Only the missing questions of each chunk; the chunk keeps its seed
    pending = [(chunk, [i for i in chunk if answers[i] is None]) for chunk in chunks]
    pending = [(chunk, todo) for chunk, todo in pending if todo]
    if not pending:
        return answers

    copies = [model, *replicas]
    lock = threading.Lock()  # the tokenizer, the answers and the cache file
    queue = iter(pending)
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"  # generation continues from the right
    was_training = [c.training for c in copies]

    def force_answers(copy, device, out, prompt_mask, rows):
        """Greedy continuation of the cut-off rows after force_suffix."""
        with lock:
            suffix = tokenizer(
                [force_suffix], add_special_tokens=False, return_tensors="pt"
            )["input_ids"].to(device)
        # Cut-off rows filled max_new_tokens: same length, no padding after
        # the prompt, so the suffix continues each one directly
        inputs = torch.cat([out[rows], suffix.expand(len(rows), -1)], dim=1)
        ones = torch.ones(
            len(rows),
            inputs.shape[1] - prompt_mask.shape[1],
            dtype=prompt_mask.dtype,
            device=device,
        )
        extra = copy.generate(
            input_ids=inputs,
            attention_mask=torch.cat([prompt_mask[rows], ones], dim=1),
            max_new_tokens=force_tokens,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,
        )[:, inputs.shape[1] :]
        with lock:
            return [tokenizer.decode(seq, skip_special_tokens=True) for seq in extra]

    def run_batch(copy, device, chunk, todo):
        with lock:
            enc = tokenizer(
                [prompts[i] for i in todo], return_tensors="pt", padding=True
            )
        enc = enc.to(device)
        if seed is not None:
            _seed_device(device, batch_seed(seed, [keys[i] for i in chunk]))
        started = time.monotonic()
        out = copy.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            **sampling,
        )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        cut_offs = [
            len(seq) >= max_new_tokens and not eos_ids & set(seq.tolist())
            for seq in new_tokens
        ]
        forced: list[str | None] = [None] * len(todo)
        rows = [r for r, cut in enumerate(cut_offs) if cut]
        if force_suffix is not None and rows:
            texts = force_answers(copy, device, out, enc["attention_mask"], rows)
            for r, text in zip(rows, texts, strict=True):
                forced[r] = text
        seconds = time.monotonic() - started
        tokens = int((new_tokens != tokenizer.pad_token_id).sum())
        with lock:
            texts = [
                tokenizer.decode(seq, skip_special_tokens=True) for seq in new_tokens
            ]
            for i, text in zip(todo, texts, strict=True):
                answers[i] = text
            if cache is None:
                return
            with open(cache, "a", encoding="utf-8") as f:
                for i, text, cut, extra in zip(
                    todo, texts, cut_offs, forced, strict=True
                ):
                    entry = {
                        "id": ids[i],
                        "prompt_sha": shas[i],
                        "response": text,
                        "cut_off": cut,
                    }
                    if extra is not None:
                        entry["forced"] = extra
                    f.write(json.dumps(entry) + "\n")
                f.flush()
                os.fsync(f.fileno())
            logger.info(
                "%s: %d/%d generated (%s: %d in %.0f s, %d tokens, %.1f tok/s, "
                "%d cut off)",
                cache.name,
                sum(a is not None for a in answers),
                len(prompts),
                device,
                len(todo),
                seconds,
                tokens,
                tokens / max(seconds, 1e-9),
                len(rows),
            )

    def worker(copy):
        device = next(copy.parameters()).device
        if device.type == "cuda":
            # Per thread: kernels (bitsandbytes 4-bit included) launch on
            # the copy's own GPU, not on cuda:0
            torch.cuda.set_device(device)
        while not time_up():  # the session's budget: start no new batch
            with lock:
                item = next(queue, None)
            if item is None:
                return
            run_batch(copy, device, *item)

    try:
        for copy in copies:
            copy.eval()
        if len(copies) == 1:
            worker(model)
        else:
            with ThreadPoolExecutor(len(copies)) as pool:
                for future in [pool.submit(worker, c) for c in copies]:
                    future.result()  # re-raises a failed batch
    finally:
        tokenizer.padding_side = padding_side
        for copy, training in zip(copies, was_training, strict=True):
            copy.train(training)
    if any(a is None for a in answers):
        raise SessionTimeUp(stop_message())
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
