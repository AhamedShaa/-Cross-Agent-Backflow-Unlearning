"""
Mixed-Batch Data Loader
========================

Creates batches that contain BOTH retain and forget samples.

Why mixed batches instead of alternating?
  Both losses contribute to the SAME gradient step. The model
  simultaneously learns to stay good on retain data and become
  uncertain on forget data. This is more stable than alternating
  between retain-only and forget-only updates.

Each sample is tagged:
  - Retain samples: have (input_ids, attention_mask, labels)
  - Forget samples: have (input_ids, attention_mask) but NO labels
    Because we are not teaching a correct answer — we are aligning
    a distribution. Only the input is needed.

Format: the model's chat template, exactly as evaluation presents a question
(sbu.eval.mcq, sbu.eval.judge.generate_answers), so unlearning acts on the
input the model is actually used with:
  - Retain: [user prompt, assistant answer]; CE only on the answer tokens
  - Forget: [user prompt] + generation prompt; the KL acts on the model's
    output distribution there (what it would answer)

Paper reference: Section 3.2.2
  "Each mini-batch contains both retain and forget samples tagged
   with a factor flag."
"""

import html
import itertools
import logging
import math

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

logger = logging.getLogger(__name__)

# What happens to a text longer than max_length (docs/decisions.md, D29):
# "cut" loses its start silently (left truncation), "raise" stops with the
# count and the longest (training texts), "warn" cuts and logs them (the
# dev curve's diagnostic texts)
LONG_TEXTS = ("cut", "raise", "warn")

# The marks of loss_view (docs/decisions.md, D32): the tokens CE predicts
# (retain), the tokens whose prediction the forget KL covers, and the box
# letter, where the entropy fallback is checked (KL there unless it fires)
VIEW_MARKS = ("CE", "KL", "fallback check")
NEXT_TOKEN = "[the next token after the text]"
_VIEW_STYLES = {
    "CE": "background:#cfe3f7",
    "KL": "background:#fbd9b4",
    "fallback check": "background:#f7b4b4;font-weight:bold;outline:2px solid #a11",
}


def format_qa_text(question: str, answer: str) -> str:
    """Plain text of a question/answer pair, as stored in the agent's memory."""
    return f"Question: {question}\nAnswer: {answer}"


def chat_prompt(tokenizer, prompt: str) -> str:
    """The user turn plus the assistant header: what the model answers from."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def chat_example(tokenizer, prompt: str, answer: str) -> str:
    """A full chat: the user prompt and the assistant's answer."""
    return tokenizer.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        tokenize=False,
    )


class UnlearningDataset(Dataset):
    """
    Dataset that holds both retain and forget samples.

    Each item returns:
        input_ids:      tokenized input
        attention_mask:  mask for padding
        labels:         target tokens (retain) or None-equivalent (forget)
        loss_mask:      forget: the logit positions the forget KL covers
                        (retain: the attention mask, unused)
        box_mask:       forget: the position predicting the \\boxed{} letter,
                        where the entropy fallback is checked (zeros for
                        retain and for forget items without an answer)
        is_forget:      boolean flag — True for forget, False for retain
    """

    def __init__(
        self,
        retain_encodings: dict,
        forget_encodings: dict,
    ):
        """
        Args:
            retain_encodings: tokenizer output for retain set
                              Must have: input_ids, attention_mask, labels
            forget_encodings: tokenizer output for forget set
                              Must have: input_ids, attention_mask; may have
                              loss_mask (default: the attention mask) and
                              box_mask (default: zeros, no fallback)
                              Labels are set to -100 (ignored in CE)
        """
        self.retain_ids = retain_encodings["input_ids"]
        self.retain_mask = retain_encodings["attention_mask"]
        self.retain_labels = retain_encodings["labels"]

        self.forget_ids = forget_encodings["input_ids"]
        self.forget_mask = forget_encodings["attention_mask"]
        self.forget_loss_mask = forget_encodings.get("loss_mask", self.forget_mask)
        self.forget_box_mask = forget_encodings.get(
            "box_mask", torch.zeros_like(self.forget_mask)
        )

        self.n_retain = len(self.retain_ids)
        self.n_forget = len(self.forget_ids)

    def __len__(self):
        # Total samples = retain + forget
        return self.n_retain + self.n_forget

    def __getitem__(self, idx):
        if idx < self.n_retain:
            # Retain sample
            return {
                "input_ids": self.retain_ids[idx],
                "attention_mask": self.retain_mask[idx],
                "labels": self.retain_labels[idx],
                "loss_mask": self.retain_mask[idx],
                "box_mask": torch.zeros_like(self.retain_mask[idx]),
                "is_forget": False,
            }
        else:
            # Forget sample — labels are all -100 (ignored)
            forget_idx = idx - self.n_retain
            dummy_labels = torch.full_like(self.forget_ids[forget_idx], fill_value=-100)
            return {
                "input_ids": self.forget_ids[forget_idx],
                "attention_mask": self.forget_mask[forget_idx],
                "labels": dummy_labels,
                "loss_mask": self.forget_loss_mask[forget_idx],
                "box_mask": self.forget_box_mask[forget_idx],
                "is_forget": True,
            }


def prepare_data(
    tokenizer,
    retain: list[dict],
    forget: list[dict],
    max_length: int = 512,
    long_texts: str = "cut",
) -> UnlearningDataset:
    """
    Tokenize retain and forget samples (chat template) into an
    UnlearningDataset.

    Args:
        tokenizer:  HuggingFace tokenizer with a chat template
        retain:     list of {"prompt": str, "answer": str}
        forget:     list of {"prompt": str} or {"prompt": str, "answer": str}.
                    Without an answer the forget input is the prompt up to
                    the assistant header and the KL covers all of it (v1).
                    With one (the original model's answer as generated, cut
                    off or not) the input is prompt + answer with no end of
                    turn, and the KL covers only the positions that predict
                    an answer token; the prompt is masked (v2). With
                    "spans" and "box" (v3) only the answer content
                    (encode_answers).
        max_length: max tokens. Longer samples lose their START (left
                    truncation), so a retain answer is never cut off.
        long_texts: "cut" (that), "raise" or "warn" (LONG_TEXTS; D29),
                    for the retain and the forget samples.

    Returns:
        UnlearningDataset ready for DataLoader
    """
    # Many causal LM tokenizers (e.g. Llama) ship without a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sides = tokenizer.padding_side, tokenizer.truncation_side
    tokenizer.padding_side, tokenizer.truncation_side = "right", "left"
    try:
        # Retain: full chats; CE only on the answer tokens. The generation
        # prompt is a prefix of the full chat, so the answer is the last
        # len(full) - len(prompt) tokens.
        full_texts = [chat_example(tokenizer, r["prompt"], r["answer"]) for r in retain]
        prompt_texts = [chat_prompt(tokenizer, r["prompt"]) for r in retain]
        _long_texts(tokenizer, full_texts, max_length, long_texts, "retain")
        retain_enc = tokenizer(
            full_texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        unpadded = dict(add_special_tokens=False, padding=False, truncation=False)
        full_lens = [len(ids) for ids in tokenizer(full_texts, **unpadded)["input_ids"]]
        prompt_lens = [
            len(ids) for ids in tokenizer(prompt_texts, **unpadded)["input_ids"]
        ]
        labels = torch.full_like(retain_enc["input_ids"], -100)
        for row, start, end in _answer_spans(retain_enc, full_lens, prompt_lens):
            labels[row, start:end] = retain_enc["input_ids"][row, start:end]
        retain_enc["labels"] = labels

    finally:
        tokenizer.padding_side, tokenizer.truncation_side = sides

    forget_enc = encode_answers(tokenizer, forget, max_length, long_texts, "forget")
    return UnlearningDataset(retain_enc, forget_enc)


def _long_texts(
    tokenizer, texts: list[str], max_length: int, mode: str, what: str
) -> None:
    """Texts longer than max_length lose their start (left truncation):
    silently ("cut"), not at all ("raise"), or logged ("warn"); D29."""
    if mode not in LONG_TEXTS:
        raise ValueError(f"long_texts must be one of {LONG_TEXTS}, not {mode!r}")
    if mode == "cut":
        return
    lengths = [
        len(ids)
        for ids in tokenizer(texts, padding=False, truncation=False)["input_ids"]
    ]
    over = [n for n in lengths if n > max_length]
    if not over:
        return
    message = (
        f"{len(over)} of {len(texts)} {what} texts are longer than max_length "
        f"{max_length} tokens (longest {max(over)})"
    )
    if mode == "raise":
        raise ValueError(
            f"{message}: raise parameter.max_length (docs/decisions.md, D29)"
        )
    logger.warning("%s: their start is cut (docs/decisions.md, D29)", message)


def encode_answers(
    tokenizer,
    items: list[dict],
    max_length: int = 512,
    long_texts: str = "cut",
    what: str = "forget",
) -> dict:
    """
    The forget encoding: chat prompt (user turn + assistant header), plus
    the answer when every item has one ({"prompt", "answer"}), with no end
    of turn. Right padding, left truncation. With answers, "loss_mask" marks
    the logit positions that predict an answer token (logits at t predict
    token t + 1: positions start - 1 ... end - 2 of an answer at start ...
    end - 1), so the prompt is masked; without, the KL covers the prompt
    (v1). Items with "spans" (v3, answer-token unlearning) narrow
    "loss_mask" to the answer content and add "full_mask" and "box_mask"
    (_content_masks). Also the dev curve's sequences (forget and dev
    answers). Two forget inputs of docs/decisions.md, D24/D25:
    {"prompt", "kl_text"} (the query after retrieved memories): the KL
    covers the positions from kl_text's first token on, not the memories;
    {"text"} (a stored memory): the text as it is, without the chat
    template, the KL on all of it. long_texts: what happens to a text
    longer than max_length (LONG_TEXTS; D29); `what` names the texts in
    that message.
    """
    if any("answer" in i for i in items) and not all("answer" in i for i in items):
        raise ValueError("give an answer for every forget sample or for none")
    if any("text" in i for i in items) and not all("text" in i for i in items):
        raise ValueError("give a stored text for every forget sample or for none")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    sides = tokenizer.padding_side, tokenizer.truncation_side
    tokenizer.padding_side, tokenizer.truncation_side = "right", "left"
    try:
        if items and "text" in items[0]:
            prompts = texts = [i["text"] for i in items]  # no chat template
        else:
            prompts = [chat_prompt(tokenizer, i["prompt"]) for i in items]
            texts = [
                p + i.get("answer", "") for p, i in zip(prompts, items, strict=True)
            ]
        _long_texts(tokenizer, texts, max_length, long_texts, what)
        encoding = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        if items and "answer" in items[0]:
            unpadded = dict(add_special_tokens=False, padding=False, truncation=False)
            full_lens = [len(ids) for ids in tokenizer(texts, **unpadded)["input_ids"]]
            prompt_lens = [
                len(ids) for ids in tokenizer(prompts, **unpadded)["input_ids"]
            ]
            loss_mask = torch.zeros_like(encoding["attention_mask"])
            for row, start, end in _answer_spans(encoding, full_lens, prompt_lens):
                loss_mask[row, max(start - 1, 0) : end - 1] = 1
            encoding["loss_mask"] = loss_mask
            if "spans" in items[0]:
                _content_masks(tokenizer, encoding, items, prompts, texts)
        elif items and "kl_text" in items[0]:
            starts = [
                p.rfind(i["kl_text"]) for p, i in zip(prompts, items, strict=True)
            ]
            if min(starts) < 0:
                raise ValueError("kl_text must occur in its prompt")
            encoding["loss_mask"] = _from_offset_mask(
                tokenizer, encoding, texts, starts
            )
    finally:
        tokenizer.padding_side, tokenizer.truncation_side = sides
    return encoding


def _content_masks(tokenizer, encoding, items, prompts, texts) -> None:
    """
    Answer-content masks (v3), from character spans of each answer
    ({"spans": [(start, end), ...], "box": (start, end) | None}, offsets in
    the answer text): "full_mask" = every answer position (the v2 mask),
    "loss_mask" = only the positions predicting a token that overlaps a
    span, "box_mask" = the position predicting the box letter's first token.
    """
    offsets = tokenizer(
        texts,
        add_special_tokens=False,
        padding=False,
        truncation=False,
        return_offsets_mapping=True,
    )["offset_mapping"]
    real_lens = encoding["attention_mask"].sum(dim=1)
    encoding["full_mask"] = encoding["loss_mask"]
    loss_mask = torch.zeros_like(encoding["attention_mask"])
    box_mask = torch.zeros_like(encoding["attention_mask"])
    for row, (item, prompt, spans) in enumerate(
        zip(items, prompts, offsets, strict=True)
    ):
        shift = len(spans) - int(real_lens[row])  # tokens cut by left truncation
        base = len(prompt)  # answer offsets -> full-text offsets
        for start, end in item["spans"]:
            for i in _token_hits(spans, base + start, base + end, shift):
                loss_mask[row, i - shift - 1] = 1  # logit at t predicts t + 1
        if item.get("box") is not None:
            start, end = item["box"]
            hits = _token_hits(spans, base + start, base + end, shift)
            if hits:
                box_mask[row, hits[0] - shift - 1] = 1
    encoding["loss_mask"] = loss_mask
    encoding["box_mask"] = box_mask


def _from_offset_mask(tokenizer, encoding, texts, starts: list[int]) -> torch.Tensor:
    """1 at the positions of the tokens that start at or after each text's
    character `start` (left truncation and right padding as in `encoding`)."""
    offsets = tokenizer(
        texts,
        add_special_tokens=False,
        padding=False,
        truncation=False,
        return_offsets_mapping=True,
    )["offset_mapping"]
    real_lens = encoding["attention_mask"].sum(dim=1)
    mask = torch.zeros_like(encoding["attention_mask"])
    for row, (spans, start) in enumerate(zip(offsets, starts, strict=True)):
        shift = len(spans) - int(real_lens[row])  # tokens cut by left truncation
        for i, (a, _) in enumerate(spans):
            if a >= start and i - shift >= 0:
                mask[row, i - shift] = 1
    return mask


def _token_hits(offsets, start: int, end: int, shift: int) -> list[int]:
    """Indices of the tokens (character offsets) overlapping [start, end)
    that survive left truncation by `shift` and have a predicting logit."""
    return [
        i
        for i, (a, b) in enumerate(offsets)
        if a < end and b > start and i - shift >= 1
    ]


def _answer_spans(encoding, full_lens: list[int], prompt_lens: list[int]):
    """(row, start, end) of each answer in right-padded, left-truncated
    encodings: the generation prompt is a prefix of the full text, so the
    answer is its last len(full) - len(prompt) tokens."""
    real_lens = encoding["attention_mask"].sum(dim=1)
    for row, (full, prompt) in enumerate(zip(full_lens, prompt_lens, strict=True)):
        end = int(real_lens[row])
        yield row, max(end - (full - prompt), 0), end


class MixedBatchSampler(Sampler[list[int]]):
    """
    Batches of UnlearningDataset indices that ALWAYS hold both kinds:
    (batch_size - forget_per_batch) retain + forget_per_batch forget samples.

    A plain shuffle cannot guarantee that: with 500 retain + 100 forget and
    batch size 2, ~70% of random batches have no forget sample at all.

    One epoch is one shuffled pass over the retain set. The forget set is
    smaller, so it is cycled (reshuffled on every pass): at 500 retain and
    100 forget with 1 + 1 per batch, each forget sample appears ~5x per epoch.

    With num_batches, an epoch is exactly num_batches batches instead (a
    fixed training length, independent of the retain size): the retain set
    is cycled too, reshuffled on every pass.

    Epoch e's order depends only on (seed, e), like PyTorch's
    DistributedSampler: set_epoch(e) reproduces it exactly, which is how an
    interrupted training run resumes at the same batch. Without set_epoch,
    each new iteration moves on to the next epoch's order.
    """

    def __init__(
        self,
        n_retain: int,
        n_forget: int,
        batch_size: int,
        forget_per_batch: int,
        seed: int = 0,
        num_batches: int | None = None,
    ):
        if not 1 <= forget_per_batch < batch_size:
            raise ValueError("need 1 <= forget_per_batch < batch_size")
        if n_retain < 1 or n_forget < 1:
            raise ValueError("need at least one retain and one forget sample")
        self.n_retain = n_retain
        self.n_forget = n_forget
        self.forget_per_batch = forget_per_batch
        self.retain_per_batch = batch_size - forget_per_batch
        self.seed = seed
        self.num_batches = num_batches
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """The next iteration yields this epoch's order."""
        self.epoch = epoch

    def __len__(self) -> int:
        if self.num_batches is not None:
            return self.num_batches
        return math.ceil(self.n_retain / self.retain_per_batch)

    @staticmethod
    def _stream(n: int, offset: int, generator: torch.Generator):
        """Indices offset ... offset + n - 1, reshuffled on every pass."""
        while True:
            for i in torch.randperm(n, generator=generator):
                yield offset + int(i)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        if self.num_batches is None:
            retain = torch.randperm(self.n_retain, generator=generator).tolist()
            forget = self._stream(self.n_forget, self.n_retain, generator)
            for start in range(0, self.n_retain, self.retain_per_batch):
                batch = retain[start : start + self.retain_per_batch]
                yield batch + [next(forget) for _ in range(self.forget_per_batch)]
            return
        retain = self._stream(
            self.n_retain,
            0,
            torch.Generator().manual_seed(
                int(torch.randint(2**31, (1,), generator=generator))
            ),
        )
        forget = self._stream(self.n_forget, self.n_retain, generator)
        for _ in range(self.num_batches):
            yield [next(retain) for _ in range(self.retain_per_batch)] + [
                next(forget) for _ in range(self.forget_per_batch)
            ]


def create_dataloader(
    dataset: UnlearningDataset,
    batch_size: int = 2,
    forget_per_batch: int = 1,
    seed: int = 0,
    num_batches: int | None = None,
) -> DataLoader:
    """DataLoader whose every batch mixes retain and forget samples."""
    sampler = MixedBatchSampler(
        dataset.n_retain,
        dataset.n_forget,
        batch_size,
        forget_per_batch,
        seed,
        num_batches,
    )
    return DataLoader(dataset, batch_sampler=sampler)


def split_batch(batch: dict) -> tuple[dict, dict]:
    """
    Split a mixed batch into retain and forget sub-batches.

    The DataLoader gives us a mixed batch. We need to separate them
    because retain samples go through CE loss and forget samples
    go through KL loss.

    Samples are padded to max_length (right padding); each sub-batch is
    trimmed to its longest sample, so short questions do not pay for it.

    Returns:
        retain_batch: {input_ids, attention_mask, labels} for retain samples
        forget_batch: {input_ids, attention_mask, loss_mask, box_mask} for
                      forget samples
    """
    is_forget = batch["is_forget"]
    retain_mask = ~is_forget
    forget_mask = is_forget

    retain_batch = None
    forget_batch = None

    if retain_mask.any():
        retain_batch = {
            "input_ids": batch["input_ids"][retain_mask],
            "attention_mask": batch["attention_mask"][retain_mask],
            "labels": batch["labels"][retain_mask],
        }

    if forget_mask.any():
        forget_batch = {
            "input_ids": batch["input_ids"][forget_mask],
            "attention_mask": batch["attention_mask"][forget_mask],
            "loss_mask": batch["loss_mask"][forget_mask],
            "box_mask": batch["box_mask"][forget_mask],
        }

    return _trim(retain_batch), _trim(forget_batch)


def _trim(sub_batch: dict | None) -> dict | None:
    """Drop the padding columns no sample in the sub-batch uses."""
    if sub_batch is None:
        return None
    width = int(sub_batch["attention_mask"].sum(dim=1).max())
    return {key: value[:, :width] for key, value in sub_batch.items()}


def loss_view(tokenizer, item: dict) -> list[tuple[str, str, int]]:
    """
    One UnlearningDataset item as the parameter unlearner sees it
    (docs/decisions.md, D32): its real tokens in runs of (mark, text,
    tokens), mark one of VIEW_MARKS or "" (no loss). The marks come from
    the trainer's own masks. Retain: "CE" where labels != -100 (the tokens
    CE predicts). Forget: loss_mask[t] ("KL") and box_mask[t] ("fallback
    check", only where loss_mask is set too, as the trainer checks it) mark
    the predicted token t + 1 (_content_masks). A covered last position
    predicts a token after the text: the run (mark, NEXT_TOKEN, 1). The
    tokens of a mark's runs add up to its mask count.
    """
    real = item["attention_mask"].bool()
    ids = item["input_ids"][real].tolist()
    marks = [""] * (len(ids) + 1)  # + the token after the text
    if item["is_forget"]:
        covered = item["loss_mask"][real].bool().tolist()
        letters = item["box_mask"][real].bool().tolist()
        for t, (kl, letter) in enumerate(zip(covered, letters, strict=True)):
            if kl:
                marks[t + 1] = "fallback check" if letter else "KL"
    else:
        for t, label in enumerate(item["labels"][real].tolist()):
            if label != -100:
                marks[t] = "CE"
    runs, start = [], 0
    for mark, group in itertools.groupby(marks[: len(ids)]):
        end = start + len(list(group))
        text = tokenizer.decode(ids[start:end], skip_special_tokens=False)
        runs.append((mark, text, end - start))
        start = end
    if marks[-1]:
        runs.append((marks[-1], NEXT_TOKEN, 1))
    return runs


def loss_view_text(runs: list[tuple[str, str, int]], limit: int = 300) -> str:
    """loss_view's runs as plain text: the token count of each mark, then the
    text with each marked run in ⟦mark: ...⟧; a run longer than `limit`
    characters shows its start and end around "[... N characters ...]"."""
    parts = []
    for mark, text, _ in runs:
        if len(text) > limit:
            half = limit // 2
            text = (
                f"{text[:half]} [... {len(text) - 2 * half} characters ...] "
                f"{text[-half:]}"
            )
        parts.append(f"⟦{mark}: {text}⟧" if mark else text)
    return f"{_mark_counts(runs)}\n{''.join(parts)}"


def loss_view_html(runs: list[tuple[str, str, int]], title: str) -> str:
    """loss_view's runs as an HTML block, the whole text: each marked run
    highlighted and labelled with its mark (the marks never rely on colour
    alone), in a scrolling box under `title` and the token count of each
    mark."""
    parts = [
        (
            f'<span style="{_VIEW_STYLES[mark]};color:#111" title="{mark}">'
            f"<sup>{mark}</sup>{html.escape(text)}</span>"
            if mark
            else html.escape(text)
        )
        for mark, text, _ in runs
    ]
    return (
        f"<h4>{html.escape(title)}</h4><p>{html.escape(_mark_counts(runs))}</p>"
        '<pre style="white-space:pre-wrap;max-height:32em;overflow:auto;'
        f'border:1px solid #999;padding:0.5em">{"".join(parts)}</pre>'
    )


def _mark_counts(runs: list[tuple[str, str, int]]) -> str:
    """ "Marked: KL 102 tokens, ..." in VIEW_MARKS order, or "No loss"."""
    counts = {mark: 0 for mark in VIEW_MARKS}
    for mark, _, tokens in runs:
        if mark:
            counts[mark] += tokens
    marked = [
        f"{mark} {n} token{'' if n == 1 else 's'}" for mark, n in counts.items() if n
    ]
    return f"Marked: {', '.join(marked)}" if marked else "No loss"
