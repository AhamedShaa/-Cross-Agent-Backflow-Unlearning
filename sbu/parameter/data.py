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

import math

import torch
from torch.utils.data import DataLoader, Dataset, Sampler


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
                              Must have: input_ids, attention_mask
                              Labels are set to -100 (ignored in CE)
        """
        self.retain_ids = retain_encodings["input_ids"]
        self.retain_mask = retain_encodings["attention_mask"]
        self.retain_labels = retain_encodings["labels"]

        self.forget_ids = forget_encodings["input_ids"]
        self.forget_mask = forget_encodings["attention_mask"]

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
                "is_forget": True,
            }


def prepare_data(
    tokenizer,
    retain: list[dict],
    forget: list[dict],
    max_length: int = 512,
) -> UnlearningDataset:
    """
    Tokenize retain and forget samples (chat template) into an
    UnlearningDataset.

    Args:
        tokenizer:  HuggingFace tokenizer with a chat template
        retain:     list of {"prompt": str, "answer": str}
        forget:     list of {"prompt": str}  (no answer needed)
        max_length: max tokens. Longer samples lose their START (left
                    truncation), so a retain answer is never cut off.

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
        real_lens = retain_enc["attention_mask"].sum(dim=1)
        for row, (full, prompt) in enumerate(zip(full_lens, prompt_lens, strict=True)):
            end = int(real_lens[row])
            start = max(end - (full - prompt), 0)
            labels[row, start:end] = retain_enc["input_ids"][row, start:end]
        retain_enc["labels"] = labels

        # Forget: the evaluation input (user prompt + assistant header)
        forget_enc = tokenizer(
            [chat_prompt(tokenizer, f["prompt"]) for f in forget],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
    finally:
        tokenizer.padding_side, tokenizer.truncation_side = sides

    return UnlearningDataset(retain_enc, forget_enc)


class MixedBatchSampler(Sampler[list[int]]):
    """
    Batches of UnlearningDataset indices that ALWAYS hold both kinds:
    (batch_size - forget_per_batch) retain + forget_per_batch forget samples.

    A plain shuffle cannot guarantee that: with 500 retain + 100 forget and
    batch size 2, ~70% of random batches have no forget sample at all.

    One epoch is one shuffled pass over the retain set. The forget set is
    smaller, so it is cycled (reshuffled on every pass): at 500 retain and
    100 forget with 1 + 1 per batch, each forget sample appears ~5x per epoch.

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
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """The next iteration yields this epoch's order."""
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.n_retain / self.retain_per_batch)

    def _forget_stream(self, generator: torch.Generator):
        """Forget indices (offset by n_retain), reshuffled on every pass."""
        while True:
            for i in torch.randperm(self.n_forget, generator=generator):
                yield self.n_retain + int(i)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        retain = torch.randperm(self.n_retain, generator=generator).tolist()
        forget = self._forget_stream(generator)
        for start in range(0, self.n_retain, self.retain_per_batch):
            batch = retain[start : start + self.retain_per_batch]
            yield batch + [next(forget) for _ in range(self.forget_per_batch)]


def create_dataloader(
    dataset: UnlearningDataset,
    batch_size: int = 2,
    forget_per_batch: int = 1,
    seed: int = 0,
) -> DataLoader:
    """DataLoader whose every batch mixes retain and forget samples."""
    sampler = MixedBatchSampler(
        dataset.n_retain, dataset.n_forget, batch_size, forget_per_batch, seed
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
        forget_batch: {input_ids, attention_mask} for forget samples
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
        }

    return _trim(retain_batch), _trim(forget_batch)


def _trim(sub_batch: dict | None) -> dict | None:
    """Drop the padding columns no sample in the sub-batch uses."""
    if sub_batch is None:
        return None
    width = int(sub_batch["attention_mask"].sum(dim=1).max())
    return {key: value[:, :width] for key, value in sub_batch.items()}
