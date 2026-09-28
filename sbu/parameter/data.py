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

Paper reference: Section 3.2.2
  "Each mini-batch contains both retain and forget samples tagged
   with a factor flag."
"""

import torch
from torch.utils.data import DataLoader, Dataset


def format_qa_text(question: str, answer: str) -> str:
    """Text format for question/answer pairs in training and MIA scoring."""
    return f"Question: {question}\nAnswer: {answer}"


def format_question_text(question: str) -> str:
    """Text format for forget samples (question only, no target answer)."""
    return f"Question: {question}"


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
    retain_texts: list[dict],
    forget_texts: list[dict],
    max_length: int = 512,
) -> UnlearningDataset:
    """
    Tokenize retain and forget texts into an UnlearningDataset.

    Args:
        tokenizer: HuggingFace tokenizer
        retain_texts: list of {"question": str, "answer": str}
        forget_texts: list of {"question": str}  (no answer needed)
        max_length: max token length

    Returns:
        UnlearningDataset ready for DataLoader
    """
    # Many causal LM tokenizers (e.g. Llama) ship without a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Retain: tokenize question+answer pairs
    retain_inputs = [
        format_qa_text(item["question"], item["answer"]) for item in retain_texts
    ]
    retain_enc = tokenizer(
        retain_inputs,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    # For causal LM, labels = input_ids (the loss shifts them by one).
    # Padding positions are excluded from the loss.
    labels = retain_enc["input_ids"].clone()
    labels[retain_enc["attention_mask"] == 0] = -100
    retain_enc["labels"] = labels

    # Forget: tokenize questions only (no target answer)
    forget_inputs = [format_question_text(item["question"]) for item in forget_texts]
    forget_enc = tokenizer(
        forget_inputs,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    return UnlearningDataset(retain_enc, forget_enc)


def create_dataloader(
    dataset: UnlearningDataset,
    batch_size: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    """Create a DataLoader from the UnlearningDataset."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def split_batch(batch: dict) -> tuple[dict, dict]:
    """
    Split a mixed batch into retain and forget sub-batches.

    The DataLoader gives us a mixed batch. We need to separate them
    because retain samples go through CE loss and forget samples
    go through KL loss.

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

    return retain_batch, forget_batch
