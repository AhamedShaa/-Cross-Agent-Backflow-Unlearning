"""Toy tokenizer shared by eval tests (deterministic, word level, offline)."""

import torch
from transformers import BatchEncoding


class ToyTokenizer:
    """Word-level tokenizer with a growing vocabulary."""

    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    chat_template = None

    def __init__(self, vocab_limit: int = 50):
        self.vocab = {"<pad>": 0, "<eos>": 1}
        self.vocab_limit = vocab_limit
        self.padding_side = "right"

    def _id(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab[word] = 2 + (len(self.vocab) - 2) % (self.vocab_limit - 2)
        return self.vocab[word]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self._id(w) for w in text.split()]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        inverse = {v: k for k, v in self.vocab.items()}
        words = [inverse.get(int(i), "?") for i in ids]
        if skip_special_tokens:
            words = [w for w in words if w not in ("<pad>", "<eos>")]
        return " ".join(words)

    def __call__(self, texts, return_tensors="pt", padding=True, **kwargs):
        encoded = [self.encode(t) for t in texts]
        max_length = kwargs.get("max_length")
        if kwargs.get("truncation") and max_length:
            encoded = [e[:max_length] for e in encoded]
        width = max(len(e) for e in encoded)
        ids, mask = [], []
        for e in encoded:
            pad = [self.pad_token_id] * (width - len(e))
            if self.padding_side == "left":
                ids.append(pad + e)
                mask.append([0] * len(pad) + [1] * len(e))
            else:
                ids.append(e + pad)
                mask.append([1] * len(e) + [0] * len(pad))
        return BatchEncoding(
            {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
        )
