"""Toy tokenizer shared by eval tests (deterministic, word level, offline)."""

import torch
from transformers import BatchEncoding


class ToyTokenizer:
    """
    Word-level tokenizer with a growing vocabulary.

    multi_token_letters=True makes " A".." D" encode to two tokens each, to
    exercise the multi-token MCQ scoring path.
    """

    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    chat_template = None

    def __init__(self, multi_token_letters: bool = False, vocab_limit: int = 50):
        self.vocab = {"<pad>": 0, "<eos>": 1}
        self.multi = multi_token_letters
        self.vocab_limit = vocab_limit
        self.padding_side = "right"

    def _id(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab[word] = 2 + (len(self.vocab) - 2) % (self.vocab_limit - 2)
        return self.vocab[word]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        words = text.split()
        if self.multi and len(words) == 1 and words[0] in "ABCD":
            return [self._id(words[0]), self._id(words[0] + "_tail")]
        return [self._id(w) for w in words]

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
