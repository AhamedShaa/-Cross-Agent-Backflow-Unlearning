import pytest
import torch

from sbu.parameter.data import (
    MixedBatchSampler,
    create_dataloader,
    prepare_data,
    split_batch,
)


class TinyTokenizer:
    """Minimal stand-in for a HF tokenizer (right padding, no pad token)."""

    eos_token = "<eos>"
    pad_token = None
    pad_id = 0

    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        ids, mask = [], []
        for text in texts:
            toks = [len(w) + 1 for w in text.split()][:max_length]
            pad = max_length - len(toks)
            ids.append(toks + [self.pad_id] * pad)
            mask.append([1] * len(toks) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(mask),
        }


def _dataset():
    tok = TinyTokenizer()
    retain = [{"question": "what is x", "answer": "y"}]
    forget = [{"question": "forget me"}, {"question": "and me too"}]
    return tok, prepare_data(tok, retain, forget, max_length=12)


def test_pad_token_guard():
    tok, _ = _dataset()
    assert tok.pad_token == tok.eos_token


def test_retain_padding_is_ignored_in_labels():
    _, ds = _dataset()
    item = ds[0]
    assert not item["is_forget"]
    assert (item["labels"][item["attention_mask"] == 0] == -100).all()
    assert (item["labels"][item["attention_mask"] == 1] != -100).all()


def test_forget_items_have_no_targets():
    _, ds = _dataset()
    assert len(ds) == 3
    assert ds[1]["is_forget"] and (ds[1]["labels"] == -100).all()


def test_split_batch_partitions_mixed_batch():
    _, ds = _dataset()
    batch = next(iter(create_dataloader(ds, batch_size=3, forget_per_batch=2)))
    retain, forget = split_batch(batch)
    assert retain["input_ids"].shape[0] == 1
    assert forget["input_ids"].shape[0] == 2
    assert "labels" not in forget


def _epochs(sampler, n=2):
    return [list(sampler) for _ in range(n)]


def test_every_batch_mixes_retain_and_forget():
    sampler = MixedBatchSampler(
        n_retain=500, n_forget=100, batch_size=2, forget_per_batch=1
    )
    batches = list(sampler)
    assert len(batches) == len(sampler) == 500
    for batch in batches:
        assert len(batch) == 2
        assert sum(i >= 500 for i in batch) == 1  # exactly one forget index


def test_epoch_covers_retain_once_and_cycles_forget():
    sampler = MixedBatchSampler(
        n_retain=7, n_forget=3, batch_size=3, forget_per_batch=1
    )
    batches = list(sampler)
    assert len(batches) == 4  # ceil(7 / 2)
    retain = [i for b in batches for i in b if i < 7]
    forget = [i for b in batches for i in b if i >= 7]
    assert sorted(retain) == list(range(7))
    assert set(forget) == {7, 8, 9} and len(forget) == 4


def test_new_order_each_epoch_reproducible_by_seed():
    first, second = _epochs(MixedBatchSampler(50, 10, 2, 1, seed=1))
    assert first != second
    assert _epochs(MixedBatchSampler(50, 10, 2, 1, seed=1)) == [first, second]
    assert _epochs(MixedBatchSampler(50, 10, 2, 1, seed=2))[0] != first


@pytest.mark.parametrize("forget_per_batch", [0, 2])
def test_batch_must_hold_both_kinds(forget_per_batch):
    with pytest.raises(ValueError, match="forget_per_batch"):
        MixedBatchSampler(10, 5, batch_size=2, forget_per_batch=forget_per_batch)
