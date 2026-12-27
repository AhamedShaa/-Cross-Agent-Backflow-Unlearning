import re

import pytest
import torch

from sbu.parameter.data import (
    NEXT_TOKEN,
    MixedBatchSampler,
    create_dataloader,
    encode_answers,
    loss_view,
    loss_view_html,
    loss_view_text,
    prepare_data,
    split_batch,
)


class TinyTokenizer:
    """
    Minimal stand-in for a HF chat tokenizer: one token per word (id = word
    length + 1), padding/truncation sides honoured, no pad token at first.
    Chat template: "<user> {prompt} <assistant> [{answer} <end>]".
    """

    eos_token = "<eos>"
    pad_token = None
    pad_id = 0

    def __init__(self):
        self.padding_side = "right"
        self.truncation_side = "right"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
        text = f"<user> {messages[0]['content']} <assistant>"
        if len(messages) > 1:
            text += f" {messages[1]['content']} <end>"
        return text

    def __call__(
        self,
        texts,
        padding,
        truncation,
        max_length=None,
        return_tensors=None,
        add_special_tokens=True,
        return_offsets_mapping=False,
    ):
        if return_offsets_mapping:  # unpadded, like a fast tokenizer's
            return {
                "offset_mapping": [
                    [m.span() for m in re.finditer(r"\S+", text)] for text in texts
                ]
            }
        ids, mask = [], []
        for text in texts:
            toks = [self._token(w) for w in text.split()]
            if truncation and len(toks) > max_length:
                keep_end = self.truncation_side == "left"
                toks = toks[-max_length:] if keep_end else toks[:max_length]
            if padding != "max_length":
                ids.append(toks)
                continue
            pad = [self.pad_id] * (max_length - len(toks))
            right = self.padding_side == "right"
            ids.append(toks + pad if right else pad + toks)
            ones, zeros = [1] * len(toks), [0] * len(pad)
            mask.append(ones + zeros if right else zeros + ones)
        if padding != "max_length":
            return {"input_ids": ids}
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(mask),
        }

    def _token(self, word):
        return len(word) + 1


class WordTokenizer(TinyTokenizer):
    """TinyTokenizer with a word vocabulary, so ids decode back to words
    (joined by spaces)."""

    def __init__(self):
        super().__init__()
        self.words = ["<pad>"]  # id 0 = pad_id

    def _token(self, word):
        if word not in self.words:
            self.words.append(word)
        return self.words.index(word)

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self.words[int(i)] for i in ids)


ANSWER = "the answer is y"  # 4 words -> 4 tokens, + "<end>" = 5 labelled


def _dataset(max_length=12):
    tok = TinyTokenizer()
    retain = [{"prompt": "what is x", "answer": ANSWER}]
    forget = [{"prompt": "forget me"}, {"prompt": "and me too"}]
    return tok, prepare_data(tok, retain, forget, max_length=max_length)


def test_pad_token_guard():
    tok, _ = _dataset()
    assert tok.pad_token == tok.eos_token


def test_retain_labels_cover_only_the_answer():
    _, ds = _dataset()
    item = ds[0]
    assert not item["is_forget"]
    real = int(item["attention_mask"].sum())  # "<user> what is x <assistant>" + 5
    assert real == 10
    labelled = (item["labels"] != -100).nonzero().flatten().tolist()
    assert labelled == list(range(real - 5, real))  # answer + <end>, not the prompt
    assert (item["labels"][labelled] == item["input_ids"][labelled]).all()


def test_forget_input_is_the_generation_prompt():
    _, ds = _dataset()
    item = ds[1]
    assert item["is_forget"] and (item["labels"] == -100).all()
    real = item["input_ids"][item["attention_mask"] == 1].tolist()
    # "<user> forget me <assistant>" -> 4 tokens, ends at the assistant header
    assert real == [len(w) + 1 for w in "<user> forget me <assistant>".split()]


def test_long_sample_loses_its_start_not_the_answer():
    tok, ds = _dataset(max_length=7)
    item = ds[0]
    assert int(item["attention_mask"].sum()) == 7
    assert int((item["labels"] != -100).sum()) == 5  # whole answer kept
    assert (tok.padding_side, tok.truncation_side) == ("right", "right")  # restored


def test_split_batch_partitions_mixed_batch():
    _, ds = _dataset()
    batch = next(iter(create_dataloader(ds, batch_size=3, forget_per_batch=2)))
    retain, forget = split_batch(batch)
    assert retain["input_ids"].shape[0] == 1
    assert forget["input_ids"].shape[0] == 2
    assert "labels" not in forget


def test_split_batch_trims_unused_padding():
    _, ds = _dataset(max_length=12)
    batch = next(iter(create_dataloader(ds, batch_size=3, forget_per_batch=2)))
    retain, forget = split_batch(batch)
    assert retain["input_ids"].shape[1] == retain["labels"].shape[1] == 10
    assert forget["input_ids"].shape[1] == 5  # "<user> and me too <assistant>"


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


def test_set_epoch_reproduces_an_epoch_order():
    sampler = MixedBatchSampler(50, 10, 2, 1, seed=3)
    epochs = _epochs(sampler, n=3)
    again = MixedBatchSampler(50, 10, 2, 1, seed=3)
    again.set_epoch(2)
    assert list(again) == epochs[2]  # resume straight into epoch 2
    again.set_epoch(0)
    assert list(again) == epochs[0]


def _v2_dataset(max_length=20):
    tok = TinyTokenizer()
    retain = [{"prompt": "what is x", "answer": ANSWER}]
    # The real generation prompt ends with a newline; the toy one needs a space
    forget = [
        {"prompt": "forget me", "answer": " think a b"},  # cut off: no <end>
        {"prompt": "and me too", "answer": " think c"},
    ]
    return prepare_data(tok, retain, forget, max_length=max_length)


def test_forget_with_answers_covers_only_the_answer_tokens():
    ds = _v2_dataset()
    item = ds[1]  # "<user> forget me <assistant> think a b": answer = tokens 4-6
    real = int(item["attention_mask"].sum())
    assert real == 7  # prompt + answer, no end of turn
    # Logits at 3, 4, 5 predict the answer tokens 4, 5, 6; the prompt
    # positions 0-2 and the last position (predicts past the end) are masked
    assert item["loss_mask"].nonzero().flatten().tolist() == [3, 4, 5]
    assert (item["labels"] == -100).all()
    retain, forget = split_batch(
        next(iter(create_dataloader(ds, batch_size=3, forget_per_batch=2)))
    )
    assert forget["loss_mask"].shape == forget["input_ids"].shape


def test_forget_without_answers_keeps_the_v1_mask():
    _, ds = _dataset()
    item = ds[1]
    assert (item["loss_mask"] == item["attention_mask"]).all()
    assert not item["box_mask"].any()  # no answer letter: no fallback check


def test_box_mask_travels_with_the_forget_samples_only():
    tok = TinyTokenizer()
    answer = " think so (C) box C"
    last = answer.rindex("C")
    forget = [
        {
            "prompt": "forget me",
            "answer": answer,
            "box": (last, last + 1),
            "spans": [(last, last + 1)],
        }
    ]
    ds = prepare_data(tok, [{"prompt": "q", "answer": ANSWER}], forget, max_length=16)
    retain_item, forget_item = ds[0], ds[1]
    assert not retain_item["box_mask"].any()
    # "<user> forget me <assistant> think so (C) box C": position 7 predicts C
    assert forget_item["box_mask"].nonzero().flatten().tolist() == [7]
    _, sub = split_batch(
        next(iter(create_dataloader(ds, batch_size=2, forget_per_batch=1)))
    )
    assert sub["box_mask"].nonzero()[:, 1].tolist() == [7]
    assert sub["box_mask"].shape == sub["loss_mask"].shape


def test_forget_answers_for_all_or_none():
    tok = TinyTokenizer()
    forget = [{"prompt": "a", "answer": "b"}, {"prompt": "c"}]
    with pytest.raises(ValueError, match="every forget sample or for none"):
        prepare_data(tok, [{"prompt": "q", "answer": "a"}], forget, max_length=8)


def test_fixed_number_of_batches_cycles_the_retain_set():
    sampler = MixedBatchSampler(
        n_retain=5, n_forget=3, batch_size=8, forget_per_batch=4, num_batches=6
    )
    batches = list(sampler)
    assert len(batches) == len(sampler) == 6  # independent of the retain size
    for batch in batches:
        assert sum(i < 5 for i in batch) == 4 and sum(i >= 5 for i in batch) == 4
    retain = [i for b in batches for i in b if i < 5]
    assert sorted(retain[:5]) == list(range(5))  # each pass covers the set
    again = MixedBatchSampler(5, 3, 8, 4, num_batches=6)
    again.set_epoch(0)
    assert list(again) == batches  # reproducible, so a run resumes mid-way


def test_a_text_over_the_limit_raises_warns_or_is_cut(caplog):
    # docs/decisions.md, D29: training texts raise, the dev curve's warn
    tok = TinyTokenizer()
    # "<user> what is x <assistant> the answer is y <end>": 10 tokens
    retain = [{"prompt": "what is x", "answer": ANSWER}]
    forget = [{"prompt": "forget me"}]
    assert len(prepare_data(tok, retain, forget, max_length=10, long_texts="raise"))
    match = r"1 of 1 retain texts are longer than max_length 9 tokens \(longest 10\)"
    with pytest.raises(ValueError, match=match):
        prepare_data(tok, retain, forget, max_length=9, long_texts="raise")
    assert len(prepare_data(tok, retain, forget, max_length=9))  # default: cut
    with pytest.raises(ValueError, match="long_texts must be one of"):
        prepare_data(tok, retain, forget, max_length=9, long_texts="drop")
    # "<user> forget me <assistant> a b c": 7 tokens
    item = [{"prompt": "forget me", "answer": " a b c"}]
    assert encode_answers(tok, item, 7, "raise")["input_ids"].shape[1] == 7
    with pytest.raises(ValueError, match="1 of 1 forget texts"):
        encode_answers(tok, item, 6, "raise")
    with caplog.at_level("WARNING", logger="sbu.parameter.data"):
        encoding = encode_answers(tok, item, 6, "warn", "dev curve dev")
    assert encoding["input_ids"].shape[1] == 6  # cut, as before
    assert "1 of 1 dev curve dev texts are longer than max_length 6" in caplog.text


# docs/decisions.md, D32: the notebook's view of what each loss trains, from
# the trainer's own masks


def test_loss_view_marks_the_retain_tokens_ce_predicts():
    tok = WordTokenizer()
    retain = [{"prompt": "what is x", "answer": ANSWER}]
    ds = prepare_data(tok, retain, [{"prompt": "forget me"}], max_length=12)
    assert loss_view(tok, ds[0]) == [
        ("", "<user> what is x <assistant>", 5),
        ("CE", "the answer is y <end>", 5),
    ]


def test_loss_view_marks_the_predicted_answer_content():
    tok = WordTokenizer()
    answer = " think so </think> box C because cancer"
    box, cancer = answer.rindex("C"), answer.index("cancer")
    forget = [
        {
            "prompt": "forget me",
            "answer": answer,
            "box": (box, box + 1),
            "spans": [(box, box + 1), (cancer, cancer + 6)],
        }
    ]
    ds = prepare_data(tok, [{"prompt": "q", "answer": ANSWER}], forget, max_length=16)
    runs = loss_view(tok, ds[1])
    # The loss at position t trains the prediction of token t + 1: the
    # marked tokens are the box letter (the fallback check) and the option
    # text, never the reasoning
    assert runs == [
        ("", "<user> forget me <assistant> think so </think> box", 8),
        ("fallback check", "C", 1),
        ("", "because", 1),
        ("KL", "cancer", 1),
    ]
    assert sum(n for mark, _, n in runs if mark) == int(ds[1]["loss_mask"].sum())


@pytest.mark.parametrize(
    "item, runs",
    [
        # v1: the whole chat prompt
        (
            {"prompt": "forget me"},
            [("", "<user>", 1), ("KL", "forget me <assistant>", 3)],
        ),
        # Reading A after its memories: the KL from the query on (kl_text)
        (
            {"prompt": "context m1 question q", "kl_text": "question q"},
            [("", "<user> context m1 question", 4), ("KL", "q <assistant>", 2)],
        ),
        # Reading B: the stored memory text, no chat template
        (
            {"text": "Question: q Answer: a"},
            [("", "Question:", 1), ("KL", "q Answer: a", 3)],
        ),
    ],
)
def test_loss_view_shows_the_prediction_after_a_whole_text(item, runs):
    # The KL on a whole text covers its last position too: the prediction of
    # the token after the text
    tok = WordTokenizer()
    ds = prepare_data(tok, [{"prompt": "q", "answer": ANSWER}], [item], max_length=12)
    view = loss_view(tok, ds[1])
    assert view == runs + [("KL", NEXT_TOKEN, 1)]
    assert sum(n for mark, _, n in view if mark) == int(ds[1]["loss_mask"].sum())


def test_loss_view_text_shortens_long_parts_and_html_keeps_them():
    runs = [("", "x" * 1000, 1), ("KL", "<b>", 2), ("fallback check", "C", 1)]
    text = loss_view_text(runs, limit=100)
    assert text.splitlines()[0] == "Marked: KL 2 tokens, fallback check 1 token"
    assert "[... 900 characters ...]" in text
    assert text.endswith("⟦KL: <b>⟧⟦fallback check: C⟧")
    assert loss_view_text([("", "abc", 0)]) == "No loss\nabc"
    page = loss_view_html(runs, "A <title>")
    assert "x" * 1000 in page  # the whole text
    assert "<sup>KL</sup>&lt;b&gt;" in page and "<b>" not in page
    assert "A &lt;title&gt;" in page and "<sup>fallback check</sup>C" in page
