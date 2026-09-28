from types import SimpleNamespace

import torch

from sbu.eval.mcq import evaluate_mcq, format_mcq_prompt, letter_token_ids
from tests.toy import ToyTokenizer

VOCAB = 50


def _record(i, gold, question="what is it"):
    return {
        "id": f"q{i}",
        "question": question,
        "options": {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"},
        "answer_idx": gold,
        "answer": "x",
    }


class LastTokenStub(torch.nn.Module):
    """
    Prefers `favoured` at the last real token of each row and `decoy`
    everywhere else, so reading the wrong position gives the wrong answer.
    """

    def __init__(self, favoured: int, decoy: int):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.favoured, self.decoy = favoured, decoy

    def forward(self, input_ids, attention_mask=None):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, VOCAB)
        logits[..., self.decoy] = 5.0
        mask = attention_mask if attention_mask is not None else torch.ones(b, t)
        last = mask.sum(1).long() - 1
        for row in range(b):
            logits[row, last[row], self.decoy] = 0.0
            logits[row, last[row], self.favoured] = 5.0
        return SimpleNamespace(logits=logits)


class SequenceStub(torch.nn.Module):
    """Boosts the given token ids at every position (teacher-forced path)."""

    def __init__(self, boosted: list[int]):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.boosted = boosted

    def forward(self, input_ids, attention_mask=None):
        logits = torch.zeros(*input_ids.shape, VOCAB)
        logits[..., self.boosted] = 5.0
        return SimpleNamespace(logits=logits)


def test_prompt_format():
    prompt = format_mcq_prompt(_record(0, "A", question="Q?"))
    assert prompt == "Question: Q?\nA. alpha\nB. beta\nC. gamma\nD. delta\nAnswer:"


def test_single_token_letters_use_last_real_token():
    tok = ToyTokenizer()
    ids = letter_token_ids(tok)
    model = LastTokenStub(favoured=ids["B"][0], decoy=ids["D"][0])
    # Different question lengths -> right padding in the batch
    records = [
        _record(0, "B", "short"),
        _record(1, "C", "a much longer question than the first"),
        _record(2, "B", "mid length question"),
    ]
    result = evaluate_mcq(model, tok, records, batch_size=3)
    assert [p["pred"] for p in result["predictions"]] == ["B", "B", "B"]
    assert result["correct"] == 2
    assert abs(result["accuracy"] - 2 / 3) < 1e-9


def test_multi_token_letters_fall_back_to_sequence_scoring():
    tok = ToyTokenizer(multi_token_letters=True)
    ids = letter_token_ids(tok)
    assert all(len(v) == 2 for v in ids.values())
    model = SequenceStub(boosted=ids["C"])
    result = evaluate_mcq(model, tok, [_record(0, "C"), _record(1, "A")])
    assert [p["pred"] for p in result["predictions"]] == ["C", "C"]
    assert result["accuracy"] == 0.5


def test_restores_padding_side_and_training_mode():
    tok = ToyTokenizer()
    tok.padding_side = "left"
    ids = letter_token_ids(tok)
    model = LastTokenStub(favoured=ids["A"][0], decoy=ids["D"][0])
    model.train()
    evaluate_mcq(model, tok, [_record(0, "A")])
    assert tok.padding_side == "left"
    assert model.training
