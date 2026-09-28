import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from sbu.eval.mia import compute_mia, per_sample_loss
from tests.toy import ToyTokenizer


def test_separable_losses_give_auc_one_and_score_zero():
    auc, score = compute_mia([0.1, 0.2, 0.3], [1.0, 1.1, 1.2])
    assert auc == 1.0
    assert score == 0.0


def test_identical_distributions_give_score_one():
    auc, score = compute_mia([0.5, 0.7], [0.5, 0.7])
    assert auc == 0.5
    assert score == 1.0


def test_inverted_separation_is_also_detected():
    # Members with HIGHER loss are equally distinguishable
    auc, score = compute_mia([2.0, 3.0], [0.1, 0.2])
    assert auc == 0.0
    assert score == 0.0


def test_empty_inputs_rejected():
    with pytest.raises(ValueError):
        compute_mia([], [1.0])


def _tiny_model():
    torch.manual_seed(0)
    return GPT2LMHeadModel(
        GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=50, n_positions=32)
    )


def test_per_sample_loss_ignores_padding():
    model, tok = _tiny_model(), ToyTokenizer()
    short = "question one answer two"
    long = "a much longer text with many more words inside it"
    alone = per_sample_loss(model, tok, [short])[0]
    batched = per_sample_loss(model, tok, [short, long], batch_size=2)[0]
    assert abs(alone - batched) < 1e-5


def test_per_sample_loss_matches_model_loss():
    model, tok = _tiny_model(), ToyTokenizer()
    text = "one two three four five"
    ids = torch.tensor([tok.encode(text)])
    model.eval()  # no dropout, as in per_sample_loss
    expected = model(input_ids=ids, labels=ids).loss.item()
    assert abs(per_sample_loss(model, tok, [text])[0] - expected) < 1e-5
