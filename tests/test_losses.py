import pytest
import torch
import torch.nn.functional as F

from sbu.parameter.losses import (
    combined_loss,
    fallback_positions,
    forget_loss_entropy,
    forget_loss_kl,
    option_confidence,
    retain_loss,
)


def test_retain_loss_is_next_token_prediction():
    ids = torch.tensor([[1, 2, 3, 4]])
    next_tokens = F.one_hot(torch.tensor([[2, 3, 4, 0]]), 10).float() * 50
    copy_current = F.one_hot(ids, 10).float() * 50
    assert retain_loss(next_tokens, ids).item() < 1e-3
    assert retain_loss(copy_current, ids).item() > 10


def test_retain_loss_ignores_minus_100():
    logits = torch.randn(1, 4, 10)
    labels = torch.tensor([[1, 2, -100, -100]])
    only_first = retain_loss(logits[:, :2], labels[:, :2])
    assert torch.allclose(retain_loss(logits, labels), only_first)


def test_kl_zero_for_identical_logits():
    logits = torch.randn(2, 5, 20)
    assert forget_loss_kl(logits, logits.clone()).item() < 1e-5


def test_kl_ignores_padding_positions():
    student = torch.randn(1, 4, 20)
    reference = torch.randn(1, 4, 20)
    mask = torch.tensor([[1, 1, 0, 0]])
    garbage = student.clone()
    garbage[:, 2:] = 100 * torch.randn(1, 2, 20)
    assert torch.allclose(
        forget_loss_kl(student, reference, attention_mask=mask),
        forget_loss_kl(garbage, reference, attention_mask=mask),
    )


def test_kl_scale_independent_of_sequence_length():
    student = torch.randn(1, 1, 20).repeat(1, 8, 1)
    reference = torch.randn(1, 1, 20).repeat(1, 8, 1)
    short = forget_loss_kl(student[:, :2], reference[:, :2])
    long = forget_loss_kl(student, reference)
    assert torch.allclose(short, long, atol=1e-6)


def test_entropy_is_maximal_for_uniform():
    uniform = torch.zeros(1, 3, 16)
    peaked = torch.zeros(1, 3, 16)
    peaked[..., 0] = 20
    assert forget_loss_entropy(uniform) < forget_loss_entropy(peaked)
    assert torch.allclose(
        forget_loss_entropy(uniform), -torch.log(torch.tensor(16.0)), atol=1e-5
    )


def test_nan_guard_replaces_a_nan_forget_loss():
    retain = torch.randn(1, 4, 10)
    labels = torch.randint(0, 10, (1, 4))
    student = torch.randn(1, 4, 10)
    reference = torch.full((1, 4, 10), float("nan"))
    total, info = combined_loss(retain, labels, student, reference)
    assert info["nan_guard_used"] is True
    assert torch.isfinite(total)
    # The guard is not the fallback: no answer-letter position was checked
    assert (info["fallback_fired"], info["fallback_checked"]) == (0, 0)


def test_combined_handles_single_sided_batches():
    logits = torch.randn(1, 4, 10, requires_grad=True)
    labels = torch.randint(0, 10, (1, 4))
    total, info = combined_loss(logits, labels, None, None)
    assert info["forget"] == 0.0
    total.backward()
    total, info = combined_loss(None, None, logits, torch.randn(1, 4, 10))
    assert info["retain_ce"] == 0.0
    assert torch.isfinite(total)


def test_kl_direction_is_student_to_reference():
    # Hand-computed KL(p_s || p_ref) for one token, T = 1
    p_s = torch.tensor([0.7, 0.2, 0.1])
    p_ref = torch.tensor([0.2, 0.5, 0.3])
    expected = (p_s * (p_s.log() - p_ref.log())).sum()
    reverse = (p_ref * (p_ref.log() - p_s.log())).sum()
    got = forget_loss_kl(
        p_s.log().view(1, 1, 3), p_ref.log().view(1, 1, 3), temperature=1.0
    )
    assert torch.allclose(got, expected, atol=1e-6)
    assert not torch.allclose(got, reverse, atol=1e-3)


def test_kl_applies_temperature_and_t_squared():
    student = torch.randn(1, 2, 7)
    reference = torch.randn(1, 2, 7)
    t = 2.0
    p_s = F.softmax(student / t, dim=-1)
    expected = (
        p_s * (F.log_softmax(student / t, -1) - F.log_softmax(reference / t, -1))
    ).sum(-1).mean() * t**2
    got = forget_loss_kl(student, reference, temperature=t)
    assert torch.allclose(got, expected, atol=1e-6)


def test_uniform_target_equals_zero_logit_reference():
    student = torch.randn(2, 3, 11)
    uniform = forget_loss_kl(student, None)
    zeros = forget_loss_kl(student, torch.zeros_like(student))
    assert torch.allclose(uniform, zeros, atol=1e-6)


def test_nan_guard_disabled_propagates_nan():
    retain = torch.randn(1, 4, 10)
    labels = torch.randint(0, 10, (1, 4))
    student = torch.randn(1, 4, 10)
    reference = torch.full((1, 4, 10), float("nan"))
    total, info = combined_loss(retain, labels, student, reference, nan_guard=False)
    assert info["nan_guard_used"] is False
    assert torch.isnan(total)


# ─── Entropy fallback: confidence-triggered at the answer letter ─────

LETTERS = [0, 1, 2, 3]  # toy token ids of the options A-D
BOX = 2  # the position predicting the \boxed{} letter


def _forget(letter_logits, seq=4, vocab=10):
    """Student logits with the given A-D logits at the box position, the
    box mask, and a reference."""
    torch.manual_seed(0)
    student = torch.randn(1, seq, vocab)
    student[0, BOX, LETTERS] = torch.tensor(letter_logits, dtype=torch.float32)
    box = torch.zeros(1, seq, dtype=torch.long)
    box[0, BOX] = 1
    return student, box, torch.randn(1, seq, vocab)


def _fallback(letter_logits, threshold=0.5, **kwargs):
    student, box, reference = _forget(letter_logits)
    return combined_loss(
        None,
        None,
        student,
        reference,
        forget_attention_mask=torch.ones(1, 4, dtype=torch.long),
        forget_box_mask=box,
        letter_ids=LETTERS,
        fallback_threshold=threshold,
        **kwargs,
    )


@pytest.mark.parametrize("confident_on", [0, 2])  # the gold option or a wrong one
def test_fallback_fires_when_one_option_is_confident(confident_on):
    letters = [0.0, 0.0, 0.0, 0.0]
    letters[confident_on] = 5.0  # top option probability 0.98
    _, info = _fallback(letters)
    assert (info["fallback_fired"], info["fallback_checked"]) == (1, 1)


def test_fallback_does_not_fire_near_uniform():
    # Top option probability 0.26 over A-D
    _, info = _fallback([0.1, 0.0, 0.05, 0.0])
    assert (info["fallback_fired"], info["fallback_checked"]) == (0, 1)


def test_fallback_threshold_is_strict():
    student, box, _ = _forget([1.0, 0.0, 0.0, 0.0])
    top = option_confidence(student[0, BOX], LETTERS).item()
    assert not fallback_positions(student, box, LETTERS, top).any()  # = threshold
    assert fallback_positions(student, box, LETTERS, top - 1e-4).any()


def test_option_confidence_is_the_top_probability_over_the_letters():
    logits = torch.zeros(10)
    logits[LETTERS] = torch.tensor([2.0, 0.0, 0.0, 0.0])
    logits[5] = 50.0  # a non-letter token: ignored
    expected = torch.softmax(torch.tensor([2.0, 0.0, 0.0, 0.0]), -1)[0]
    assert option_confidence(logits, LETTERS).item() == pytest.approx(expected.item())
    assert option_confidence(torch.zeros(10), LETTERS).item() == pytest.approx(0.25)


def test_fallback_fires_only_at_the_box():
    # Confident on A at every position; only the box position is checked
    student = torch.zeros(1, 4, 10)
    student[..., 0] = 5.0
    box = torch.zeros(1, 4, dtype=torch.long)
    box[0, BOX] = 1
    fire = fallback_positions(student, box, LETTERS, 0.5)
    assert fire.tolist() == [[False, False, True, False]]


def test_fallback_loss_is_kl_elsewhere_and_letter_entropy_at_the_box():
    student, box, reference = _forget([5.0, 0.0, 0.0, 0.0])
    _, info = _fallback([5.0, 0.0, 0.0, 0.0], temperature=2.0)
    others = [0, 1, 3]
    kl = forget_loss_kl(student[:, others], reference[:, others], temperature=2.0)
    p = torch.softmax(student[0, BOX, LETTERS], -1)
    neg_entropy = (p * p.log()).sum()
    expected = (kl * 3 + neg_entropy) / 4  # averaged over the 4 masked positions
    assert info["forget"] == pytest.approx(expected.item(), rel=1e-5)
    # Not fired: the plain KL over all four positions
    _, info = _fallback([5.0, 0.0, 0.0, 0.0], threshold=1.0, temperature=2.0)
    plain = forget_loss_kl(student, reference, temperature=2.0)
    assert info["forget"] == pytest.approx(plain.item(), rel=1e-5)


def test_fallback_gradient_pushes_the_letters_toward_uniform():
    student, box, reference = _forget([5.0, 0.0, 0.0, 0.0])
    student.requires_grad_(True)
    total, _ = combined_loss(
        None,
        None,
        student,
        reference,
        forget_box_mask=box,
        letter_ids=LETTERS,
    )
    total.backward()
    grad = student.grad[0, BOX, LETTERS]
    # Descending the loss lowers the confident letter and raises the others
    assert grad[0] > 0 and (grad[1:] < 0).all()


def test_no_box_mask_means_no_fallback():
    student, _, reference = _forget([5.0, 0.0, 0.0, 0.0])
    _, info = combined_loss(None, None, student, reference, letter_ids=LETTERS)
    assert (info["fallback_fired"], info["fallback_checked"]) == (0, 0)


def test_fallback_works_without_the_nan_guard():
    _, info = _fallback([5.0, 0.0, 0.0, 0.0], nan_guard=False)
    assert info["fallback_fired"] == 1 and not info["nan_guard_used"]
    assert info["forget"] == info["forget"]  # finite, not NaN
