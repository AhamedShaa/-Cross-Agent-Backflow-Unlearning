import torch
import torch.nn.functional as F

from sbu.parameter.losses import (
    combined_loss,
    forget_loss_entropy,
    forget_loss_kl,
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


def test_combined_falls_back_to_entropy_on_nan():
    retain = torch.randn(1, 4, 10)
    labels = torch.randint(0, 10, (1, 4))
    student = torch.randn(1, 4, 10)
    reference = torch.full((1, 4, 10), float("nan"))
    total, info = combined_loss(retain, labels, student, reference)
    assert info["entropy_fallback_used"] is True
    assert torch.isfinite(total)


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


def test_fallback_disabled_propagates_nan():
    retain = torch.randn(1, 4, 10)
    labels = torch.randint(0, 10, (1, 4))
    student = torch.randn(1, 4, 10)
    reference = torch.full((1, 4, 10), float("nan"))
    total, info = combined_loss(
        retain, labels, student, reference, entropy_fallback=False
    )
    assert info["entropy_fallback_used"] is False
    assert torch.isnan(total)
