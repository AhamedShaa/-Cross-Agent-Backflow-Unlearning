"""
Loss Functions for Parameter Unlearning
========================================

Three loss components, each with a specific job:

1. RETAIN LOSS (Cross-Entropy):
   Keep the model good at retained knowledge.
   Standard training loss on retain samples.

2. FORGET LOSS (KL-to-Random):
   Make the model uncertain on forget queries.
   Align output distribution to a randomly initialized model.

3. ENTROPY FALLBACK (confidence-triggered, docs/decisions.md):
   At the answer-letter position (the logit predicting the \\boxed{}
   letter), if the student's top option among A-D (softmax over the four
   letter logits only) has probability above a threshold, that position
   maximises the entropy over A-D instead of taking the KL: uncertain
   rather than confidently right or wrong. A separate NaN guard replaces a
   non-finite KL by the full-vocabulary entropy (a crash guard).

Combined loss (Equation 3 from paper):
   L_weight(θ) = L_CE^{D_R} + λ_F * T² * L_KL^{D_F}

Paper reference: Section 3.2.2; the fallback is named critical in §4.3,
without a trigger rule (the trigger above is our interpretation)
"""

import math

import torch
import torch.nn.functional as F

# Part of every training run's id (factory._run_settings): a change to how
# the forget loss is computed starts new runs and never reuses old ones
# (docs/decisions.md, D13). 2: an empty KL group adds 0, not NaN (D12).
# 3: the forget target is the answer's mentions in the reasoning and the
# answer, not only the answer after </think> (D18; the loss is unchanged).
FORGET_LOSS_VERSION = 3


def _masked_token_mean(
    per_token: torch.Tensor, attention_mask: torch.Tensor | None
) -> torch.Tensor:
    """Average a (batch, seq_len) tensor over real (non-padding) tokens."""
    if attention_mask is None:
        return per_token.mean()
    mask = attention_mask.to(per_token.dtype)
    return (per_token * mask).sum() / mask.sum().clamp(min=1.0)


def retain_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Cross-entropy loss on retain samples.

    Goal: keep the model performing well on data it should remember.

    Args:
        logits: model output logits, shape (batch, seq_len, vocab_size)
        labels: target token IDs, shape (batch, seq_len)
                Positions with label = -100 are ignored (padding).

    Returns:
        scalar loss tensor

    This is standard causal language model loss: the logits at position t
    predict the token at position t+1, so logits and labels are shifted
    by one before comparison.
    """
    vocab_size = logits.shape[-1]
    # float32: stable softmax over the full vocabulary with fp16 logits
    shift_logits = logits[:, :-1, :].reshape(-1, vocab_size).float()
    shift_labels = labels[:, 1:].reshape(-1)

    return F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)


def forget_loss_kl(
    student_logits: torch.Tensor,
    reference_logits: torch.Tensor | None,
    temperature: float = 2.0,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    KL divergence loss on forget samples.

    Goal: make the trained model's output distribution on forget queries
    match the randomly initialized reference model's distribution.

    The mechanism:
    1. Scale both models' logits by temperature T (softens distributions)
    2. Compute the per-token KL(student || reference)
    3. Average over real (non-padding) tokens
    4. Multiply by T² to compensate for gradient magnitude reduction

    KL(p_s || p_ref) = Σ p_s · (log p_s − log p_ref), with
    p_s = softmax(z_θ / T) and p_ref = softmax(z_θ₀ / T).

    Why temperature helps:
    - Trained model has sharp peaks (high confidence on correct tokens)
    - Random model is already flat
    - At T=1, these are so different that KL gradients are unstable
    - Higher T softens both, making the KL landscape smoother
    - T=2.0 is the paper's optimal value

    Why T² multiplier:
    - Temperature scaling reduces gradient magnitudes
    - T² compensates, keeping forget gradients at the right scale
    - Comes from knowledge distillation theory (Hinton et al. 2015)

    Args:
        student_logits:   trained model logits, shape (batch, seq_len, vocab)
        reference_logits: random model logits, same shape. None = uniform
                          target (zero logits), i.e. no reference model.
        temperature:      softmax temperature (paper optimal: 2.0)
        attention_mask:   (batch, seq_len); padding positions are excluded.
                          None = average over all positions.

    Returns:
        scalar loss tensor (already multiplied by T²), averaged per token
        so that its scale is comparable to the token-averaged retain CE

    Paper equation (4):
        p_θ = softmax(z_θ / T)
        p_θ₀ = softmax(z_θ₀ / T)
    """
    # Temperature-scaled log-softmax (Equation 4), in fp32 for stability
    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    if reference_logits is None:
        # Uniform target: log p_ref = -log(V) for every token
        vocab_size = student_logits.shape[-1]
        reference_log_probs = torch.full_like(student_log_probs, -math.log(vocab_size))
    else:
        reference_log_probs = F.log_softmax(
            reference_logits.float() / temperature, dim=-1
        )

    # Per-token KL(student || reference), summed over the vocabulary
    per_token = (
        student_log_probs.exp() * (student_log_probs - reference_log_probs)
    ).sum(dim=-1)

    kl = _masked_token_mean(per_token, attention_mask)

    # Multiply by T² to compensate for temperature scaling
    return kl * (temperature**2)


def forget_loss_entropy(
    logits: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Entropy loss for forget samples.

    Goal: directly maximize the entropy of the output distribution.
    Maximum entropy = uniform distribution = model has no knowledge.

    Used two ways: on the four option-letter logits at a confident answer
    position (the fallback, logits[..., letter_ids]: uniform over A-D), and
    on the full vocabulary when the KL is NaN/inf (the guard).

    Entropy: H(p) = -Σ p_i * log(p_i)
    We MINIMIZE negative entropy (= MAXIMIZE entropy).

    Paper: "entropy fallback improved test accuracy from 78% to 90%
    under identical λ_F and T settings" (§4.3, MedMCQA).

    Args:
        logits:         model output logits, shape (batch, seq_len, classes)
        attention_mask: (batch, seq_len); padding positions are excluded.

    Returns:
        scalar loss tensor (negative entropy, to be minimized)
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()

    # Entropy = -Σ p * log(p), averaged over real tokens
    per_token = -(probs * log_probs).sum(dim=-1)
    entropy = _masked_token_mean(per_token, attention_mask)

    # Return negative entropy so that minimizing this = maximizing entropy
    return -entropy


def option_confidence(logits: torch.Tensor, letter_ids: list[int]) -> torch.Tensor:
    """
    The student's top probability among the options A-D at each position:
    the softmax over the four option-letter logits only (so always >= 0.25),
    shape logits.shape[:-1].
    """
    return F.softmax(logits[..., letter_ids].float(), dim=-1).max(dim=-1).values


@torch.no_grad()
def fallback_positions(
    logits: torch.Tensor,
    box_mask: torch.Tensor,
    letter_ids: list[int],
    threshold: float,
) -> torch.Tensor:
    """
    The answer-letter positions (box_mask) where the student is confident on
    some option, right or wrong: top option probability strictly above
    threshold. A bool mask; a decision, so no gradients.
    """
    return box_mask.bool() & (option_confidence(logits, letter_ids) > threshold)


def combined_loss(
    retain_logits: torch.Tensor | None,
    retain_labels: torch.Tensor | None,
    forget_student_logits: torch.Tensor | None,
    forget_reference_logits: torch.Tensor | None,
    lambda_f: float = 1.5,
    temperature: float = 2.0,
    nan_guard: bool = True,
    forget_attention_mask: torch.Tensor | None = None,
    forget_box_mask: torch.Tensor | None = None,
    letter_ids: list[int] | None = None,
    fallback_threshold: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """
    The complete SBU parameter unlearning loss (Equation 3).

    L_weight(θ) = L_CE^{D_R} + λ_F * T² * L_KL^{D_F}

    In plain English:
        Total = (keep performing well on retain data)
              + λ_F * (become uncertain on forget data)

    Note: T² is already applied inside forget_loss_kl, so we
    do NOT multiply by T² again here. λ_F is the only external
    multiplier.

    A mixed batch may contain only one kind of sample; pass None for the
    missing side and its term contributes 0.

    Entropy fallback (with forget_box_mask and letter_ids): at a box
    position where the top option among A-D has probability above
    fallback_threshold, the KL is replaced by -H over A-D. The forget term
    is then (T²·KL summed over the other masked positions + (-H) summed
    over the fired ones) / the number of masked positions.

    Args:
        retain_logits:          model logits on retain batch (or None)
        retain_labels:          target tokens for retain batch (or None)
        forget_student_logits:  model logits on forget batch (or None)
        forget_reference_logits: reference model logits on forget batch
                                 (None = uniform target)
        lambda_f:               forgetting coefficient (paper optimal: 1.5)
        temperature:            softmax temperature (paper optimal: 2.0)
        nan_guard:              if True, a NaN/inf forget loss for this
                                batch is replaced by the full-vocabulary
                                entropy loss -H(p_θ) (a crash guard)
        forget_attention_mask:  the forget positions (loss_mask)
        forget_box_mask:        the answer-letter positions (None = no
                                fallback)
        letter_ids:             token ids of the option letters A-D
        fallback_threshold:     the fallback fires above this top option
                                probability

    Returns:
        total_loss: scalar tensor to backpropagate
        loss_dict:  breakdown for logging
    """
    if retain_logits is None and forget_student_logits is None:
        raise ValueError("combined_loss needs retain or forget logits")
    anchor = retain_logits if retain_logits is not None else forget_student_logits
    zero = anchor.new_zeros(())

    # Retain component: standard cross-entropy
    l_retain = (
        zero if retain_logits is None else retain_loss(retain_logits, retain_labels)
    )

    # Forget component: KL-to-random, entropy over A-D at confident answer
    # positions, the full-vocabulary entropy if the result is NaN/inf
    guard_used = False
    fired = checked = 0
    if forget_student_logits is None:
        l_forget = zero
    else:
        mask = (
            torch.ones(forget_student_logits.shape[:-1], dtype=torch.bool)
            if forget_attention_mask is None
            else forget_attention_mask.bool()
        ).to(forget_student_logits.device)
        fire = torch.zeros_like(mask)
        if forget_box_mask is not None and letter_ids:
            box = forget_box_mask.bool().to(mask.device) & mask
            checked = int(box.sum())
            fire = fallback_positions(
                forget_student_logits, box, letter_ids, fallback_threshold
            )
            fired = int(fire.sum())
        kl_mask = mask & ~fire
        l_forget = (
            forget_loss_kl(
                forget_student_logits,
                forget_reference_logits,
                temperature=temperature,
                attention_mask=kl_mask,
            )
            * kl_mask.sum()
        )
        if fired:
            l_forget = (
                l_forget
                + forget_loss_entropy(
                    forget_student_logits[..., letter_ids], attention_mask=fire
                )
                * fire.sum()
            )
        l_forget = l_forget / mask.sum().clamp(min=1)
        if nan_guard and not torch.isfinite(l_forget):
            l_forget = forget_loss_entropy(
                forget_student_logits, attention_mask=forget_attention_mask
            )
            guard_used = True

    # Combined loss (Equation 3)
    # T² is already inside forget_loss_kl, so just apply λ_F
    total = l_retain + lambda_f * l_forget

    loss_dict = {
        "total": total.item(),
        "retain_ce": l_retain.item(),
        "forget": l_forget.item(),
        "lambda_f": lambda_f,
        "temperature": temperature,
        "fallback_fired": fired,
        "fallback_checked": checked,
        "nan_guard_used": guard_used,
    }

    return total, loss_dict
