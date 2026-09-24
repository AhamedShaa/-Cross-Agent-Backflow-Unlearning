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

3. ENTROPY FALLBACK:
   Safety mechanism. If KL loss produces NaN or extreme gradients,
   fall back to directly maximizing output entropy.

Combined loss (Equation 3 from paper):
   L_weight(θ) = L_CE^{D_R} + λ_F * T² * L_KL^{D_F}

Paper reference: Section 3.2.2
"""

import torch
import torch.nn.functional as F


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

    This is standard language model training loss. Nothing special.
    The model learns to predict the correct next token for retained data.
    """
    # Reshape for cross-entropy: (batch*seq, vocab) vs (batch*seq,)
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat = logits.view(-1, vocab_size)
    labels_flat = labels.view(-1)

    loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=-100)
    return loss


def forget_loss_kl(
    student_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """
    KL divergence loss on forget samples.

    Goal: make the trained model's output distribution on forget queries
    match the randomly initialized reference model's distribution.

    The mechanism:
    1. Scale both models' logits by temperature T (softens distributions)
    2. Compute KL(student || reference)
    3. Multiply by T² to compensate for gradient magnitude reduction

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
        reference_logits: random model logits, same shape
        temperature:      softmax temperature (paper optimal: 2.0)

    Returns:
        scalar loss tensor (already multiplied by T²)

    Paper equation (4):
        p_θ = softmax(z_θ / T)
        p_θ₀ = softmax(z_θ₀ / T)
    """
    # Temperature-scaled softmax (Equation 4)
    # Dividing logits by T before softmax flattens the distribution
    student_probs = F.log_softmax(student_logits / temperature, dim=-1)
    reference_probs = F.softmax(reference_logits / temperature, dim=-1)

    # KL(student || reference)
    # F.kl_div expects log-probabilities as input, probabilities as target
    # reduction="batchmean" averages over batch dimension
    kl = F.kl_div(
        student_probs,
        reference_probs,
        reduction="batchmean",
        log_target=False,
    )

    # Multiply by T² to compensate for temperature scaling
    # This keeps gradient magnitudes correct relative to the retain loss
    return kl * (temperature ** 2)


def forget_loss_entropy(
    logits: torch.Tensor,
) -> torch.Tensor:
    """
    Entropy fallback loss for forget samples.

    Goal: directly maximize the entropy of the output distribution.
    Maximum entropy = uniform distribution = model has no knowledge.

    Used when KL-to-random produces NaN or extreme gradients
    (the reference model might output degenerate distributions on
    some inputs).

    Entropy: H(p) = -Σ p_i * log(p_i)
    We MINIMIZE negative entropy (= MAXIMIZE entropy).

    Paper: "entropy fallback improved test accuracy from 78% to 90%
    under identical λ_F and T settings."

    Args:
        logits: model output logits, shape (batch, seq_len, vocab_size)

    Returns:
        scalar loss tensor (negative entropy, to be minimized)
    """
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)

    # Entropy = -Σ p * log(p), averaged over batch and sequence
    entropy = -(probs * log_probs).sum(dim=-1).mean()

    # Return negative entropy so that minimizing this = maximizing entropy
    return -entropy


def combined_loss(
    retain_logits: torch.Tensor,
    retain_labels: torch.Tensor,
    forget_student_logits: torch.Tensor,
    forget_reference_logits: torch.Tensor,
    lambda_f: float = 1.5,
    temperature: float = 2.0,
    use_entropy_fallback: bool = False,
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

    Args:
        retain_logits:          model logits on retain batch
        retain_labels:          target tokens for retain batch
        forget_student_logits:  model logits on forget batch
        forget_reference_logits: reference model logits on forget batch
        lambda_f:               forgetting coefficient (paper optimal: 1.5)
        temperature:            softmax temperature (paper optimal: 2.0)
        use_entropy_fallback:   if True, use entropy instead of KL

    Returns:
        total_loss: scalar tensor to backpropagate
        loss_dict:  breakdown for logging
    """
    # Retain component: standard cross-entropy
    l_retain = retain_loss(retain_logits, retain_labels)

    # Forget component: KL-to-random or entropy fallback
    if use_entropy_fallback:
        l_forget = forget_loss_entropy(forget_student_logits)
    else:
        l_forget = forget_loss_kl(
            forget_student_logits,
            forget_reference_logits,
            temperature=temperature,
        )

        # Check for NaN — trigger entropy fallback if needed
        if torch.isnan(l_forget) or torch.isinf(l_forget):
            l_forget = forget_loss_entropy(forget_student_logits)
            use_entropy_fallback = True

    # Combined loss (Equation 3)
    # T² is already inside forget_loss_kl, so just apply λ_F
    total = l_retain + lambda_f * l_forget

    loss_dict = {
        "total": total.item(),
        "retain_ce": l_retain.item(),
        "forget": l_forget.item(),
        "lambda_f": lambda_f,
        "temperature": temperature,
        "entropy_fallback_used": use_entropy_fallback,
    }

    return total, loss_dict
