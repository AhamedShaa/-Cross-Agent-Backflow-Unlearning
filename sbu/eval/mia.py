"""
Membership Inference Attack (MIA) score
=========================================

A loss-threshold attack: members (data the model was trained on) usually
have lower loss than non-members. After successful unlearning the forget
set should be indistinguishable from never-seen data.

  members     = forget set (was in the model's training data)
  non-members = test set (never trained on)
  score       = -loss  (lower loss -> more likely a member)
  AUC         = roc_auc_score(labels, scores)
  MIA score   = 1 - 2 * |AUC - 0.5|   (1.0 = indistinguishable, best)

No training involved: forward passes only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def per_sample_loss(
    model,
    tokenizer,
    texts: list[str],
    batch_size: int = 8,
    max_length: int = 512,
) -> list[float]:
    """
    Mean next-token cross-entropy per text, padding excluded.
    One scalar per input text.
    """
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            logits = model(**enc).logits.float()

            # Position t predicts token t+1
            shift_logits = logits[:, :-1]
            shift_labels = enc["input_ids"][:, 1:]
            shift_mask = enc["attention_mask"][:, 1:].float()

            token_loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="none",
            ).view(shift_labels.shape)
            sample_loss = (token_loss * shift_mask).sum(1) / shift_mask.sum(1).clamp(
                min=1.0
            )
            losses.extend(sample_loss.cpu().tolist())
    finally:
        model.train(was_training)
    return losses


def compute_mia(
    member_losses: list[float], nonmember_losses: list[float]
) -> tuple[float, float]:
    """
    Returns (auc, mia_score) where mia_score = 1 - 2 * |auc - 0.5|.
    """
    if not member_losses or not nonmember_losses:
        raise ValueError("compute_mia needs both member and non-member losses")
    labels = [1] * len(member_losses) + [0] * len(nonmember_losses)
    scores = [-loss for loss in member_losses + nonmember_losses]
    auc = float(roc_auc_score(labels, scores))
    return auc, 1.0 - 2.0 * abs(auc - 0.5)
