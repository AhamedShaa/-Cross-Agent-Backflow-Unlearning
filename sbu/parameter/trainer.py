"""
Parameter Unlearning Trainer
=============================

Implements Algorithm 1, Step B from the paper.

The training loop:
  1. Load the trained model (student) and a frozen random model (reference);
     in "uniform" mode no reference is loaded and the target is uniform
  2. For each mini-batch containing retain + forget samples:
     a. Split batch into retain and forget sub-batches
     b. Retain sub-batch → cross-entropy loss (preserve utility)
     c. Forget sub-batch → forward through BOTH student and reference
        → KL divergence loss (align student to random on forget queries)
     d. Combined loss = L_CE + λ_F * T² * L_KL
     e. Backpropagate and update ALL student weights (full fine-tuning)

The reference model (θ₀):
  - Same architecture as the student
  - Randomly initialized weights (never trained)
  - FROZEN — no gradients, no updates, ever
  - Used only for forward passes to get the target distribution

Why randomly initialized?
  A random model has zero knowledge. Its output distribution is
  high-entropy (roughly uniform over all tokens). Aligning the
  student to this distribution on forget queries makes the student
  maximally uncertain — indistinguishable from never having seen
  the data.

Paper reference: Section 3.2.2, Algorithm 1 Step B
"""

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from .data import split_batch
from .losses import combined_loss

REFERENCE_MODES = ("random", "uniform")


class ParameterUnlearner:
    """
    Manages the parameter unlearning training loop (full fine-tuning).

    Usage:
        unlearner = ParameterUnlearner(student_model, reference_mode="random")
        unlearner.unlearn(dataloader, epochs=3)
    """

    def __init__(
        self,
        student_model: torch.nn.Module,
        reference_mode: str = "random",
        lambda_f: float = 1.5,
        temperature: float = 2.0,
        learning_rate: float = 1e-5,
        entropy_fallback: bool = True,
        device: str = "cuda",
        reference_device: str | None = None,
    ):
        """
        Args:
            student_model:    the trained model to unlearn from. ALL of its
                              parameters are updated (full fine-tuning).
            reference_mode:   "random"  = frozen, randomly initialised model
                                          with the student's architecture
                              "uniform" = KL target is the uniform
                                          distribution; no reference model
            lambda_f:         forgetting coefficient (paper optimal: 1.5)
            temperature:      softmax temperature (paper optimal: 2.0)
            learning_rate:    AdamW learning rate
            entropy_fallback: replace a NaN/inf KL batch with -H(p_θ)
            device:           "cuda" or "cpu". Ignored for placement when the
                              student was loaded with device_map (accelerate
                              already placed it); inputs follow the student.
            reference_device: where to put the reference model
                              (None = the student's first device)
        """
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(f"reference_mode must be one of {REFERENCE_MODES}")

        dtype = next(student_model.parameters()).dtype
        if dtype == torch.float16:
            # Pure-fp16 AdamW: eps=1e-8 underflows to 0, so parameters with a
            # zero gradient (e.g. unused embedding rows) become 0/0 = NaN.
            raise ValueError(
                "Full fine-tuning in float16 produces NaN weights with AdamW. "
                "Load the student in bfloat16 or float32 (model.dtype in the "
                "config; 'auto' picks bfloat16 when supported, else float32)."
            )

        self.lambda_f = lambda_f
        self.temperature = temperature
        self.entropy_fallback = entropy_fallback
        self.reference_mode = reference_mode

        # Student model (the one we are modifying). A model dispatched with
        # device_map="auto" must not be moved with .to().
        if getattr(student_model, "hf_device_map", None):
            self.student = student_model
            self.device = str(next(student_model.parameters()).device)
        else:
            self.student = student_model.to(device)
            self.device = device
        self.student.train()

        # Reference model θ₀: RANDOMLY INITIALIZED, same architecture, same
        # dtype. Built from the config, never from pretrained weights: it
        # has never seen any data, so its outputs are high-entropy.
        self.reference = None
        if reference_mode == "random":
            reference = AutoModelForCausalLM.from_config(
                student_model.config, dtype=dtype
            )
            self.reference_device = reference_device or self.device
            self.reference = reference.to(self.reference_device)
            self.reference.eval()  # inference mode only

            # Freeze reference model: no gradients, no updates, ever
            for param in self.reference.parameters():
                param.requires_grad = False

        # Full fine-tuning: the optimizer updates ALL student parameters
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=learning_rate)

    def _forward_student(self, batch: dict) -> torch.Tensor:
        """Run student model forward pass, return logits."""
        outputs = self.student(
            input_ids=batch["input_ids"].to(self.device),
            attention_mask=batch["attention_mask"].to(self.device),
        )
        return outputs.logits

    @torch.no_grad()
    def _forward_reference(self, batch: dict) -> torch.Tensor | None:
        """
        Reference logits for a forget batch, no gradients.
        Returns None in uniform mode (the loss uses a uniform target).
        """
        if self.reference is None:
            return None
        outputs = self.reference(
            input_ids=batch["input_ids"].to(self.reference_device),
            attention_mask=batch["attention_mask"].to(self.reference_device),
        )
        return outputs.logits

    def train_step(self, batch: dict) -> dict:
        """
        One training step on a mixed batch.

        Steps:
          1. Split into retain and forget sub-batches
          2. Compute retain logits → CE loss
          3. Compute forget logits from student AND reference → KL loss
          4. Combine: L = L_CE + λ_F * L_KL
          5. Backpropagate
          6. Update student weights

        Returns:
            loss_dict with breakdown for logging
        """
        self.optimizer.zero_grad()

        retain_batch, forget_batch = split_batch(batch)

        # --- Retain forward pass ---
        retain_logits = retain_labels = None
        if retain_batch is not None:
            retain_logits = self._forward_student(retain_batch)
            retain_labels = retain_batch["labels"].to(retain_logits.device)

        # --- Forget forward pass (both student and reference) ---
        forget_student_logits = forget_reference_logits = forget_mask = None
        if forget_batch is not None:
            forget_student_logits = self._forward_student(forget_batch)
            forget_reference_logits = self._forward_reference(forget_batch)
            if forget_reference_logits is not None:
                forget_reference_logits = forget_reference_logits.to(
                    forget_student_logits.device
                )
            forget_mask = forget_batch["attention_mask"].to(
                forget_student_logits.device
            )

        # --- Combined loss (Equation 3) ---
        total_loss, loss_dict = combined_loss(
            retain_logits=retain_logits,
            retain_labels=retain_labels,
            forget_student_logits=forget_student_logits,
            forget_reference_logits=forget_reference_logits,
            lambda_f=self.lambda_f,
            temperature=self.temperature,
            entropy_fallback=self.entropy_fallback,
            forget_attention_mask=forget_mask,
        )

        # --- Backpropagate and update ---
        total_loss.backward()
        self.optimizer.step()

        return loss_dict

    def unlearn(
        self,
        dataloader: DataLoader,
        epochs: int = 3,
        log_every: int = 10,
    ) -> list[dict]:
        """
        Run the full parameter unlearning training loop.

        This is Algorithm 1 Step B:
          For each epoch:
            For each mini-batch (B_R, B_F) from (D_R, D_F):
              Compute L_CE on retain samples
              Compute L_KL on forget samples
              Update θ ← θ - η·∇θ(L_CE + λ_F·T²·L_KL)

        Args:
            dataloader: DataLoader yielding mixed batches
            epochs: number of training epochs (paper uses ~3-5)
            log_every: print loss every N steps

        Returns:
            history: list of loss dicts for analysis
        """
        history = []
        global_step = 0

        for epoch in range(epochs):
            epoch_losses = []

            for batch in dataloader:
                loss_dict = self.train_step(batch)
                history.append(loss_dict)
                epoch_losses.append(loss_dict["total"])
                global_step += 1

                if global_step % log_every == 0:
                    avg_loss = sum(epoch_losses[-log_every:]) / min(
                        log_every, len(epoch_losses)
                    )
                    fb = "yes" if loss_dict["entropy_fallback_used"] else "no"
                    print(
                        f"  Step {global_step} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"CE: {loss_dict['retain_ce']:.4f} | "
                        f"Forget: {loss_dict['forget']:.4f} | "
                        f"Fallback: {fb}"
                    )

            avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
            print(f"Epoch {epoch+1}/{epochs} | " f"Avg Loss: {avg_epoch_loss:.4f}")

        return history

    def get_student_model(self) -> torch.nn.Module:
        """Return the unlearned student model."""
        self.student.eval()
        return self.student
