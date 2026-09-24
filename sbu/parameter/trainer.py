"""
Parameter Unlearning Trainer
=============================

Implements Algorithm 1, Step B from the paper.

The training loop:
  1. Load the trained model (student) and a frozen random model (reference)
  2. For each mini-batch containing retain + forget samples:
     a. Split batch into retain and forget sub-batches
     b. Retain sub-batch → cross-entropy loss (preserve utility)
     c. Forget sub-batch → forward through BOTH student and reference
        → KL divergence loss (align student to random on forget queries)
     d. Combined loss = L_CE + λ_F * L_KL
     e. Backpropagate and update student weights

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

from parameter.losses import combined_loss
from parameter.data import split_batch


class ParameterUnlearner:
    """
    Manages the parameter unlearning training loop.

    Usage:
        unlearner = ParameterUnlearner(student_model, model_config)
        unlearner.unlearn(dataloader, epochs=3)
    """

    def __init__(
        self,
        student_model: torch.nn.Module,
        model_class: type,
        model_config,
        lambda_f: float = 1.5,
        temperature: float = 2.0,
        learning_rate: float = 1e-5,
        device: str = "cuda",
    ):
        """
        Args:
            student_model:  the trained model to unlearn from
            model_class:    the model's class (e.g., AutoModelForCausalLM)
                            Used to create the random reference model
            model_config:   the model's config object
                            Used to initialize the random reference
            lambda_f:       forgetting coefficient (paper optimal: 1.5)
            temperature:    softmax temperature (paper optimal: 2.0)
            learning_rate:  optimizer learning rate
            device:         "cuda" or "cpu"
        """
        self.device = device
        self.lambda_f = lambda_f
        self.temperature = temperature

        # Student model (the one we are modifying)
        self.student = student_model.to(device)
        self.student.train()

        # Reference model: RANDOMLY INITIALIZED, same architecture
        # This is θ₀ in the paper — a model that has never seen any data.
        # Its outputs are high-entropy (maximally uncertain).
        self.reference = model_class(model_config).to(device)
        self.reference.eval()  # inference mode only

        # Freeze reference model — no gradients, no updates, ever
        for param in self.reference.parameters():
            param.requires_grad = False

        # Optimizer for student only
        self.optimizer = torch.optim.AdamW(
            self.student.parameters(), lr=learning_rate
        )

    def _forward_student(self, batch: dict) -> torch.Tensor:
        """Run student model forward pass, return logits."""
        outputs = self.student(
            input_ids=batch["input_ids"].to(self.device),
            attention_mask=batch["attention_mask"].to(self.device),
        )
        return outputs.logits

    @torch.no_grad()
    def _forward_reference(self, batch: dict) -> torch.Tensor:
        """Run reference model forward pass, return logits. No gradients."""
        outputs = self.reference(
            input_ids=batch["input_ids"].to(self.device),
            attention_mask=batch["attention_mask"].to(self.device),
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
        if retain_batch is not None:
            retain_logits = self._forward_student(retain_batch)
            retain_labels = retain_batch["labels"].to(self.device)
        else:
            # No retain samples in this batch (rare, but handle it)
            vocab_size = self.student.config.vocab_size
            retain_logits = torch.zeros(1, 1, vocab_size, device=self.device)
            retain_labels = torch.zeros(1, 1, dtype=torch.long, device=self.device)

        # --- Forget forward pass (both student and reference) ---
        if forget_batch is not None:
            forget_student_logits = self._forward_student(forget_batch)
            forget_reference_logits = self._forward_reference(forget_batch)
        else:
            vocab_size = self.student.config.vocab_size
            forget_student_logits = torch.zeros(1, 1, vocab_size, device=self.device)
            forget_reference_logits = torch.zeros(1, 1, vocab_size, device=self.device)

        # --- Combined loss (Equation 3) ---
        total_loss, loss_dict = combined_loss(
            retain_logits=retain_logits,
            retain_labels=retain_labels,
            forget_student_logits=forget_student_logits,
            forget_reference_logits=forget_reference_logits,
            lambda_f=self.lambda_f,
            temperature=self.temperature,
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
            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Avg Loss: {avg_epoch_loss:.4f}"
            )

        return history

    def get_student_model(self) -> torch.nn.Module:
        """Return the unlearned student model."""
        self.student.eval()
        return self.student
