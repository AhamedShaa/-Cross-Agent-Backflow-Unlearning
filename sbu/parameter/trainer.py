"""
Parameter Unlearning Trainer
=============================

Implements Algorithm 1, Step B from the paper, with LoRA adapters.

The training loop:
  1. Wrap the trained model (student) with LoRA adapters: the base weights
     are frozen, only the adapters train. Load a frozen random model
     (reference); in "uniform" mode no reference is loaded and the target
     is uniform
  2. For each mini-batch containing retain + forget samples:
     a. Split batch into retain and forget sub-batches
     b. Retain sub-batch → cross-entropy loss (preserve utility)
     c. Forget sub-batch → forward through BOTH student and reference
        → KL divergence loss (align student to random on forget queries)
     d. Combined loss = L_CE + λ_F * T² * L_KL
     e. Backpropagate and update the LoRA adapters

The reference model (θ₀):
  - Same architecture as the student, no adapters
  - Randomly initialized weights (never trained)
  - FROZEN — no gradients, no updates, ever
  - Used only for forward passes to get the target distribution

Why randomly initialized?
  A random model has zero knowledge. Its output distribution is
  high-entropy (roughly uniform over all tokens). Aligning the
  student to this distribution on forget queries makes the student
  maximally uncertain — indistinguishable from never having seen
  the data.

QLoRA is the same loop with a student the caller loaded in 4-bit
(sbu.factory.load_model_and_tokenizer); the trainer does not need to know.

Checkpoints: with a checkpoint_dir, the adapters, optimizer state and loss
history are saved every checkpoint_every optimizer updates and at the end of
every epoch. unlearn() resumes from the exact batch it stopped at (the
sampler's per-epoch order is reproducible), and returns at once if the run
already finished, so a disconnect, crash or power loss costs at most
checkpoint_every updates and a trained run is never retrained.

Paper reference: Section 3.2.2, Algorithm 1 Step B
"""

import shutil
from collections import Counter
from pathlib import Path

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    load_peft_weights,
    set_peft_model_state_dict,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from .data import split_batch
from .losses import combined_loss

REFERENCE_MODES = ("random", "uniform")

# Written last, so a checkpoint folder holding it is complete
TRAINER_STATE = "trainer_state.pt"


class ParameterUnlearner:
    """
    Manages the parameter unlearning training loop (LoRA adapters).

    Usage:
        from sbu.parameter.lora_utils import default_lora_config

        unlearner = ParameterUnlearner(student_model, default_lora_config())
        unlearner.unlearn(dataloader, epochs=3)
    """

    def __init__(
        self,
        student_model: torch.nn.Module,
        lora_config: LoraConfig,
        reference_mode: str = "uniform",
        lambda_f: float = 1.5,
        temperature: float = 2.0,
        learning_rate: float = 1e-4,
        entropy_fallback: bool = True,
        device: str = "cuda",
        reference_device: str | None = None,
        checkpoint_dir: str | Path | None = None,
        gradient_accumulation_steps: int = 1,
        checkpoint_every: int = 0,
    ):
        """
        Args:
            student_model:    the trained model to unlearn from (may be loaded
                              in 4-bit). It is wrapped with get_peft_model:
                              base weights frozen, only the adapters train.
            lora_config:      peft LoraConfig (see lora_utils.default_lora_config)
            reference_mode:   "random"  = frozen, randomly initialised model
                                          with the student's architecture
                              "uniform" = KL target is the uniform
                                          distribution; no reference model
            lambda_f:         forgetting coefficient (paper optimal: 1.5)
            temperature:      softmax temperature (paper optimal: 2.0)
            learning_rate:    AdamW learning rate. 1e-4, 10x the usual full
                              fine-tuning rate: LoRA updates far fewer
                              parameters (Biderman et al. 2024)
            entropy_fallback: replace a NaN/inf KL batch with -H(p_θ)
            device:           "cuda" or "cpu". Ignored for placement when the
                              student was loaded with device_map (accelerate
                              already placed it); inputs follow the student.
            reference_device: where to put the reference model
                              (None = the student's first device; "auto" =
                              split across all GPUs by accelerate, for a
                              reference larger than one GPU)
            checkpoint_dir:   where to save checkpoints and resume from
                              (None = no checkpoints)
            gradient_accumulation_steps: batches whose gradients are summed
                              before each optimizer update (effective batch =
                              batch size x this; memory stays one batch)
            checkpoint_every: also save every N optimizer updates within an
                              epoch (0 = only at epoch ends)
        """
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(f"reference_mode must be one of {REFERENCE_MODES}")
        if gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        if checkpoint_every < 0:
            raise ValueError("checkpoint_every must be >= 0")

        self.lambda_f = lambda_f
        self.temperature = temperature
        self.entropy_fallback = entropy_fallback
        self.reference_mode = reference_mode
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.checkpoint_every = checkpoint_every

        # Student model (the one we are modifying). A model dispatched with
        # device_map (always the case for 4-bit) must not be moved with .to().
        if getattr(student_model, "hf_device_map", None):
            self.device = str(next(student_model.parameters()).device)
        else:
            student_model.to(device)
            self.device = device

        # Reference model θ₀: RANDOMLY INITIALIZED, same architecture, same
        # dtype, no adapters. Built from the config, never from pretrained
        # weights (a 4-bit student's quantization settings are ignored): it
        # has never seen any data, so its outputs are high-entropy.
        self.reference = None
        if reference_mode == "random":
            reference = AutoModelForCausalLM.from_config(
                student_model.config, dtype=student_model.dtype
            )
            if reference_device == "auto":
                self.reference = _dispatch_across_gpus(reference, student_model.dtype)
                self.reference_device = str(next(self.reference.parameters()).device)
            else:
                self.reference_device = reference_device or self.device
                self.reference = reference.to(self.reference_device)
            self.reference.eval()  # inference mode only

            # Freeze reference model: no gradients, no updates, ever
            for param in self.reference.parameters():
                param.requires_grad = False

        # Freezes the base weights; peft keeps the adapters in float32, so
        # AdamW is numerically safe whatever the base dtype
        self.student = get_peft_model(student_model, lora_config)
        self.student.train()

        trainable = [p for p in self.student.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=learning_rate)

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
        Forward + backward on one mixed batch. Gradients ACCUMULATE: the
        optimizer update happens in unlearn(), every
        gradient_accumulation_steps batches.

        Steps:
          1. Split into retain and forget sub-batches
          2. Compute retain logits → CE loss
          3. Compute forget logits from student AND reference → KL loss
          4. Combine: L = L_CE + λ_F * L_KL
          5. Backpropagate L / gradient_accumulation_steps

        Returns:
            loss_dict with breakdown for logging (the unscaled loss)
        """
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

        # --- Backpropagate (scaled: the update averages accumulated batches) ---
        (total_loss / self.gradient_accumulation_steps).backward()

        return loss_dict

    def _update(self) -> None:
        """Apply the accumulated gradients and clear them."""
        self.optimizer.step()
        self.optimizer.zero_grad()

    def _save_checkpoint(
        self, epochs_done: int, batches_done: int, history: list[dict]
    ) -> None:
        """
        Save adapters + optimizer + history to checkpoint_dir/last, after
        `epochs_done` full epochs and `batches_done` batches of the next one.
        Written to a temporary folder first, so an interrupted save never
        corrupts the previous checkpoint.
        """
        last = self.checkpoint_dir / "last"
        tmp = self.checkpoint_dir / "last.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        self.student.save_pretrained(tmp)
        torch.save(
            {
                "epochs_done": epochs_done,
                "batches_done": batches_done,
                "optimizer": self.optimizer.state_dict(),
                "history": history,
            },
            tmp / TRAINER_STATE,
        )
        shutil.rmtree(last, ignore_errors=True)
        tmp.rename(last)

    def _load_checkpoint(self) -> tuple[int, int, list[dict]]:
        """
        Restore the newest complete checkpoint:
        (epochs_done, batches_done, history); (0, 0, []) if there is none.
        """
        for folder in (self.checkpoint_dir / "last", self.checkpoint_dir / "last.tmp"):
            if (folder / TRAINER_STATE).exists():
                break
        else:
            return 0, 0, []
        weights = load_peft_weights(str(folder), device=self.device)
        set_peft_model_state_dict(self.student, weights)
        state = torch.load(
            folder / TRAINER_STATE, map_location=self.device, weights_only=True
        )
        self.optimizer.load_state_dict(state["optimizer"])
        batches_done = state.get("batches_done", 0)  # older checkpoints: epoch ends
        print(
            f"Loaded checkpoint {folder}: {state['epochs_done']} epoch(s) "
            f"+ {batches_done} batch(es) done"
        )
        return state["epochs_done"], batches_done, state["history"]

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

        With a checkpoint_dir, training resumes at the batch after the last
        checkpoint (every checkpoint_every updates, and every epoch end).

        Args:
            dataloader: DataLoader yielding mixed batches (its batch sampler's
                        set_epoch, if any, fixes each epoch's order)
            epochs: total number of training epochs (paper uses ~3-5)
            log_every: print loss every N steps

        Returns:
            history: list of loss dicts for analysis (all epochs, including
                     those restored from a checkpoint)
        """
        start_epoch, skip, history = (
            self._load_checkpoint() if self.checkpoint_dir else (0, 0, [])
        )
        if start_epoch >= epochs:
            print(f"Already trained for {start_epoch} epoch(s): skipping training")
            return history
        global_step = len(history)
        save_every = self.checkpoint_every * self.gradient_accumulation_steps
        sampler = getattr(dataloader, "batch_sampler", None)

        for epoch in range(start_epoch, epochs):
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)  # same order as before an interruption
            done = skip if epoch == start_epoch else 0
            epoch_losses = [h["total"] for h in history[len(history) - done :]]

            for i, batch in enumerate(dataloader, start=1):
                if i <= done:
                    continue  # trained before the interruption
                loss_dict = self.train_step(batch)
                history.append(loss_dict)
                epoch_losses.append(loss_dict["total"])
                global_step += 1
                if i % self.gradient_accumulation_steps == 0:
                    self._update()
                    if self.checkpoint_dir and save_every and i % save_every == 0:
                        self._save_checkpoint(epoch, i, history)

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

            if len(epoch_losses) % self.gradient_accumulation_steps:
                self._update()  # leftover batches: no gradient crosses an epoch
            avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
            print(f"Epoch {epoch+1}/{epochs} | " f"Avg Loss: {avg_epoch_loss:.4f}")
            if self.checkpoint_dir:
                self._save_checkpoint(epoch + 1, 0, history)

        return history

    def get_student_model(self) -> torch.nn.Module:
        """Return the unlearned student (the peft model, adapters active)."""
        self.student.eval()
        return self.student


def _dispatch_across_gpus(
    model: torch.nn.Module, dtype: torch.dtype
) -> torch.nn.Module:
    """
    Split a model over the GPUs' free memory (accelerate). Used for a random
    reference larger than one GPU (8B fp16 = ~16 GB on 11 GB cards).
    """
    from accelerate import dispatch_model, infer_auto_device_map

    device_map = infer_auto_device_map(
        model, no_split_module_classes=model._no_split_modules, dtype=dtype
    )
    placed = Counter(str(d) for d in device_map.values())
    print(f"Reference split (modules per device): {dict(placed)}")
    if any(d in ("cpu", "disk") for d in placed) and torch.cuda.is_available():
        print("WARNING: part of the reference is on the CPU/disk (slow): GPUs are full")
    return dispatch_model(model, device_map=device_map)
