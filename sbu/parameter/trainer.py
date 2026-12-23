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
checkpoint_every updates and a trained run is never retrained. With
SBU_STOP_AT passed (sbu.session), training stops after the next checkpoint
(SessionTimeUp) and the next session resumes from it.

Long sequences (v2: prompt + the original model's reasoning answer, up to
~4.5k tokens): with micro_batch_size 1 each sequence of a batch runs alone
and its logits and loss are computed in chunks of loss_chunk answer
positions (torch.utils.checkpoint), so the full (sequence x vocabulary)
logits never exist. Losses are averaged over the tokens of a sequence, then
over the sequences of the batch: Alg. 1 lines 11-12, 1/|B| Σ_x.

Dev curve: with dev_sets ({name: encoding with loss_mask}, e.g. the forget
and dev answers), every checkpoint (and update 0) records the mean
per-token log-likelihood of each set under the student and saves that
update's adapters (update_NNNN/), so choose_update can pick one without
retraining. Only the copies the rule could still pick are kept
(_prune_updates; docs/decisions.md, D10): the best so far and the latest. Early stopping (docs/decisions.md, Reset #4): after every dev
check, should_halt may end the run (over-damage or plateau); a halted run
is never trained further, and max_updates is only a safety cap.

Entropy fallback (Reset #2): at the position predicting the \\boxed{}
letter, if the student's top option among A-D has probability above
fallback_threshold, that position maximises the entropy over A-D instead
of taking the KL. The NaN guard (nan_guard) is a separate crash guard.

Paper reference: Section 3.2.2, Algorithm 1 Step B
"""

import contextlib
import copy
import json
import math
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import (
    LoraConfig,
    get_peft_model,
    load_peft_weights,
    set_peft_model_state_dict,
)
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from sbu.session import SessionTimeUp, stop_message, time_up

from .data import split_batch
from .losses import (
    combined_loss,
    fallback_positions,
    forget_loss_entropy,
    forget_loss_kl,
    option_confidence,
)

REFERENCE_MODES = ("random", "uniform")

# Written last, so a checkpoint folder holding it is complete
TRAINER_STATE = "trainer_state.pt"
DEV_CURVE = "dev_curve.json"
# answer_stats: encoding mask -> the mean log-likelihood per token it gives
MEASURED_MASKS = {
    "loss_mask": "ll",
    "full_mask": "ll_full",
    "letter_mask": "ll_letters",
    "word_mask": "ll_words",
}
# Checkpoint selection and the over-damage halt (docs/decisions.md, Reset
# #4): dev perplexity on the full answers may rise by at most 5%
DEV_PERPLEXITY_RISE = 1.05
# The plateau halt engages once some check's forget drop reached ln 1.05
# (forget perplexity +5%): before that there is no progress to plateau on
PLATEAU_FROM_FORGET_DROP = math.log(1.05)


class NanGuardFired(RuntimeError):
    """The NaN guard replaced a forget loss: the loss is no longer the
    documented design, so training stops at the dev check after it
    (docs/decisions.md, D14). Everything up to that check is saved."""


def update_dir(checkpoint_dir: str | Path, update: int) -> Path:
    """The adapters saved at one update (dev curve checkpoints)."""
    return Path(checkpoint_dir) / f"update_{update:04d}"


def log_line(step: int, steps: list[dict]) -> str:
    """
    The training-log line at `step`, every column the mean over the same
    steps (the last log_every, one optimizer update each here): Loss = CE + λ_F·Forget, CE = retain cross-entropy
    (mean per answer token, then over the step's retain sequences), Forget
    loss = (T²·KL at the content positions + -H over A-D at the fired box
    positions) / the content positions, then the mean over the step's
    forget sequences, λ_F·Forget = its weighted share of the loss. Fallback fired: f/c = answer-letter
    positions where the entropy fallback replaced the KL, of those checked
    (summed over the steps). NaN guard: steps whose forget loss was not
    finite and was replaced by the entropy.
    """
    n = len(steps)

    def mean(key):
        return sum(s[key] for s in steps) / n

    lambda_f = steps[-1]["lambda_f"]
    fired = sum(s["fallback_fired"] for s in steps)
    checked = sum(s["fallback_checked"] for s in steps)
    share = f" ({fired / checked:.0%})" if checked else ""
    guards = sum(bool(s["nan_guard_used"]) for s in steps)
    return (
        f"  Step {step} (mean of last {n}) | "
        f"Loss: {mean('total'):.4f} | CE: {mean('retain_ce'):.4f} | "
        f"Forget loss: {mean('forget'):.4f} | "
        f"λ_F·Forget: {lambda_f * mean('forget'):.4f} | "
        f"Fallback fired: {fired}/{checked}{share} | NaN guard: {guards}/{n}"
    )


def _drops(curve: list[dict], key: str) -> list[float]:
    """The drop of `key` from update 0 at every point of a sorted curve."""
    return [curve[0][key] - p[key] for p in curve]


def _sorted_curve(curve: list[dict]) -> list[dict]:
    points = sorted(curve, key=lambda p: p["update"])
    if not points or points[0]["update"] != 0:
        raise ValueError("the dev curve needs update 0")
    if any("forget" not in p or "dev_full" not in p for p in points):
        raise ValueError("the dev curve needs forget and dev_full at every point")
    return points


def choose_update(curve: list[dict]) -> dict:
    """
    The checkpoint to evaluate, fixed before training (docs/decisions.md,
    Reset #4): among the updates u > 0 whose dev perplexity on the full
    answers rose by at most 5% (dev_full drop <= ln 1.05), the one with the
    largest forget drop (the forget answer content's mean log-likelihood
    per token, from update 0); ties: the earliest. Selection uses dev only;
    the test set is never used for it.
    Returns {"update", "rule_met", "reason", "points"}: "update" None when
    no checkpoint is within the dev limit; "rule_met" False then, or when
    the forget log-likelihood never dropped.
    """
    points = _sorted_curve(curve)
    if len(points) < 2:
        raise ValueError("the dev curve needs update 0 and at least one more")
    limit = math.log(DEV_PERPLEXITY_RISE)
    forget, dev, dev_full = (
        _drops(points, key) for key in ("forget", "dev", "dev_full")
    )
    rows = [
        {
            "update": p["update"],
            "forget_drop": forget[i],
            "dev_drop": dev[i],
            "dev_full_drop": dev_full[i],
            "within_dev_limit": dev_full[i] <= limit,
        }
        for i, p in enumerate(points)
        if i > 0
    ]
    admissible = [r for r in rows if r["within_dev_limit"]]
    if not admissible:
        return {
            "update": None,
            "rule_met": False,
            "reason": "no checkpoint kept dev perplexity (full answers) within +5%",
            "points": rows,
        }
    best = max(admissible, key=lambda r: r["forget_drop"])  # first max: earliest
    if best["forget_drop"] <= 0:
        reason = "the forget log-likelihood never dropped within the dev limit"
    else:
        reason = (
            f"largest forget drop within the dev limit ({best['forget_drop']:.4f}, "
            f"forget perplexity x{math.exp(best['forget_drop']):.3f}; dev "
            f"perplexity x{math.exp(best['dev_full_drop']):.3f})"
        )
    return {
        "update": best["update"],
        "rule_met": best["forget_drop"] > 0,
        "reason": reason,
        "points": rows,
    }


def should_halt(
    curve: list[dict],
    overdamage_patience: int = 0,
    plateau_patience: int = 0,
    plateau_epsilon: float = math.log(1.02),
) -> str | None:
    """
    The early-stopping decision on the dev curve so far (docs/decisions.md,
    Reset #4; drops in mean log-likelihood per token from update 0):
    - "over-damage": the dev_full drop exceeded ln 1.05 (dev perplexity on
      the full answers +5%) at each of the last overdamage_patience checks;
    - "plateau": once some check's forget drop reached ln 1.05, the best
      forget drop of the last plateau_patience checks exceeds the best of
      the checks before them by less than plateau_epsilon, and the latest
      dev_full drop is within ln 1.05;
    - None: continue. A patience of 0 turns that halt off.
    """
    if not (overdamage_patience or plateau_patience):
        return None
    points = _sorted_curve(curve)
    forget, dev_full = _drops(points, "forget"), _drops(points, "dev_full")
    limit = math.log(DEV_PERPLEXITY_RISE)
    k = overdamage_patience
    if k and len(points) > k and all(d > limit for d in dev_full[-k:]):
        return "over-damage"
    k = plateau_patience
    if (
        k
        and len(points) > k
        and max(forget) >= PLATEAU_FROM_FORGET_DROP
        and max(forget[-k:]) - max(forget[:-k]) < plateau_epsilon
        and dev_full[-1] <= limit
    ):
        return "plateau"
    return None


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
        learning_rate: float = 1e-5,
        nan_guard: bool = True,
        device: str = "cuda",
        reference_device: str | None = None,
        checkpoint_dir: str | Path | None = None,
        gradient_accumulation_steps: int = 1,
        checkpoint_every: int = 0,
        reference_quantization: BitsAndBytesConfig | None = None,
        seed: int | None = None,
        micro_batch_size: int | None = None,
        loss_chunk: int = 1024,
        letter_ids: list[int] | None = None,
        fallback_threshold: float = 0.5,
        overdamage_patience: int = 0,
        plateau_patience: int = 0,
        plateau_epsilon: float = math.log(1.02),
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
            learning_rate:    AdamW learning rate, tuned on dev over
                              {1e-5, 2e-5, 5e-5} (docs/decisions.md,
                              Reset #3)
            nan_guard:        replace a NaN/inf forget loss with the
                              full-vocabulary entropy -H(p_θ) (crash guard)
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
            reference_quantization: bitsandbytes config for a 4-bit random
                              reference (None = the student's dtype)
            seed:             seeds the random reference and the LoRA init,
                              so both depend only on it (None = global RNG)
            micro_batch_size: 1 = each sequence of a batch alone, losses in
                              chunks of loss_chunk positions (long answers);
                              None = the whole batch in one forward pass
            loss_chunk:       answer positions per lm_head + loss chunk
            letter_ids:       token ids of the option letters A-D (None = no
                              entropy fallback)
            fallback_threshold: the entropy fallback fires at an answer-letter
                              position whose top option probability (softmax
                              over A-D) is above this
            overdamage_patience: halt after this many consecutive dev checks
                              with dev perplexity (full answers) > +5%
                              (0 = off)
            plateau_patience: halt when the forget drop improved by less than
                              plateau_epsilon over this many checks (0 = off;
                              see should_halt)
            plateau_epsilon:  the plateau's minimum improvement (nats/token)
        """
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(f"reference_mode must be one of {REFERENCE_MODES}")
        if gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        if checkpoint_every < 0:
            raise ValueError("checkpoint_every must be >= 0")
        if micro_batch_size not in (None, 1):
            raise ValueError("micro_batch_size must be 1 or None")

        self.lambda_f = lambda_f
        self.temperature = temperature
        self.nan_guard = nan_guard
        self.letter_ids = letter_ids
        self.fallback_threshold = fallback_threshold
        self.overdamage_patience = overdamage_patience
        self.plateau_patience = plateau_patience
        self.plateau_epsilon = plateau_epsilon
        # Set by unlearn when early stopping ended the run
        self.halted_at: int | None = None
        self.halt_reason: str | None = None
        self.reference_mode = reference_mode
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.checkpoint_every = checkpoint_every
        self.micro_batch_size = micro_batch_size
        self.loss_chunk = loss_chunk
        # {name: encoding with input_ids, attention_mask, loss_mask}: the
        # sets of the dev curve (set by the caller before unlearn)
        self.dev_sets: dict[str, dict] = {}
        self.dev_curve: list[dict] = []

        # Student model (the one we are modifying). A model dispatched with
        # device_map (always the case for 4-bit) must not be moved with .to().
        if getattr(student_model, "hf_device_map", None):
            self.device = str(next(student_model.parameters()).device)
        else:
            student_model.to(device)
            self.device = device

        # Reference model (θ₀): randomly initialized, same architecture.
        # Paper: "a frozen reference model f_θ₀ that is randomly initialized"
        #
        # The reference produces high-entropy outputs because its weights are
        # random. Quantizing to 4-bit does not change this: random noise in
        # 4-bit still produces near-uniform softmax outputs.
        #
        # Why write-reload: from_config() does not support
        # quantization_config, and building an 8B model with it needs ~16 GB
        # of RAM. We write the random weights to disk tensor by tensor and
        # reload them in 4-bit. The temp files are deleted after loading.
        self.reference = None
        if seed is not None:
            torch.manual_seed(seed)
        if reference_mode == "random" and reference_quantization is not None:
            self.reference = _quantized_random_reference(
                student_model.config,
                student_model.dtype,
                reference_quantization,
                (
                    "auto"
                    if reference_device == "auto"
                    else (reference_device or self.device)
                ),
                seed,
            )
            self.reference_device = str(next(self.reference.parameters()).device)
        elif reference_mode == "random":
            reference = AutoModelForCausalLM.from_config(
                student_model.config, dtype=student_model.dtype
            )
            if reference_device == "auto":
                self.reference = _dispatch_across_gpus(reference, student_model.dtype)
                self.reference_device = str(next(self.reference.parameters()).device)
            else:
                self.reference_device = reference_device or self.device
                self.reference = reference.to(self.reference_device)
        if self.reference is not None:
            self.reference.eval()  # inference mode only

            # Freeze reference model: no gradients, no updates, ever
            self.reference.requires_grad_(False)

        # Freezes the base weights; peft keeps the adapters in float32, so
        # AdamW is numerically safe whatever the base dtype. Re-seeded so the
        # LoRA init does not depend on the reference mode.
        if seed is not None:
            torch.manual_seed(seed)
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
        if self.micro_batch_size == 1:
            with self._attention_kernels():
                return self._train_step_per_sequence(batch)
        retain_batch, forget_batch = split_batch(batch)

        # --- Retain forward pass ---
        retain_logits = retain_labels = None
        if retain_batch is not None:
            retain_logits = self._forward_student(retain_batch)
            retain_labels = retain_batch["labels"].to(retain_logits.device)

        # --- Forget forward pass (both student and reference) ---
        forget_student_logits = forget_reference_logits = None
        forget_mask = forget_box = None
        if forget_batch is not None:
            forget_student_logits = self._forward_student(forget_batch)
            forget_reference_logits = self._forward_reference(forget_batch)
            if forget_reference_logits is not None:
                forget_reference_logits = forget_reference_logits.to(
                    forget_student_logits.device
                )
            forget_mask = forget_batch["loss_mask"].to(forget_student_logits.device)
            forget_box = forget_batch["box_mask"].to(forget_student_logits.device)

        # --- Combined loss (Equation 3) ---
        total_loss, loss_dict = combined_loss(
            retain_logits=retain_logits,
            retain_labels=retain_labels,
            forget_student_logits=forget_student_logits,
            forget_reference_logits=forget_reference_logits,
            lambda_f=self.lambda_f,
            temperature=self.temperature,
            nan_guard=self.nan_guard,
            forget_attention_mask=forget_mask,
            forget_box_mask=forget_box,
            letter_ids=self.letter_ids,
            fallback_threshold=self.fallback_threshold,
        )

        # --- Backpropagate (scaled: the update averages accumulated batches) ---
        (total_loss / self.gradient_accumulation_steps).backward()

        return loss_dict

    # --- One sequence at a time, chunked logits (micro_batch_size 1) ---

    def _attention_kernels(self):
        """On CUDA, sdpa may only use the flash or the memory-efficient
        kernel (forward and the recomputing backward): the math fallback
        materialises heads x L x L scores, ~5 GB for one long answer on a
        T4, and now fails at once with PyTorch's reason instead.
        factory.no_gqa_attention_without_flash keeps the T4 eligible."""
        if not str(self.device).startswith("cuda"):
            return contextlib.nullcontext()
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])

    @staticmethod
    def _decoder_and_head(model: torch.nn.Module):
        """The transformer body and the lm_head of a (peft) causal LM. A
        peft model's LoRA layers sit inside the body, so they stay active."""
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        return base.base_model, base.get_output_embeddings()

    def _hidden(self, model, ids, mask) -> torch.Tensor:
        body, _ = self._decoder_and_head(model)
        return body(input_ids=ids, attention_mask=mask).last_hidden_state[0]

    def _chunks(self, positions: torch.Tensor) -> list[torch.Tensor]:
        """Memory-sized chunks of `positions`; none for no positions, so a
        sum over the chunks is 0 there (torch.split would give one empty
        chunk, whose mean is NaN: docs/decisions.md, D12)."""
        if not len(positions):
            return []
        return list(torch.split(positions, self.loss_chunk))

    def _retain_sequence_loss(self, ids, mask, labels) -> torch.Tensor:
        """Mean CE over the answer tokens of one sequence (labels != -100)."""
        ids, mask, labels = (t.to(self.device) for t in (ids, mask, labels))
        positions = (labels[0, 1:] != -100).nonzero().flatten()  # predict t + 1
        hidden = self._hidden(self.student, ids, mask)
        _, head = self._decoder_and_head(self.student)
        targets = labels[0, positions + 1]
        total = hidden.new_zeros((), dtype=torch.float32)
        for chunk in self._chunks(torch.arange(len(positions), device=self.device)):

            def ce(h, t):
                return F.cross_entropy(head(h).float(), t, reduction="sum")

            total = total + checkpoint(
                ce, hidden[positions[chunk]], targets[chunk], use_reentrant=False
            )
        return total / max(len(positions), 1)

    def _forget_sequence_loss(
        self, ids, mask, loss_mask, box_mask=None
    ) -> tuple[torch.Tensor, bool, int, int]:
        """Mean forget loss over the loss_mask positions of one sequence:
        KL-to-reference (x T²), except at an answer-letter position
        (box_mask) where the student's top option among A-D has probability
        above fallback_threshold: there -H over A-D (the entropy fallback,
        combined_loss). The full-vocabulary entropy instead of a non-finite
        result (nan_guard). Returns (loss, nan_guard_used, fallback_fired,
        fallback_checked)."""
        positions = loss_mask[0].nonzero().flatten().to(self.device)
        hidden = self._hidden(self.student, ids.to(self.device), mask.to(self.device))
        _, head = self._decoder_and_head(self.student)
        fire = torch.zeros(len(positions), dtype=torch.bool, device=self.device)
        checked = 0
        if box_mask is not None and self.letter_ids:
            is_box = box_mask[0].to(self.device)[positions].bool()
            checked = int(is_box.sum())
            if checked:
                with torch.no_grad():
                    fire[is_box] = fallback_positions(
                        head(hidden[positions[is_box]]),
                        torch.ones(checked, dtype=torch.bool, device=self.device),
                        self.letter_ids,
                        self.fallback_threshold,
                    )
        kl_positions, fired_positions = positions[~fire], positions[fire]
        reference_hidden = ref_head = None
        if self.reference is not None:
            with torch.no_grad():
                reference_hidden = self._hidden(
                    self.reference,
                    ids.to(self.reference_device),
                    mask.to(self.reference_device),
                )[kl_positions.to(self.reference_device)]
            _, ref_head = self._decoder_and_head(self.reference)

        def kl(h, ref_h):
            reference_logits = None
            if ref_h is not None:
                with torch.no_grad():
                    reference_logits = ref_head(ref_h).to(h.device)[None]
            mean = forget_loss_kl(head(h)[None], reference_logits, self.temperature)
            return mean * h.shape[0]

        def option_entropy(h):
            return forget_loss_entropy(head(h)[None][..., self.letter_ids]) * h.shape[0]

        def entropy(h):
            return forget_loss_entropy(head(h)[None]) * h.shape[0]

        total = hidden.new_zeros((), dtype=torch.float32)
        for chunk in self._chunks(torch.arange(len(kl_positions), device=self.device)):
            ref_h = None if reference_hidden is None else reference_hidden[chunk.cpu()]
            total = total + checkpoint(
                kl, hidden[kl_positions[chunk]], ref_h, use_reentrant=False
            )
        if len(fired_positions):
            total = total + checkpoint(
                option_entropy, hidden[fired_positions], use_reentrant=False
            )
        fired = int(fire.sum())
        n = max(len(positions), 1)
        if torch.isfinite(total) or not self.nan_guard:
            return total / n, False, fired, checked
        total = sum(
            checkpoint(entropy, hidden[positions[c]], use_reentrant=False)
            for c in self._chunks(torch.arange(len(positions), device=self.device))
        )
        return total / n, True, fired, checked

    def _train_step_per_sequence(self, batch: dict) -> dict:
        """train_step with every sequence alone: L = mean_r CE_r + λ_F mean_f
        KL_f (each already x T²), backpropagated sequence by sequence."""
        retain_rows = (~batch["is_forget"]).nonzero().flatten().tolist()
        forget_rows = batch["is_forget"].nonzero().flatten().tolist()
        scale = 1 / self.gradient_accumulation_steps
        retain_ce = forget = 0.0
        guard_used = False
        fired = checked = 0
        for row in retain_rows:
            width = int(batch["attention_mask"][row].sum())
            loss = self._retain_sequence_loss(
                *(
                    batch[k][row : row + 1, :width]
                    for k in ("input_ids", "attention_mask", "labels")
                )
            )
            (loss * scale / len(retain_rows)).backward()
            retain_ce += loss.item() / len(retain_rows)
        for row in forget_rows:
            width = int(batch["attention_mask"][row].sum())
            loss, guarded, n_fired, n_checked = self._forget_sequence_loss(
                *(
                    batch[k][row : row + 1, :width]
                    for k in ("input_ids", "attention_mask", "loss_mask", "box_mask")
                )
            )
            (loss * self.lambda_f * scale / len(forget_rows)).backward()
            forget += loss.item() / len(forget_rows)
            guard_used |= guarded
            fired += n_fired
            checked += n_checked
        return {
            "total": retain_ce + self.lambda_f * forget,
            "retain_ce": retain_ce,
            "forget": forget,
            "lambda_f": self.lambda_f,
            "temperature": self.temperature,
            "fallback_fired": fired,
            "fallback_checked": checked,
            "nan_guard_used": guard_used,
        }

    @torch.no_grad()
    def answer_stats(self, encoding: dict) -> dict:
        """
        One forward pass per sequence of an encode_answers encoding:
        - "ll": mean log-likelihood per token of the loss_mask positions'
          next tokens (every answer token in v2, the answer content in v3);
        - "ll_full" (with "full_mask"): the same over the full answers;
          "ll_letters", "ll_words" (with "letter_mask", "word_mask"): over
          the letter mentions and the option words apart (D18);
        - "letter_rate", "letter_mass" (with "box_mask" and "letter_ids"):
          at the position predicting the box letter, the share of answers
          whose most likely token is an option letter, and the mean
          probability on the option letters; "letter_ll": the mean
          log-probability of the original answer's letter; "letter_conf": the
          mean top option probability among A-D (softmax over the four letter
          logits, what the entropy fallback checks). Teacher-forced on the
          original answer, no generation.
        """
        was_training = self.student.training
        self.student.eval()
        _, head = self._decoder_and_head(self.student)
        masks = [k for k in MEASURED_MASKS if k in encoding]
        totals = {k: [0.0, 0] for k in masks}
        letters = encoding.get("letter_ids")
        boxes, top_letter, mass, letter_ll, conf = 0, 0, 0.0, 0.0, 0.0
        try:
            with self._attention_kernels():
                for row in range(len(encoding["input_ids"])):
                    width = int(encoding["attention_mask"][row].sum())
                    ids = encoding["input_ids"][row : row + 1, :width].to(self.device)
                    mask = encoding["attention_mask"][row : row + 1, :width].to(
                        self.device
                    )
                    hidden = self._hidden(self.student, ids, mask)
                    for key in masks:
                        positions = encoding[key][row, :width].nonzero().flatten()
                        for chunk in self._chunks(positions.to(self.device)):
                            logp = F.log_softmax(head(hidden[chunk]).float(), dim=-1)
                            targets = ids[0, chunk + 1]
                            totals[key][0] += (
                                logp.gather(1, targets[:, None]).sum().item()
                            )
                            totals[key][1] += len(chunk)
                    if letters is not None and "box_mask" in encoding:
                        box = encoding["box_mask"][row, :width].nonzero().flatten()
                        if len(box):
                            logits = head(hidden[box[:1].to(self.device)]).float()
                            probs = F.softmax(logits, -1)[0]
                            conf += option_confidence(logits, letters).item()
                            boxes += 1
                            top_letter += int(int(probs.argmax()) in letters)
                            mass += probs[letters].sum().item()
                            target = int(ids[0, int(box[0]) + 1])
                            letter_ll += math.log(max(probs[target].item(), 1e-45))
        finally:
            self.student.train(was_training)
        # A measure over no tokens is left out, not 0 (log-likelihood 0 would
        # read as certainty); "ll" is always given, the rules use it
        stats = {
            MEASURED_MASKS[key]: total / max(count, 1)
            for key, (total, count) in totals.items()
            if count or key == "loss_mask"
        }
        if letters is not None and boxes:
            stats["letter_rate"] = top_letter / boxes
            stats["letter_mass"] = mass / boxes
            stats["letter_ll"] = letter_ll / boxes
            stats["letter_conf"] = conf / boxes
        return stats

    def memory_test(self, dataset) -> dict:
        """One forward + backward, no update, on the longest retain and the
        longest forget sequence of an UnlearningDataset (micro_batch_size
        1 path): {"retain_tokens", "forget_tokens", "peak_gb": {device: GB}}."""

        def longest(ids, mask, *rest):
            row = int(mask.sum(dim=1).argmax())
            width = int(mask[row].sum())
            return [t[row : row + 1, :width] for t in (ids, mask, *rest)]

        retain = longest(dataset.retain_ids, dataset.retain_mask, dataset.retain_labels)
        forget = longest(
            dataset.forget_ids,
            dataset.forget_mask,
            dataset.forget_loss_mask,
            dataset.forget_box_mask,
        )
        cuda = torch.cuda.is_available()
        if cuda:
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
        with self._attention_kernels():
            self._retain_sequence_loss(*retain).backward()
            loss, *_ = self._forget_sequence_loss(*forget)
            loss.backward()
        self.optimizer.zero_grad(set_to_none=True)
        peaks = {}
        if cuda:
            peaks = {
                f"cuda:{i}": torch.cuda.max_memory_allocated(i) / 1e9
                for i in range(torch.cuda.device_count())
            }
        return {
            "retain_tokens": retain[0].shape[1],
            "forget_tokens": forget[0].shape[1],
            "peak_gb": peaks,
        }

    def _dev_check(self, update: int) -> None:
        """Record the dev curve at `update` and keep its adapters."""
        if not self.dev_sets or any(p["update"] == update for p in self.dev_curve):
            return
        point = {"update": update}
        for name, encoding in self.dev_sets.items():
            stats = self.answer_stats(encoding)
            point[name] = stats["ll"]
            for key, suffix in (
                ("ll_full", "full"),
                ("ll_letters", "letters"),
                ("ll_words", "words"),
                ("letter_rate", "letter_rate"),
                ("letter_mass", "letter_mass"),
                ("letter_ll", "letter_ll"),
                ("letter_conf", "letter_conf"),
            ):
                if key in stats:
                    point[f"{name}_{suffix}"] = stats[key]
        self.dev_curve.append(point)
        print(
            "  Dev curve: "
            + " | ".join(
                f"{k} {v:.4f}" if k != "update" else f"update {v}"
                for k, v in point.items()
            )
        )
        if self.checkpoint_dir:
            self.student.save_pretrained(update_dir(self.checkpoint_dir, update))
            path = self.checkpoint_dir / DEV_CURVE
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.dev_curve, indent=2), encoding="utf-8")
            self._prune_updates()

    @staticmethod
    def _stop_if_nan_guard(history: list[dict]) -> None:
        """Raise NanGuardFired if any trained update used the NaN guard
        (docs/decisions.md, D14). Called right after each dev check, so
        the checkpoint and the dev curve are saved first; on a resumed run
        the restored updates count too."""
        fired = [i + 1 for i, s in enumerate(history) if s.get("nan_guard_used")]
        if fired:
            raise NanGuardFired(
                f"NaN GUARD FIRED at {len(fired)} update(s) ({fired[:10]}"
                f"{' ...' if len(fired) > 10 else ''}): a forget loss was not "
                "finite, so the loss is not the documented design. Training "
                "stopped (docs/decisions.md, D14); everything up to this dev "
                "check is saved. Send the Step lines before re-running."
            )

    def _prune_updates(self) -> None:
        """
        Delete the saved update adapters choose_update can no longer pick
        (docs/decisions.md, D10): keep the best admissible update so far and
        the latest one (a resumed run and the smoke test's fallback use it).
        A copy that is not the best so far can never become the pick: later
        checks only add candidates. Curves without dev_full (no selection
        rule) keep every copy.
        """
        if len(self.dev_curve) < 2 or any("dev_full" not in p for p in self.dev_curve):
            return
        keep = {max(p["update"] for p in self.dev_curve)}
        best = choose_update(self.dev_curve)["update"]
        if best is not None:
            keep.add(best)
        for folder in self.checkpoint_dir.glob("update_*"):
            if int(folder.name.split("_")[1]) not in keep:
                shutil.rmtree(folder)

    def load_update(self, update: int) -> None:
        """Load the adapters saved at `update` (dev curve checkpoints)."""
        folder = update_dir(self.checkpoint_dir, update)
        set_peft_model_state_dict(
            self.student, load_peft_weights(str(folder), device=self.device)
        )
        print(f"Loaded the adapters of update {update}: {folder}")

    def _halted(self) -> bool:
        """Early stopping on the dev curve so far (should_halt): sets
        halted_at and halt_reason, and says whether the run ends here."""
        if len(self.dev_curve) < 2:
            return False
        reason = should_halt(
            self.dev_curve,
            self.overdamage_patience,
            self.plateau_patience,
            self.plateau_epsilon,
        )
        if reason is None:
            return False
        self.halted_at = max(p["update"] for p in self.dev_curve)
        self.halt_reason = reason
        print(f"HALTED at update {self.halted_at}: {reason} (early stopping)")
        return True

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
        With dev_sets, early stopping (should_halt) may end the run after a
        dev check; a halted run is recognised from its dev curve on a re-run
        and never trained further.

        Args:
            dataloader: DataLoader yielding mixed batches (its batch sampler's
                        set_epoch, if any, fixes each epoch's order)
            epochs: total number of training epochs (not specified by the
                    paper; our choice). With a fixed number of batches per
                    epoch (MixedBatchSampler num_batches): 1
            log_every: print loss every N steps

        Returns:
            history: list of loss dicts for analysis (all epochs, including
                     those restored from a checkpoint)
        """
        start_epoch, skip, history = (
            self._load_checkpoint() if self.checkpoint_dir else (0, 0, [])
        )
        # Before any return: a finished run's re-run needs its dev curve
        if self.checkpoint_dir and (self.checkpoint_dir / DEV_CURVE).exists():
            self.dev_curve = json.loads((self.checkpoint_dir / DEV_CURVE).read_text())
        sampler = getattr(dataloader, "batch_sampler", None)
        fixed_length = getattr(sampler, "num_batches", None) is not None
        if fixed_length and epochs == 1 and 0 < len(history) < len(dataloader):
            # A run stopped short (a smaller max_updates, a halt) continues
            # to this run's length unless the dev curve halts it below: the
            # batch order does not depend on the length
            start_epoch, skip = 0, len(history)
        if start_epoch >= epochs:
            print(f"Already trained for {start_epoch} epoch(s): skipping training")
            return history
        global_step = len(history)
        save_every = self.checkpoint_every * self.gradient_accumulation_steps
        self._dev_check(len(history) // self.gradient_accumulation_steps)
        self._stop_if_nan_guard(history)
        if self._halted():
            return history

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
                        self._dev_check(
                            len(history) // self.gradient_accumulation_steps
                        )
                        self._stop_if_nan_guard(history)
                        if self._halted():
                            return history
                        if time_up():
                            raise SessionTimeUp(stop_message())

                if global_step % log_every == 0:
                    print(
                        log_line(
                            global_step,
                            history[-min(log_every, len(epoch_losses)) :],
                        )
                    )

            if len(epoch_losses) % self.gradient_accumulation_steps:
                self._update()  # leftover batches: no gradient crosses an epoch
            avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
            print(f"Epoch {epoch+1}/{epochs} | " f"Avg Loss: {avg_epoch_loss:.4f}")
            if self.checkpoint_dir:
                self._save_checkpoint(epoch + 1, 0, history)
                self._dev_check(
                    math.ceil(len(history) / self.gradient_accumulation_steps)
                )
                self._stop_if_nan_guard(history)
                if epoch + 1 < epochs and self._halted():
                    return history
                if time_up() and epoch + 1 < epochs:
                    raise SessionTimeUp(stop_message())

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


SHARD_BYTES = 2 * 1024**3  # random checkpoint shard size (peak RAM ~ one shard)


def _write_random_checkpoint(config, path: Path, dtype: torch.dtype, seed: int) -> None:
    """
    A randomly initialised checkpoint of `config`'s architecture, written
    tensor by tensor (never the whole model in memory), with the same init
    as from_config for Qwen3/Llama-style models: weights ~ N(0,
    initializer_range), biases 0, norm weights 1.
    """
    from accelerate import init_empty_weights
    from safetensors.torch import save_file

    config = copy.deepcopy(config)
    if hasattr(config, "quantization_config"):  # a 4-bit student's settings
        del config.quantization_config
    # Set by bitsandbytes loading (a torch.dtype); transformers drops it on
    # save only together with quantization_config, else JSON fails
    config.__dict__.pop("_pre_quantization_dtype", None)
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(config)
    generator = torch.Generator().manual_seed(seed)
    std = config.initializer_range

    path.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    shard: dict[str, torch.Tensor] = {}
    shard_bytes = total_bytes = 0

    def flush():
        nonlocal shard, shard_bytes
        name = f"model-{len(set(weight_map.values())) + 1:05d}.safetensors"
        save_file(shard, str(path / name), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(shard, name))
        shard, shard_bytes = {}, 0

    for name, meta in skeleton.state_dict().items():
        if name.endswith("bias"):
            tensor = torch.zeros(meta.shape, dtype=dtype)
        elif meta.ndim == 1:  # RMSNorm / LayerNorm weights
            tensor = torch.ones(meta.shape, dtype=dtype)
        else:
            tensor = torch.empty(meta.shape).normal_(0.0, std, generator=generator)
            tensor = tensor.to(dtype)
        shard[name] = tensor
        size = tensor.numel() * tensor.element_size()
        shard_bytes += size
        total_bytes += size
        if shard_bytes >= SHARD_BYTES:
            flush()
    if shard:
        flush()
    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (path / "model.safetensors.index.json").write_text(json.dumps(index), "utf-8")
    config.save_pretrained(path)


def _quantized_random_reference(
    config,
    dtype: torch.dtype,
    quantization: BitsAndBytesConfig,
    device: str,
    seed: int | None,
) -> torch.nn.Module:
    """A frozen random reference in 4-bit: write-reload through a temp dir."""
    if seed is None:
        seed = int(torch.randint(2**31 - 1, ()))  # from the global RNG
    tmp = Path(tempfile.mkdtemp(prefix="sbu_random_reference_"))
    try:
        _write_random_checkpoint(config, tmp, dtype, seed)
        reference = AutoModelForCausalLM.from_pretrained(
            tmp,
            quantization_config=quantization,
            dtype=dtype,
            device_map=device if device == "auto" else {"": device},
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"Random reference: 4-bit, {reference.get_memory_footprint() / 1e9:.1f} GB")
    return reference
