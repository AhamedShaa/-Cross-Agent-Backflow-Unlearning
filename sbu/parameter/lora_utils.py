"""
LoRA configuration for the parameter pathway.

Defaults follow Biderman et al. 2024 ("LoRA Learns Less and Forgets Less"):
adapters on every linear layer of attention and MLP, alpha = 2r.
"""

from peft import LoraConfig

from sbu.config import LORA_TARGET_MODULES


def default_lora_config(
    r: int = 16,
    target_modules: list[str] | None = None,
    alpha: int | None = None,
    dropout: float = 0.05,
) -> LoraConfig:
    """
    LoRA configuration for SBU parameter unlearning.

    Args:
        r:              LoRA rank. Higher = more capacity to change behaviour.
                        16 is a good start; try 32 or 64 if forget accuracy
                        does not drop enough.
        target_modules: weight matrices to attach adapters to
                        (None = all 7 attention + MLP projections). For a
                        different architecture, inspect model.named_modules().
        alpha:          LoRA scaling (None = 2 * r).
        dropout:        dropout on the adapter input.
    """
    return LoraConfig(
        r=r,
        lora_alpha=2 * r if alpha is None else alpha,
        target_modules=list(target_modules or LORA_TARGET_MODULES),
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
