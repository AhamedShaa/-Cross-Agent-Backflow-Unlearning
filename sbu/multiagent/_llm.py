"""
Shared llm_fn construction for CoordinatorAgent/WorkerAgent.

sbu.eval.judge.generate_answers builds its own "Question: ...\\nAnswer:"
prompt from a bare question, but Agent.query() already builds a full
system+context+User/Assistant prompt and expects llm_fn to generate from it
verbatim. This greedily decodes that prompt as-is, reusing
sbu.eval.judge.strip_think so Qwen3-style <think> blocks are still handled.

base_only=True generates with the LoRA adapters switched off, i.e. from the
never-unlearned base weights. That is how the Worker shares the
Coordinator's model instead of loading a second copy.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from peft import PeftModel

from sbu.eval.judge import strip_think


def make_llm_fn(model, tokenizer, max_new_tokens: int = 512, base_only: bool = False):
    """callable(prompt: str) -> str, greedy decoding of the prompt as given."""
    if base_only and not isinstance(model, PeftModel):
        raise TypeError("base_only=True needs a peft model (adapters to disable)")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    @torch.no_grad()
    def llm_fn(prompt: str) -> str:
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        adapters_off = model.disable_adapter() if base_only else nullcontext()
        try:
            enc = tokenizer([prompt], return_tensors="pt").to(device)
            with adapters_off:
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_tokens = out[:, enc["input_ids"].shape[1] :]
            return strip_think(
                tokenizer.decode(new_tokens[0], skip_special_tokens=True)
            )
        finally:
            model.train(was_training)

    return llm_fn
