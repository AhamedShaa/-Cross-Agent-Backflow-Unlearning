import pytest
import torch

from sbu.multiagent._llm import make_llm_fn
from sbu.parameter.lora_utils import default_lora_config
from sbu.parameter.trainer import ParameterUnlearner
from tests.test_trainer import tiny_qwen2
from tests.toy import ToyTokenizer


def _peft_model():
    model = ParameterUnlearner(
        tiny_qwen2(), default_lora_config(r=4), device="cpu"
    ).get_student_model()
    # Non-zero adapters, so "adapters on" and "adapters off" differ
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param)
    return model


def _adapters_disabled_during_generate(model, base_only):
    seen = []
    generate = model.generate

    def spy(**kwargs):
        layer = model.base_model.model.model.layers[0].self_attn.q_proj
        seen.append(layer.disable_adapters)
        return generate(**kwargs)

    model.generate = spy
    make_llm_fn(model, ToyTokenizer(), max_new_tokens=2, base_only=base_only)("a b c")
    return seen[0]


def test_base_only_generates_with_adapters_off():
    model = _peft_model()
    assert _adapters_disabled_during_generate(model, base_only=True)
    assert not _adapters_disabled_during_generate(model, base_only=False)
    # The context manager restores the adapters afterwards
    assert not model.base_model.model.model.layers[0].self_attn.q_proj.disable_adapters


def test_base_only_needs_a_peft_model():
    with pytest.raises(TypeError, match="peft"):
        make_llm_fn(tiny_qwen2(), ToyTokenizer(), base_only=True)
