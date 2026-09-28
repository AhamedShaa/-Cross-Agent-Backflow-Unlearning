import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from sbu.parameter.data import UnlearningDataset, create_dataloader, split_batch
from sbu.parameter.trainer import ParameterUnlearner


def _tiny_gpt2(dtype=torch.float32):
    torch.manual_seed(0)
    config = GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=50, n_positions=16)
    return GPT2LMHeadModel(config).to(dtype)


def _mixed_dataset():
    ids = torch.randint(1, 50, (4, 8))
    mask = torch.ones_like(ids)
    mask[:, 6:] = 0
    labels = ids.clone()
    labels[mask == 0] = -100
    return UnlearningDataset(
        {"input_ids": ids[:2], "attention_mask": mask[:2], "labels": labels[:2]},
        {"input_ids": ids[2:], "attention_mask": mask[2:]},
    )


def _loader():
    return create_dataloader(_mixed_dataset(), batch_size=4, shuffle=False)


def test_reference_is_random_frozen_same_architecture():
    student = _tiny_gpt2()
    unlearner = ParameterUnlearner(student, reference_mode="random", device="cpu")
    ref = unlearner.reference
    assert type(ref) is type(student)
    assert not ref.training
    assert all(not p.requires_grad for p in ref.parameters())
    # Random init, not a copy of the pretrained weights
    assert not torch.equal(ref.transformer.wte.weight, student.transformer.wte.weight)


def test_reference_matches_student_dtype():
    student = _tiny_gpt2(torch.bfloat16)
    unlearner = ParameterUnlearner(student, device="cpu")
    assert next(unlearner.reference.parameters()).dtype == torch.bfloat16


def test_uniform_mode_loads_no_reference():
    student = _tiny_gpt2()
    unlearner = ParameterUnlearner(student, reference_mode="uniform", device="cpu")
    assert unlearner.reference is None
    history = unlearner.unlearn(_loader(), epochs=1)
    assert torch.isfinite(torch.tensor(history[0]["forget"]))


def test_full_fine_tuning_updates_all_student_params_only():
    student = _tiny_gpt2()
    unlearner = ParameterUnlearner(student, learning_rate=1e-2, device="cpu")
    # Optimizer covers every student parameter (no adapters, no freezing)
    optimized = {id(p) for g in unlearner.optimizer.param_groups for p in g["params"]}
    assert optimized == {id(p) for p in student.parameters()}

    ref_before = [p.clone() for p in unlearner.reference.parameters()]
    student_before = [p.clone() for p in student.parameters()]
    history = unlearner.unlearn(_loader(), epochs=2)

    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(h["total"])) for h in history)
    assert any(
        not torch.equal(a, b)
        for a, b in zip(student_before, student.parameters(), strict=True)
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(ref_before, unlearner.reference.parameters(), strict=True)
    )


def test_float16_training_is_rejected():
    with pytest.raises(ValueError, match="float16"):
        ParameterUnlearner(_tiny_gpt2(torch.float16), device="cpu")


def test_invalid_reference_mode_rejected():
    with pytest.raises(ValueError, match="reference_mode"):
        ParameterUnlearner(_tiny_gpt2(), reference_mode="pretrained", device="cpu")


def test_single_sided_batches_train():
    student = _tiny_gpt2()
    unlearner = ParameterUnlearner(student, device="cpu")
    retain, forget = split_batch(next(iter(_loader())))
    retain_only = {**retain, "is_forget": torch.zeros(2, dtype=torch.bool)}
    forget_only = {
        **forget,
        "labels": torch.full_like(forget["input_ids"], -100),
        "is_forget": torch.ones(2, dtype=torch.bool),
    }
    assert unlearner.train_step(retain_only)["forget"] == 0.0
    assert unlearner.train_step(forget_only)["retain_ce"] == 0.0
