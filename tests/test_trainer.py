import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

from sbu.parameter.data import create_dataloader, split_batch
from sbu.parameter.trainer import ParameterUnlearner


def _tiny_gpt2():
    torch.manual_seed(0)
    config = GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=50, n_positions=16)
    return GPT2LMHeadModel(config)


def _mixed_dataset():
    from sbu.parameter.data import UnlearningDataset

    ids = torch.randint(1, 50, (4, 8))
    mask = torch.ones_like(ids)
    mask[:, 6:] = 0
    labels = ids.clone()
    labels[mask == 0] = -100
    return UnlearningDataset(
        {"input_ids": ids[:2], "attention_mask": mask[:2], "labels": labels[:2]},
        {"input_ids": ids[2:], "attention_mask": mask[2:]},
    )


@pytest.mark.parametrize("model_class", [AutoModelForCausalLM, GPT2LMHeadModel])
def test_reference_is_random_frozen_same_architecture(model_class):
    student = _tiny_gpt2()
    unlearner = ParameterUnlearner(student, model_class, student.config, device="cpu")
    ref = unlearner.reference
    assert type(ref) is type(student)
    assert all(not p.requires_grad for p in ref.parameters())
    assert not torch.equal(ref.transformer.wte.weight, student.transformer.wte.weight)


def test_unlearn_updates_student_only():
    student = _tiny_gpt2()
    unlearner = ParameterUnlearner(
        student, GPT2LMHeadModel, student.config, learning_rate=1e-2, device="cpu"
    )
    ref_before = [p.clone() for p in unlearner.reference.parameters()]
    student_before = [p.clone() for p in student.parameters()]

    loader = create_dataloader(_mixed_dataset(), batch_size=4, shuffle=False)
    history = unlearner.unlearn(loader, epochs=2)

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


def test_single_sided_batches_train():
    student = _tiny_gpt2()
    unlearner = ParameterUnlearner(
        student, GPT2LMHeadModel, student.config, device="cpu"
    )
    batch = next(iter(create_dataloader(_mixed_dataset(), batch_size=4, shuffle=False)))
    retain, forget = split_batch(batch)
    retain_only = {**retain, "is_forget": torch.zeros(2, dtype=torch.bool)}
    forget_only = {
        **forget,
        "labels": torch.full_like(forget["input_ids"], -100),
        "is_forget": torch.ones(2, dtype=torch.bool),
    }
    assert unlearner.train_step(retain_only)["forget"] == 0.0
    assert unlearner.train_step(forget_only)["retain_ce"] == 0.0
