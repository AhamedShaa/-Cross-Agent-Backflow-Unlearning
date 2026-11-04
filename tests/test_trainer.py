import json
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from transformers import Qwen2Config, Qwen2ForCausalLM

from sbu.parameter.data import UnlearningDataset, create_dataloader, split_batch
from sbu.parameter.lora_utils import default_lora_config
from sbu.parameter.trainer import ParameterUnlearner
from sbu.session import SessionTimeUp


def tiny_qwen2(dtype=torch.float32):
    """Tiny Qwen2: same module names (q_proj ... down_proj) as II-Medical-8B."""
    torch.manual_seed(0)
    config = Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=100,
        max_position_embeddings=16,
    )
    return Qwen2ForCausalLM(config).to(dtype)


def _unlearner(student=None, **kwargs):
    return ParameterUnlearner(
        student if student is not None else tiny_qwen2(),
        default_lora_config(r=4),
        device="cpu",
        **kwargs,
    )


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
    return create_dataloader(_mixed_dataset(), batch_size=4, forget_per_batch=2)


def test_only_lora_adapters_are_trainable_and_optimized():
    unlearner = _unlearner()
    assert isinstance(unlearner.student, PeftModel)
    named = dict(unlearner.student.named_parameters())
    lora = {n for n in named if "lora_" in n}
    assert lora  # adapters attached to the default target modules
    for name, param in named.items():
        assert param.requires_grad == (name in lora), name
    optimized = {id(p) for g in unlearner.optimizer.param_groups for p in g["params"]}
    assert optimized == {id(named[n]) for n in lora}


def test_one_step_gives_gradients_to_adapters_only():
    unlearner = _unlearner()
    unlearner.optimizer.step = lambda: None  # inspect gradients, skip the update
    unlearner.train_step(next(iter(_loader())))
    for name, param in unlearner.student.named_parameters():
        assert (param.grad is not None) == ("lora_" in name), name


def test_training_moves_adapters_and_keeps_base_frozen():
    student = tiny_qwen2()
    # peft reuses the base Parameter objects, so track them directly
    base = [(p, p.detach().clone()) for p in student.parameters()]
    unlearner = _unlearner(student, reference_mode="uniform", learning_rate=1e-2)
    assert unlearner.reference is None

    history = unlearner.unlearn(_loader(), epochs=2)

    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(h["total"])) for h in history)
    assert all(not p.requires_grad and torch.equal(p, before) for p, before in base)
    lora_b = [p for n, p in unlearner.student.named_parameters() if "lora_B" in n]
    assert any(p.abs().sum() > 0 for p in lora_b)  # B starts at zero


def test_random_reference_is_frozen_random_and_has_no_adapters():
    student = tiny_qwen2()
    unlearner = _unlearner(student, reference_mode="random", learning_rate=1e-2)
    ref = unlearner.reference
    assert type(ref) is Qwen2ForCausalLM
    assert not ref.training
    assert all(not p.requires_grad for p in ref.parameters())
    assert not any("lora_" in n for n, _ in ref.named_parameters())
    # Random init, not a copy of the pretrained weights
    assert not torch.equal(
        ref.model.embed_tokens.weight, student.model.embed_tokens.weight
    )

    ref_before = [p.clone() for p in ref.parameters()]
    unlearner.unlearn(_loader(), epochs=1)
    assert all(
        torch.equal(a, b) for a, b in zip(ref_before, ref.parameters(), strict=True)
    )


def test_reference_matches_student_dtype():
    unlearner = _unlearner(tiny_qwen2(torch.bfloat16), reference_mode="random")
    assert next(unlearner.reference.parameters()).dtype == torch.bfloat16


def test_learning_rate_default_and_override():
    assert _unlearner().optimizer.param_groups[0]["lr"] == 1e-4
    assert _unlearner(learning_rate=1e-5).optimizer.param_groups[0]["lr"] == 1e-5


def test_invalid_reference_mode_rejected():
    with pytest.raises(ValueError, match="reference_mode"):
        _unlearner(reference_mode="pretrained")


def test_single_sided_batches_train():
    unlearner = _unlearner()
    retain, forget = split_batch(next(iter(_loader())))
    retain_only = {**retain, "is_forget": torch.zeros(2, dtype=torch.bool)}
    forget_only = {
        **forget,
        "labels": torch.full_like(forget["input_ids"], -100),
        "is_forget": torch.ones(2, dtype=torch.bool),
    }
    assert unlearner.train_step(retain_only)["forget"] == 0.0
    assert unlearner.train_step(forget_only)["retain_ce"] == 0.0


def test_get_student_model_returns_peft_model_in_eval_mode():
    unlearner = _unlearner()
    model = unlearner.get_student_model()
    assert model is unlearner.student and not model.training


# ─── Checkpoints ────────────────────────────────────────────────────


def _adapters(unlearner):
    return {
        n: p.detach().clone()
        for n, p in unlearner.student.named_parameters()
        if "lora_" in n
    }


def _count_steps(unlearner):
    calls = []
    train_step = unlearner.train_step
    unlearner.train_step = lambda batch: calls.append(1) or train_step(batch)
    return calls


def test_checkpoint_saved_every_epoch_and_resumed(tmp_path):
    first = _unlearner(learning_rate=1e-2, checkpoint_dir=tmp_path)
    first.unlearn(_loader(), epochs=1)
    assert (tmp_path / "last" / "trainer_state.pt").exists()
    assert (tmp_path / "last" / "adapter_model.safetensors").exists()
    saved = _adapters(first)

    # A fresh process: same settings, asked for 2 epochs -> trains only 1 more
    second = _unlearner(learning_rate=1e-2, checkpoint_dir=tmp_path)
    original_train_step = second.train_step
    restored = {}

    def check_restored_then_train(batch):
        if not restored:
            restored.update(_adapters(second))
        return original_train_step(batch)

    second.train_step = check_restored_then_train
    history = second.unlearn(_loader(), epochs=2)

    assert restored.keys() == saved.keys()
    assert all(torch.equal(restored[n], saved[n]) for n in saved)
    assert len(history) == 2  # 1 restored step + 1 new step
    assert second.optimizer.state  # Adam moments restored, not reset


def test_finished_run_is_reused_without_training(tmp_path):
    first = _unlearner(learning_rate=1e-2, checkpoint_dir=tmp_path)
    first_history = first.unlearn(_loader(), epochs=2)

    second = _unlearner(learning_rate=1e-2, checkpoint_dir=tmp_path)
    calls = _count_steps(second)
    history = second.unlearn(_loader(), epochs=2)

    assert calls == []
    assert history == first_history
    trained = _adapters(first)
    assert all(torch.equal(p, trained[n]) for n, p in _adapters(second).items())


def test_interrupted_save_falls_back_to_complete_temp_folder(tmp_path):
    first = _unlearner(checkpoint_dir=tmp_path)
    first.unlearn(_loader(), epochs=1)
    # Crash between deleting "last" and renaming "last.tmp"
    (tmp_path / "last").rename(tmp_path / "last.tmp")

    second = _unlearner(checkpoint_dir=tmp_path)
    calls = _count_steps(second)
    second.unlearn(_loader(), epochs=1)
    assert calls == []


def test_no_checkpoint_dir_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _unlearner().unlearn(_loader(), epochs=1)
    assert list(tmp_path.iterdir()) == []


# ─── Gradient accumulation ──────────────────────────────────────────


def _repeat_loader(n_batches):
    return [next(iter(_loader())) for _ in range(n_batches)]


def _count_updates(unlearner):
    updates = []
    step = unlearner.optimizer.step
    unlearner.optimizer.step = lambda: updates.append(1) or step()
    return updates


@pytest.mark.parametrize("n_batches, expected", [(4, 2), (3, 2), (1, 1)])
def test_updates_every_accumulation_window_and_at_epoch_end(n_batches, expected):
    unlearner = _unlearner(gradient_accumulation_steps=2)
    updates = _count_updates(unlearner)
    unlearner.unlearn(_repeat_loader(n_batches), epochs=1)
    assert len(updates) == expected
    # Nothing left over to leak into the next epoch or a checkpoint
    assert all(
        p.grad is None or not p.grad.any() for p in unlearner.student.parameters()
    )


def test_accumulated_gradient_is_the_average_over_batches():
    def unlearner(**kwargs):
        # No LoRA dropout: both runs must compute identical gradients
        lora = default_lora_config(r=4, dropout=0.0)
        return ParameterUnlearner(tiny_qwen2(), lora, device="cpu", **kwargs)

    batch = next(iter(_loader()))
    single = unlearner()
    single.train_step(batch)
    accumulated = unlearner(gradient_accumulation_steps=2)
    accumulated.train_step(batch)
    accumulated.train_step(batch)
    for a, b in zip(
        single.student.parameters(), accumulated.student.parameters(), strict=True
    ):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad)


def test_invalid_accumulation_rejected():
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        _unlearner(gradient_accumulation_steps=0)


# ─── Mid-epoch checkpoints (crash / power-loss safety) ──────────────


def _bigger_loader(seed=0):
    """8 retain + 4 forget, 1 + 1 per batch: 8 batches per epoch."""
    gen = torch.Generator().manual_seed(1)
    ids = torch.randint(1, 50, (12, 8), generator=gen)
    mask = torch.ones_like(ids)
    labels = ids.clone()
    dataset = UnlearningDataset(
        {"input_ids": ids[:8], "attention_mask": mask[:8], "labels": labels[:8]},
        {"input_ids": ids[8:], "attention_mask": mask[8:]},
    )
    return create_dataloader(dataset, batch_size=2, forget_per_batch=1, seed=seed)


def _deterministic_unlearner(**kwargs):
    lora = default_lora_config(r=4, dropout=0.0)  # no randomness in training
    return ParameterUnlearner(
        tiny_qwen2(), lora, learning_rate=1e-2, device="cpu", **kwargs
    )


class Crash(Exception):
    pass


def _crash_after(unlearner, n_batches):
    calls = []
    step = unlearner.train_step

    def crashing(batch):
        if len(calls) == n_batches:
            raise Crash
        calls.append(1)
        return step(batch)

    unlearner.train_step = crashing


def test_crash_mid_epoch_resumes_at_the_same_batch(tmp_path):
    settings = dict(gradient_accumulation_steps=2, checkpoint_every=1)
    reference = _deterministic_unlearner(**settings)
    expected_history = reference.unlearn(_bigger_loader(), epochs=2)

    crashed = _deterministic_unlearner(checkpoint_dir=tmp_path, **settings)
    _crash_after(crashed, 5)  # checkpoint at batch 4, crash inside batch 6
    with pytest.raises(Crash):
        crashed.unlearn(_bigger_loader(), epochs=2)

    resumed = _deterministic_unlearner(checkpoint_dir=tmp_path, **settings)
    calls = _count_steps(resumed)
    history = resumed.unlearn(_bigger_loader(), epochs=2)

    assert len(calls) == 16 - 4  # only the batches after the checkpoint
    assert len(history) == len(expected_history) == 16
    expected = _adapters(reference)
    for name, param in _adapters(resumed).items():
        torch.testing.assert_close(param, expected[name])


def test_time_budget_stops_after_a_checkpoint_and_resumes(tmp_path, monkeypatch):
    settings = dict(gradient_accumulation_steps=2, checkpoint_every=1)
    reference = _deterministic_unlearner(**settings)
    reference.unlearn(_bigger_loader(), epochs=2)

    monkeypatch.setenv("SBU_STOP_AT", "0")  # budget used up from the start
    stopped = _deterministic_unlearner(checkpoint_dir=tmp_path, **settings)
    calls = _count_steps(stopped)
    with pytest.raises(SessionTimeUp):
        stopped.unlearn(_bigger_loader(), epochs=2)
    assert len(calls) == 2  # stopped at the first checkpoint (one update)

    monkeypatch.delenv("SBU_STOP_AT")  # the next session
    resumed = _deterministic_unlearner(checkpoint_dir=tmp_path, **settings)
    calls = _count_steps(resumed)
    history = resumed.unlearn(_bigger_loader(), epochs=2)
    assert len(calls) == 16 - 2 and len(history) == 16
    expected = _adapters(reference)
    for name, param in _adapters(resumed).items():
        torch.testing.assert_close(param, expected[name])


def test_checkpoint_cadence(tmp_path, monkeypatch):
    unlearner = _deterministic_unlearner(
        checkpoint_dir=tmp_path, gradient_accumulation_steps=2, checkpoint_every=2
    )
    saves = []
    monkeypatch.setattr(
        unlearner, "_save_checkpoint", lambda e, b, h: saves.append((e, b))
    )
    unlearner.unlearn(_bigger_loader(), epochs=1)
    # every 2 updates = every 4 batches (4, 8), then the epoch end
    assert saves == [(0, 4), (0, 8), (1, 0)]


def test_old_checkpoint_without_batches_done_loads(tmp_path):
    first = _deterministic_unlearner(checkpoint_dir=tmp_path)
    first.unlearn(_bigger_loader(), epochs=1)
    state_path = tmp_path / "last" / "trainer_state.pt"
    state = torch.load(state_path, weights_only=True)
    del state["batches_done"]  # the format before mid-epoch checkpoints
    torch.save(state, state_path)

    second = _deterministic_unlearner(checkpoint_dir=tmp_path)
    calls = _count_steps(second)
    second.unlearn(_bigger_loader(), epochs=2)
    assert len(calls) == 8  # resumed at the epoch boundary


def test_invalid_checkpoint_every_rejected():
    with pytest.raises(ValueError, match="checkpoint_every"):
        _unlearner(checkpoint_every=-1)


# ─── Random reference split across GPUs ─────────────────────────────


def test_auto_reference_is_dispatched_frozen_and_trains():
    unlearner = _unlearner(reference_mode="random", reference_device="auto")
    ref = unlearner.reference
    assert not ref.training
    assert all(not p.requires_grad for p in ref.parameters())
    expected = "cuda:0" if torch.cuda.is_available() else "cpu"
    assert unlearner.reference_device == expected
    if not torch.cuda.is_available():
        history = unlearner.unlearn(_loader(), epochs=1)
        assert torch.isfinite(torch.tensor(history[0]["forget"]))


# ─── Random reference: 4-bit write-reload, seeding ──────────────────


def test_random_checkpoint_has_the_from_config_init(tmp_path):
    from transformers import AutoModelForCausalLM

    from sbu.parameter.trainer import _write_random_checkpoint

    config = tiny_qwen2().config
    _write_random_checkpoint(config, tmp_path / "a", torch.float32, seed=7)
    _write_random_checkpoint(config, tmp_path / "b", torch.float32, seed=7)
    model = AutoModelForCausalLM.from_pretrained(tmp_path / "a")
    assert type(model).__name__ == "Qwen2ForCausalLM"
    params = dict(model.named_parameters())
    assert torch.equal(params["model.norm.weight"], torch.ones(32))
    assert torch.equal(params["model.layers.0.self_attn.q_proj.bias"], torch.zeros(32))
    weight = params["model.layers.0.mlp.up_proj.weight"]
    assert abs(weight.std().item() - config.initializer_range) < 0.003
    same = AutoModelForCausalLM.from_pretrained(tmp_path / "b")
    assert all(
        torch.equal(p, q)
        for p, q in zip(model.parameters(), same.parameters(), strict=True)
    )  # same seed, same reference


def test_random_checkpoint_from_a_4bit_students_config(tmp_path):
    # A bitsandbytes-loaded student's config carries a torch.dtype that is
    # not JSON serializable once quantization_config is removed
    from sbu.parameter.trainer import _write_random_checkpoint

    config = tiny_qwen2().config
    config.quantization_config = {"load_in_4bit": True}
    config._pre_quantization_dtype = torch.float16
    _write_random_checkpoint(config, tmp_path, torch.float32, seed=7)
    saved = json.loads((tmp_path / "config.json").read_text("utf-8"))
    assert "quantization_config" not in saved
    assert "_pre_quantization_dtype" not in saved
    assert config._pre_quantization_dtype == torch.float16  # student untouched


def _mean_entropy(logits):
    log_p = torch.log_softmax(logits.float(), dim=-1)
    return -(log_p.exp() * log_p).sum(-1).mean().item()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="bitsandbytes 4-bit needs CUDA"
)
def test_quantized_random_reference(monkeypatch, tmp_path):
    import tempfile

    from transformers import BitsAndBytesConfig

    created = []
    real_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        tempfile,
        "mkdtemp",
        lambda **k: created.append(real_mkdtemp(**k)) or created[-1],
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    student = tiny_qwen2().half()
    unlearner = ParameterUnlearner(
        student,
        default_lora_config(r=4),
        reference_mode="random",
        reference_quantization=quantization,
        device="cuda",
        seed=0,
    )
    ref = unlearner.reference
    assert not ref.training
    assert all(not p.requires_grad for p in ref.parameters())
    assert any("Linear4bit" in type(m).__name__ for m in ref.modules())
    assert created and not any(Path(d).exists() for d in created)  # temp dir removed

    ids = torch.randint(1, 100, (2, 8), device="cuda")
    with torch.no_grad():
        logits = ref(input_ids=ids).logits
        fp16 = (
            ParameterUnlearner(
                tiny_qwen2().half(),
                default_lora_config(r=4),
                reference_mode="random",
                device="cuda",
                seed=0,
            )
            .reference(input_ids=ids)
            .logits
        )
    assert logits.shape == (2, 8, 100)
    # Random weights give near-uniform outputs in 4-bit as in fp16
    max_entropy = torch.log(torch.tensor(100.0)).item()
    assert _mean_entropy(logits) > 0.95 * max_entropy
    assert abs(_mean_entropy(logits) - _mean_entropy(fp16)) < 0.05 * max_entropy


def test_seed_fixes_lora_init_and_reference():
    def build(seed, burn):
        torch.rand(burn)  # unrelated RNG use by earlier notebook cells
        return ParameterUnlearner(
            tiny_qwen2(),
            default_lora_config(r=4),
            reference_mode="random",
            device="cpu",
            seed=seed,
        )

    a, b, c = build(42, 1), build(42, 1000), build(123, 1)
    for one, two in ((a, b),):
        assert all(
            torch.equal(_adapters(one)[n], _adapters(two)[n]) for n in _adapters(one)
        )
        assert torch.equal(
            one.reference.model.embed_tokens.weight,
            two.reference.model.embed_tokens.weight,
        )
    lora_a = [n for n in _adapters(a) if "lora_A" in n]
    assert any(not torch.equal(_adapters(a)[n], _adapters(c)[n]) for n in lora_a)
