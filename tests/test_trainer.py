import json
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from transformers import Qwen2Config, Qwen2ForCausalLM

from sbu.parameter.data import UnlearningDataset, create_dataloader, split_batch
from sbu.parameter.lora_utils import default_lora_config
from sbu.parameter.losses import forget_loss_kl, retain_loss
from sbu.parameter.trainer import (
    ParameterUnlearner,
    choose_update,
    log_line,
    pilot_verdict,
)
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


# ─── v2: one sequence at a time, chunked logits, dev curve ───────────


def _answer_dataset(n_retain=4, n_forget=4, length=12):
    """Retain labels and forget loss masks on the answer positions."""
    gen = torch.Generator().manual_seed(3)
    ids = torch.randint(1, 50, (n_retain + n_forget, length), generator=gen)
    mask = torch.ones_like(ids)
    mask[1, 10:] = 0  # one shorter sequence
    labels = torch.full_like(ids, -100)
    labels[:, 5:] = ids[:, 5:]
    labels[mask == 0] = -100
    loss_mask = torch.zeros_like(ids)
    loss_mask[:, 4:-1] = 1  # the logits that predict tokens 5 ... 11
    r, f = slice(0, n_retain), slice(n_retain, None)
    return UnlearningDataset(
        {"input_ids": ids[r], "attention_mask": mask[r], "labels": labels[r]},
        {"input_ids": ids[f], "attention_mask": mask[f], "loss_mask": loss_mask[f]},
    )


def _v2_unlearner(**kwargs):
    return ParameterUnlearner(
        tiny_qwen2(),
        default_lora_config(r=4, dropout=0.0),
        reference_mode="random",
        learning_rate=1e-2,
        device="cpu",
        seed=0,
        **kwargs,
    )


def _row(item, keys):
    return [item[k][None] for k in keys]


def test_chunked_sequence_losses_equal_the_full_logit_losses():
    unlearner = _v2_unlearner(micro_batch_size=1, loss_chunk=3)
    ds = _answer_dataset()
    retain, forget = ds[0], ds[5]
    with torch.no_grad():
        args = {k: retain[k][None] for k in ("input_ids", "attention_mask")}
        expected_ce = retain_loss(
            unlearner.student(**args).logits, retain["labels"][None]
        )
        args = {k: forget[k][None] for k in ("input_ids", "attention_mask")}
        expected_kl = forget_loss_kl(
            unlearner.student(**args).logits,
            unlearner.reference(**args).logits,
            2.0,
            attention_mask=forget["loss_mask"][None],
        )
        ce = unlearner._retain_sequence_loss(
            *_row(retain, ("input_ids", "attention_mask", "labels"))
        )
        kl, fell_back = unlearner._forget_sequence_loss(
            *_row(forget, ("input_ids", "attention_mask", "loss_mask"))
        )
    torch.testing.assert_close(ce, expected_ce)
    torch.testing.assert_close(kl, expected_kl)
    assert not fell_back


def _v2_batch():
    loader = create_dataloader(_answer_dataset(), batch_size=8, forget_per_batch=4)
    return next(iter(loader))


def test_chunk_size_does_not_change_the_gradients():
    batch = _v2_batch()
    grads = []
    for chunk in (2, 1024):
        unlearner = _v2_unlearner(micro_batch_size=1, loss_chunk=chunk)
        unlearner.train_step(batch)
        grads.append(
            {
                n: p.grad.clone()
                for n, p in unlearner.student.named_parameters()
                if p.grad is not None
            }
        )
    assert grads[0] and grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name])


def test_per_sequence_loss_averages_sequences_not_tokens():
    unlearner = _v2_unlearner(micro_batch_size=1)
    batch = _v2_batch()
    losses = unlearner.train_step(batch)
    keys = ("input_ids", "attention_mask", "labels")
    per_sequence = []
    with torch.no_grad():
        for row in range(8):
            if batch["is_forget"][row]:
                continue
            width = int(batch["attention_mask"][row].sum())
            args = [batch[k][row : row + 1, :width] for k in keys]
            per_sequence.append(unlearner._retain_sequence_loss(*args).item())
    assert losses["retain_ce"] == pytest.approx(
        sum(per_sequence) / len(per_sequence), rel=1e-4
    )
    assert losses["total"] == pytest.approx(
        losses["retain_ce"] + 1.5 * losses["forget"]
    )


def _dev_sets(ds):
    forget = {
        "input_ids": ds.forget_ids,
        "attention_mask": ds.forget_mask,
        "loss_mask": ds.forget_loss_mask,
    }
    return {"forget": forget, "dev": forget}


def test_dev_curve_and_adapters_saved_at_every_checkpoint(tmp_path):
    ds = _answer_dataset()
    loader = create_dataloader(ds, batch_size=8, forget_per_batch=4, num_batches=5)
    unlearner = _v2_unlearner(
        micro_batch_size=1, checkpoint_dir=tmp_path, checkpoint_every=2
    )
    unlearner.dev_sets = _dev_sets(ds)
    unlearner.unlearn(loader, epochs=1)
    curve = json.loads((tmp_path / "dev_curve.json").read_text())
    assert [p["update"] for p in curve] == [0, 2, 4, 5]  # start, checkpoints, end
    assert all(p["forget"] < 0 and p["forget"] == p["dev"] for p in curve)
    assert curve[-1]["forget"] < curve[0]["forget"]  # the forget KL works
    for update in (0, 2, 4, 5):
        assert (tmp_path / f"update_{update:04d}").is_dir()
    # A chosen update's adapters come back exactly
    final = _adapters(unlearner)
    unlearner.load_update(2)
    assert any(not torch.equal(final[n], p) for n, p in _adapters(unlearner).items())
    unlearner.load_update(5)
    for name, param in _adapters(unlearner).items():
        torch.testing.assert_close(param, final[name])


def test_fixed_updates_resume_mid_run(tmp_path):
    def loader():
        return create_dataloader(
            _answer_dataset(), batch_size=8, forget_per_batch=4, num_batches=6
        )

    reference = _v2_unlearner(micro_batch_size=1)
    reference.unlearn(loader(), epochs=1)
    crashed = _v2_unlearner(
        micro_batch_size=1, checkpoint_dir=tmp_path, checkpoint_every=2
    )
    _crash_after(crashed, 3)  # checkpoint after batch 2, crash in batch 4
    with pytest.raises(Crash):
        crashed.unlearn(loader(), epochs=1)
    resumed = _v2_unlearner(
        micro_batch_size=1, checkpoint_dir=tmp_path, checkpoint_every=2
    )
    calls = _count_steps(resumed)
    history = resumed.unlearn(loader(), epochs=1)
    assert len(calls) == 4 and len(history) == 6
    expected = _adapters(reference)
    for name, param in _adapters(resumed).items():
        torch.testing.assert_close(param, expected[name])


@pytest.mark.parametrize(
    "forget, dev, chosen, met",
    [
        # Forget drops 1.0 in total; 90% is first reached at update 120
        ([-1.0, -1.5, -1.95, -2.0], [-0.5, -0.51, -0.52, -0.6], 120, True),
        # At 120 dev perplexity is up ~8% (> 5%); at 180 only 2%
        ([-1.0, -1.5, -1.95, -2.0], [-0.5, -0.51, -0.58, -0.52], 180, True),
        # The dev condition is never met: largest forget drop - dev drop
        # (0.4, 0.45, 0.0 at updates 60, 120, 180)
        ([-1.0, -1.5, -1.95, -2.0], [-0.5, -0.6, -1.0, -1.5], 120, False),
    ],
)
def test_choose_update(forget, dev, chosen, met):
    curve = [
        {"update": u, "forget": f, "dev": d}
        for u, f, d in zip((0, 60, 120, 180), forget, dev, strict=True)
    ]
    choice = choose_update(curve)
    assert (choice["update"], choice["rule_met"]) == (chosen, met)
    assert len(choice["points"]) == 3


def test_choose_update_flags_no_forgetting():
    curve = [
        {"update": 0, "forget": -1.0, "dev": -0.5},
        {"update": 60, "forget": -0.9, "dev": -0.5},
    ]
    choice = choose_update(curve)
    assert not choice["rule_met"] and "never dropped" in choice["reason"]


def test_choose_update_names_both_conditions_when_the_rule_fails():
    # Update 60 keeps dev within x1.05 but has only half the forget drop;
    # update 120 has the whole drop but dev x1.11: neither has both
    curve = [
        {"update": 0, "forget": -0.30, "dev": -0.34},
        {"update": 60, "forget": -0.34, "dev": -0.375},
        {"update": 120, "forget": -0.39, "dev": -0.425},
    ]
    choice = choose_update(curve)
    assert not choice["rule_met"]
    assert "no update had both >= 90% of the forget drop" in choice["reason"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_per_sequence_step_on_the_gpu_reports_peak_memory():
    # The real check runs in the Kaggle smoke test (the longest pool
    # sequence on II-Medical-8B); here the chunked path runs on CUDA
    unlearner = ParameterUnlearner(
        tiny_qwen2(),
        default_lora_config(r=4, dropout=0.0),
        reference_mode="random",
        device="cuda",
        micro_batch_size=1,
        loss_chunk=4,
    )
    torch.cuda.reset_peak_memory_stats()
    losses = unlearner.train_step(_v2_batch())
    assert torch.cuda.max_memory_allocated() > 0
    assert all(torch.isfinite(torch.tensor(losses[k])) for k in ("retain_ce", "forget"))


def test_memory_test_runs_both_sequences_without_an_update():
    unlearner = _v2_unlearner(micro_batch_size=1)
    before = _adapters(unlearner)
    result = unlearner.memory_test(_answer_dataset())
    assert result["retain_tokens"] == 12 and result["forget_tokens"] == 12
    assert all(p.grad is None for p in unlearner.student.parameters())
    for name, param in _adapters(unlearner).items():
        assert torch.equal(param, before[name])  # no optimizer step


def test_log_line_averages_every_column_over_the_same_steps():
    # Run 2's log mixed a 10-step mean (Loss) with the last step's CE and
    # Forget, so Loss != CE + λ_F·Forget on the printed numbers
    steps = [
        {
            "total": ce + 1.5 * kl,
            "retain_ce": ce,
            "forget": kl,
            "lambda_f": 1.5,
            "entropy_fallback_used": fb,
        }
        for ce, kl, fb in ((1.0, 10.0, False), (0.5, 2.0, True))
    ]
    line = log_line(20, steps)
    assert "Step 20 (mean of last 2)" in line
    # mean CE 0.75, mean KL·T² 6.0, λ_F·Forget 9.0, Loss 9.75 = 0.75 + 9.0
    assert "Loss: 9.7500 | CE: 0.7500 | Forget (KL·T²): 6.0000" in line
    assert "λ_F·Forget: 9.0000 | Fallback: 1/2" in line


def test_answer_stats_measure_content_full_answers_and_the_box_letter():
    ds = _answer_dataset()
    content = torch.zeros_like(ds.forget_loss_mask)
    content[:, 8:10] = 1
    box = torch.zeros_like(ds.forget_loss_mask)
    box[:, 9] = 1
    letters = [int(t) for t in ds.forget_ids[:, 10]]  # the tokens after the box
    encoding = {
        "input_ids": ds.forget_ids,
        "attention_mask": ds.forget_mask,
        "loss_mask": content,
        "full_mask": ds.forget_loss_mask,
        "box_mask": box,
        "letter_ids": letters,
    }
    unlearner = _v2_unlearner(micro_batch_size=1)
    stats = unlearner.answer_stats(encoding)
    assert stats["ll"] < 0 and stats["ll_full"] < 0 and stats["ll"] != stats["ll_full"]
    assert 0 <= stats["letter_rate"] <= 1 and 0 < stats["letter_mass"] <= 1
    # Without the v3 masks: only "ll" (the v2 dev curve)
    plain = unlearner.answer_stats(
        {
            "input_ids": ds.forget_ids,
            "attention_mask": ds.forget_mask,
            "loss_mask": ds.forget_loss_mask,
        }
    )
    assert set(plain) == {"ll"} and plain["ll"] == pytest.approx(stats["ll_full"])


def _pilot_point(update, forget, dev, dev_full, letter_rate):
    return {
        "update": update,
        "forget": forget,
        "dev": dev,
        "dev_full": dev_full,
        "dev_letter_rate": letter_rate,
    }


@pytest.mark.parametrize(
    "point, decision, final_decision",
    [
        # forget drop 1.0 >= ln 2 and >= 2 x dev drop 0.3; dev full +3%;
        # letter rate down 2 points
        (_pilot_point(60, -1.1, -0.4, -0.33, 0.98), "pass", "pass"),
        # dev within limits, forget drop 0.5 < ln 2: extend once, then fail
        (_pilot_point(60, -0.6, -0.1, -0.30, 1.0), "unclear", "fail"),
        # dev drop 0.6 >= 0.5 x forget drop 1.0: not selective
        (_pilot_point(60, -1.1, -0.7, -0.30, 1.0), "fail", "fail"),
        # dev perplexity x1.11 on the full answers
        (_pilot_point(60, -1.1, -0.1, -0.40, 1.0), "fail", "fail"),
        # dev letter rate down 6 points
        (_pilot_point(60, -1.1, -0.1, -0.30, 0.94), "fail", "fail"),
    ],
)
def test_pilot_decision(point, decision, final_decision):
    start = _pilot_point(0, -0.1, -0.1, -0.30, 1.0)
    verdict = pilot_verdict([start, point])
    assert verdict["decision"] == decision
    assert verdict["passed"] is (decision == "pass")
    assert verdict["update"] == 60  # passing, else the last checkpoint
    assert pilot_verdict([start, point], final=True)["decision"] == final_decision


def test_pilot_passes_on_its_earliest_passing_checkpoint():
    start = _pilot_point(0, -0.1, -0.1, -0.30, 1.0)
    curve = [
        start,
        _pilot_point(10, -0.3, -0.1, -0.30, 1.0),
        _pilot_point(20, -1.0, -0.2, -0.31, 1.0),  # passes
        _pilot_point(30, -1.2, -1.0, -0.50, 0.8),  # fails later
    ]
    verdict = pilot_verdict(curve)
    assert (verdict["decision"], verdict["update"]) == ("pass", 20)


def test_a_finished_pilot_continues_to_the_full_length(tmp_path):
    # Pilot: 3 updates, finished. Full run, same settings: 6 updates, which
    # must continue at update 4 and end where a straight 6-update run ends
    def loader(n):
        return create_dataloader(
            _answer_dataset(), batch_size=8, forget_per_batch=4, num_batches=n
        )

    straight = _v2_unlearner(micro_batch_size=1)
    straight.unlearn(loader(6), epochs=1)
    pilot = _v2_unlearner(micro_batch_size=1, checkpoint_dir=tmp_path)
    assert len(pilot.unlearn(loader(3), epochs=1)) == 3
    full = _v2_unlearner(micro_batch_size=1, checkpoint_dir=tmp_path)
    calls = _count_steps(full)
    assert len(full.unlearn(loader(6), epochs=1)) == 6 and len(calls) == 3
    expected = _adapters(straight)
    for name, param in _adapters(full).items():
        torch.testing.assert_close(param, expected[name])
    # Run again: finished at this length, nothing more to train
    again = _v2_unlearner(micro_batch_size=1, checkpoint_dir=tmp_path)
    calls = _count_steps(again)
    again.unlearn(loader(6), epochs=1)
    assert calls == []


def test_answer_stats_letter_log_likelihood_is_the_box_letter_token():
    ds = _answer_dataset()
    box = torch.zeros_like(ds.forget_loss_mask)
    box[:, 9] = 1
    encoding = {
        "input_ids": ds.forget_ids,
        "attention_mask": ds.forget_mask,
        "loss_mask": box,  # the content = the letter only
        "box_mask": box,
        "letter_ids": [1, 2, 3, 4],
    }
    stats = _v2_unlearner(micro_batch_size=1).answer_stats(encoding)
    assert stats["letter_ll"] == pytest.approx(stats["ll"], abs=1e-4)


@pytest.mark.parametrize(
    "point, decision, final_decision",
    [
        # forget drop 0.2 < 0.35 = ln 2 / 2: dev drop 0.15 >= 0.5 x 0.2 does
        # not fail it (both too small to judge): unclear, then fail
        (_pilot_point(60, -0.3, -0.25, -0.30, 1.0), "unclear", "fail"),
        # ... but dev perplexity > +5% still fails it
        (_pilot_point(60, -0.3, -0.25, -0.40, 1.0), "fail", "fail"),
        # forget drop 0.4 >= 0.35: the ratio test applies (dev 0.25 >= 0.2)
        (_pilot_point(60, -0.5, -0.35, -0.30, 1.0), "fail", "fail"),
        # forget drop 0.4 >= 0.35, dev 0.1 < 0.2: within limits, below ln 2
        (_pilot_point(60, -0.5, -0.2, -0.30, 1.0), "unclear", "fail"),
    ],
)
def test_pilot_ratio_fail_test_starts_at_half_of_ln2(point, decision, final_decision):
    start = _pilot_point(0, -0.1, -0.1, -0.30, 1.0)
    assert pilot_verdict([start, point])["decision"] == decision
    assert pilot_verdict([start, point], final=True)["decision"] == final_decision
