import json
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from transformers import Qwen2Config, Qwen2ForCausalLM

from sbu.parameter.data import UnlearningDataset, create_dataloader, split_batch
from sbu.parameter.lora_utils import default_lora_config
from sbu.parameter.losses import (
    combined_loss,
    forget_loss_entropy,
    forget_loss_kl,
    retain_loss,
)
from sbu.parameter.trainer import (
    NanGuardFired,
    ParameterUnlearner,
    choose_update,
    log_line,
    should_halt,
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
    # 1e-5: the low end of the tuning grid (docs/decisions.md, Reset #3)
    assert _unlearner().optimizer.param_groups[0]["lr"] == 1e-5
    assert _unlearner(learning_rate=2e-5).optimizer.param_groups[0]["lr"] == 2e-5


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
        kl, guard_used, fired, checked = unlearner._forget_sequence_loss(
            *_row(forget, ("input_ids", "attention_mask", "loss_mask"))
        )
    torch.testing.assert_close(ce, expected_ce)
    torch.testing.assert_close(kl, expected_kl)
    assert not guard_used and (fired, checked) == (0, 0)


LETTERS = [1, 2, 3, 4]  # toy token ids of the options A-D


@pytest.mark.parametrize("threshold, fires", [(0.0, True), (1.0, False)])
def test_chunked_forget_loss_with_the_fallback_equals_combined_loss(threshold, fires):
    # Threshold 0: the top option (>= 0.25) always exceeds it, the fallback
    # fires; threshold 1: never exceeded (strict >), the KL stays
    unlearner = _v2_unlearner(
        micro_batch_size=1,
        loss_chunk=3,
        letter_ids=LETTERS,
        fallback_threshold=threshold,
    )
    forget = _answer_dataset()[5]
    box = torch.zeros_like(forget["loss_mask"])
    box[9] = 1  # a position inside the loss mask (4 ... 10)
    with torch.no_grad():
        args = {k: forget[k][None] for k in ("input_ids", "attention_mask")}
        _, info = combined_loss(
            None,
            None,
            unlearner.student(**args).logits,
            unlearner.reference(**args).logits,
            temperature=2.0,
            forget_attention_mask=forget["loss_mask"][None],
            forget_box_mask=box[None],
            letter_ids=LETTERS,
            fallback_threshold=threshold,
        )
        loss, guard_used, fired, checked = unlearner._forget_sequence_loss(
            *_row(forget, ("input_ids", "attention_mask", "loss_mask")), box[None]
        )
    assert loss.item() == pytest.approx(info["forget"], rel=1e-5)
    assert (fired, checked) == (int(fires), 1)
    assert (info["fallback_fired"], info["fallback_checked"]) == (int(fires), 1)
    assert not guard_used


def _box_only(item, position=9):
    """item with answer content = the box letter only (Run 4: 28 of 100)."""
    only = torch.zeros_like(item["loss_mask"])
    only[position] = 1
    return {**item, "loss_mask": only}, only


def test_a_box_only_answer_whose_box_fires_gets_only_the_option_entropy():
    # docs/decisions.md, D12 (Run 4's bug): with the box as the only content
    # token and the fallback firing there, no KL position is left. That
    # group adds 0 (it was a mean over nothing: NaN, and the NaN guard fired)
    unlearner = _v2_unlearner(
        micro_batch_size=1, loss_chunk=3, letter_ids=LETTERS, fallback_threshold=0.0
    )
    forget, box = _box_only(_answer_dataset()[5])
    with torch.no_grad():
        args = {k: forget[k][None] for k in ("input_ids", "attention_mask")}
        logits = unlearner.student(**args).logits
        expected = forget_loss_entropy(logits[:, 9:10, LETTERS])
        _, info = combined_loss(
            None,
            None,
            logits,
            unlearner.reference(**args).logits,
            temperature=2.0,
            forget_attention_mask=box[None],
            forget_box_mask=box[None],
            letter_ids=LETTERS,
            fallback_threshold=0.0,
        )
        loss, guard_used, fired, checked = unlearner._forget_sequence_loss(
            *_row(forget, ("input_ids", "attention_mask", "loss_mask")), box[None]
        )
    assert torch.isfinite(loss) and not guard_used
    assert (fired, checked) == (1, 1)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    assert loss.item() == pytest.approx(info["forget"], rel=1e-5)


def test_box_only_forget_rows_train_without_the_nan_guard():
    ds = _answer_dataset()
    ds.forget_loss_mask = torch.zeros_like(ds.forget_loss_mask)
    ds.forget_loss_mask[:, 9] = 1
    ds.forget_box_mask = ds.forget_loss_mask.clone()
    batch = next(iter(create_dataloader(ds, batch_size=8, forget_per_batch=4)))
    unlearner = _v2_unlearner(
        micro_batch_size=1, letter_ids=LETTERS, fallback_threshold=0
    )
    losses = unlearner.train_step(batch)
    assert (losses["fallback_fired"], losses["fallback_checked"]) == (4, 4)
    assert losses["nan_guard_used"] is False
    assert all(
        torch.isfinite(p.grad).all()
        for p in unlearner.student.parameters()
        if p.grad is not None
    )


def test_a_nan_guard_firing_stops_the_run_at_the_next_dev_check(tmp_path):
    # docs/decisions.md, D14: the checkpoint and the dev curve are saved
    # first; a resumed run with a guarded update stops too
    def loader():
        return create_dataloader(
            _answer_dataset(), batch_size=8, forget_per_batch=4, num_batches=6
        )

    def unlearner():
        u = _v2_unlearner(
            micro_batch_size=1, checkpoint_dir=tmp_path, checkpoint_every=2
        )
        u.dev_sets = _dev_sets(_answer_dataset())
        u.answer_stats = _fake_answer_stats([-1.0])
        return u

    first = unlearner()
    step, calls = first.train_step, []

    def guarded_at_update_3(batch):
        losses = step(batch)
        calls.append(1)
        return {**losses, "nan_guard_used": len(calls) == 3}

    first.train_step = guarded_at_update_3
    with pytest.raises(NanGuardFired, match=r"1 update\(s\) \(\[3\]\)"):
        first.unlearn(loader(), epochs=1)
    curve = json.loads((tmp_path / "dev_curve.json").read_text())
    assert [p["update"] for p in curve] == [0, 2, 4]  # saved up to the check
    assert (tmp_path / "last").exists()
    with pytest.raises(NanGuardFired):
        unlearner().unlearn(loader(), epochs=1)


def test_train_step_logs_the_fallback_per_batch():
    ds = _answer_dataset()
    ds.forget_box_mask = torch.zeros_like(ds.forget_loss_mask)
    ds.forget_box_mask[:, 9] = 1
    loader = create_dataloader(ds, batch_size=8, forget_per_batch=4)
    batch = next(iter(loader))
    always = _v2_unlearner(micro_batch_size=1, letter_ids=LETTERS, fallback_threshold=0)
    losses = always.train_step(batch)
    assert (losses["fallback_fired"], losses["fallback_checked"]) == (4, 4)
    assert losses["nan_guard_used"] is False
    # The whole-batch path counts the same positions
    whole = _v2_unlearner(letter_ids=LETTERS, fallback_threshold=0)
    losses = whole.train_step(batch)
    assert (losses["fallback_fired"], losses["fallback_checked"]) == (4, 4)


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


def test_the_dev_curve_records_letters_and_words_apart():
    # docs/decisions.md, D18: measured from the same pass, not decided on
    ds = _answer_dataset()
    letter = torch.zeros_like(ds.forget_loss_mask)
    letter[:, 9] = 1
    word = torch.zeros_like(ds.forget_loss_mask)
    word[:, 6:8] = 1
    enc = {
        "input_ids": ds.forget_ids,
        "attention_mask": ds.forget_mask,
        "loss_mask": letter | word,
        "letter_mask": letter,
        "word_mask": word,
    }
    unlearner = _v2_unlearner(micro_batch_size=1)
    unlearner.dev_sets = {"forget": enc, "dev": enc}
    unlearner._dev_check(0)
    point = unlearner.dev_curve[0]
    for name in ("forget", "dev"):
        assert {name, f"{name}_letters", f"{name}_words"} <= set(point)
        assert point[f"{name}_letters"] != point[f"{name}_words"]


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


def _curve(forget, dev_full, updates=None, dev=None):
    """Dev-curve points from log-likelihoods (update 0 first)."""
    updates = updates or [10 * i for i in range(len(forget))]
    dev = dev or dev_full
    return [
        {"update": u, "forget": f, "dev": d, "dev_full": df}
        for u, f, d, df in zip(updates, forget, dev, dev_full, strict=True)
    ]


@pytest.mark.parametrize(
    "forget, dev_full, chosen, met",
    [
        # Dev within +5% everywhere: the largest forget drop (update 30)
        ([-1.0, -1.5, -1.9, -2.0], [-0.5, -0.51, -0.52, -0.53], 30, True),
        # Update 30 has dev perplexity x1.08 (> 5%): the best of the rest
        ([-1.0, -1.5, -1.9, -2.0], [-0.5, -0.51, -0.52, -0.58], 20, True),
        # Equal forget drops: the earliest
        ([-1.0, -1.5, -1.5, -1.2], [-0.5, -0.5, -0.5, -0.5], 10, True),
        # No checkpoint keeps dev within +5%: nothing to evaluate
        ([-1.0, -1.5, -1.9, -2.0], [-0.5, -0.6, -0.7, -0.8], None, False),
    ],
)
def test_choose_update(forget, dev_full, chosen, met):
    choice = choose_update(_curve(forget, dev_full))
    assert (choice["update"], choice["rule_met"]) == (chosen, met)
    assert len(choice["points"]) == 3


def test_choose_update_selects_on_the_full_answers_not_the_content():
    # The dev content drops 0.2 (x1.22) but the full answers only 0.01
    curve = _curve([-1.0, -2.0], [-0.5, -0.51], dev=[-0.3, -0.5])
    assert choose_update(curve)["update"] == 10


def test_choose_update_flags_no_forgetting():
    choice = choose_update(_curve([-1.0, -0.9], [-0.5, -0.5]))
    assert choice["update"] == 10 and not choice["rule_met"]
    assert "never dropped" in choice["reason"]


def test_choose_update_needs_update_0_and_dev_full():
    with pytest.raises(ValueError, match="update 0"):
        choose_update(_curve([-1.0, -2.0], [-0.5, -0.5], updates=[10, 20]))
    with pytest.raises(ValueError, match="dev_full"):
        choose_update([{"update": 0, "forget": -1.0}, {"update": 10, "forget": -2.0}])


# ln 1.05 = 0.0488: the dev limit; ln 1.02 = 0.0198: the plateau's epsilon
@pytest.mark.parametrize(
    "dev_full, halt",
    [
        ([-1.0, -1.06, -1.06], "over-damage"),  # 2 checks in a row over the limit
        ([-1.0, -1.01, -1.06], None),  # only the last one
        ([-1.0, -1.06, -1.01, -1.06], None),  # not consecutive
        ([-1.0, -1.04, -1.04], None),  # within the limit (x1.04)
    ],
)
def test_overdamage_halt(dev_full, halt):
    forget = [-1.0 - 0.1 * i for i in range(len(dev_full))]
    curve = _curve(forget, dev_full)
    assert should_halt(curve, overdamage_patience=2) == halt
    assert should_halt(curve) is None  # patience 0: off


def _plateau(forget_drops, dev_full_last=-1.0):
    forget = [-1.0 - d for d in forget_drops]
    dev_full = [-1.0] * (len(forget) - 1) + [dev_full_last]
    return _curve(forget, dev_full)


@pytest.mark.parametrize(
    "drops, dev_full_last, halt",
    [
        # Best of the last 5 (0.31) beats the best before (0.30) by 0.01
        ([0, 0.1, 0.2, 0.3, 0.305, 0.31, 0.31, 0.31, 0.31], -1.0, "plateau"),
        # ... by 0.03 >= ln 1.02: still progressing
        ([0, 0.1, 0.2, 0.3, 0.305, 0.31, 0.31, 0.31, 0.33], -1.0, None),
        # Flat, but the forget drop never reached ln 1.05: not engaged
        ([0, 0.01, 0.02, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03], -1.0, None),
        # A plateau, but dev is over its limit at the latest check
        ([0, 0.1, 0.2, 0.3, 0.305, 0.31, 0.31, 0.31, 0.31], -1.06, None),
        # Too few checks for a window of 5 plus one before it
        ([0, 0.3, 0.3, 0.3, 0.3], -1.0, None),
    ],
)
def test_plateau_halt(drops, dev_full_last, halt):
    curve = _plateau(drops, dev_full_last)
    assert should_halt(curve, plateau_patience=5) == halt


def test_plateau_epsilon_is_a_strict_bound():
    # Improvement exactly 0.25 (binary-exact): not below epsilon 0.25
    curve = _plateau([0, 0.5, 0.75])
    assert should_halt(curve, plateau_patience=1, plateau_epsilon=0.25) is None
    assert should_halt(curve, plateau_patience=1, plateau_epsilon=0.2501) == "plateau"


def _fake_answer_stats(dev_full_per_check, forget_per_check=None):
    """answer_stats for the dev curve, two sets per check (forget, then dev):
    dev_full as given per check; the forget log-likelihood as given (default
    a constant -1.0)."""
    calls = []

    def stats(encoding):
        check = min(len(calls) // 2, len(dev_full_per_check) - 1)
        is_forget = len(calls) % 2 == 0
        calls.append(1)
        ll = forget_per_check[check] if forget_per_check and is_forget else -1.0
        return {"ll": ll, "ll_full": dev_full_per_check[check]}

    return stats


def test_only_the_adapters_the_rule_could_pick_are_kept(tmp_path):
    # docs/decisions.md, D10: after each dev check only the best admissible
    # update so far and the latest one keep their adapters (Kaggle's output
    # disk is 20 GB; ~175 MB per copy on II-Medical-8B)
    def loader():
        return create_dataloader(
            _answer_dataset(), batch_size=8, forget_per_batch=4, num_batches=6
        )

    # forget drops 0, .2, .5, .4, .9, 1.0, .6; dev_full drops 0, .01, .02,
    # .02, .10 (over ln 1.05 = .049: never admissible), .03, .03
    forget = [-1.0, -1.2, -1.5, -1.4, -1.9, -2.0, -1.6]
    dev_full = [-1.0, -1.01, -1.02, -1.02, -1.10, -1.03, -1.03]

    def unlearner():
        u = _v2_unlearner(
            micro_batch_size=1, checkpoint_dir=tmp_path, checkpoint_every=1
        )
        u.dev_sets = _dev_sets(_answer_dataset())
        u.answer_stats = _fake_answer_stats(dev_full, forget)
        return u

    first = unlearner()
    kept = []
    prune = first._prune_updates

    def recording():
        prune()
        kept.append(
            sorted(int(f.name.split("_")[1]) for f in tmp_path.glob("update_*"))
        )

    first._prune_updates = recording
    first.unlearn(loader(), epochs=1)
    # Best so far: 1, 2, 2, 2 (4 is over the dev limit), 5, 5; plus the latest
    assert kept == [[0], [1], [2], [2, 3], [2, 4], [5], [5, 6]]
    # A finished run's re-run picks the kept best and can load it; the
    # latest (the smoke test's fallback) is there too
    again = unlearner()
    again.unlearn(loader(), epochs=1)
    assert choose_update(again.dev_curve)["update"] == 5
    again.load_update(5)
    again.load_update(6)


def test_a_halted_run_stops_and_is_never_trained_further(tmp_path, monkeypatch):
    def loader():
        return create_dataloader(
            _answer_dataset(), batch_size=8, forget_per_batch=4, num_batches=6
        )

    def unlearner():
        u = _v2_unlearner(
            micro_batch_size=1,
            checkpoint_dir=tmp_path,
            checkpoint_every=1,
            overdamage_patience=2,
        )
        u.dev_sets = _dev_sets(_answer_dataset())
        u.answer_stats = _fake_answer_stats([-1.0, -1.1, -1.2, -1.3])
        return u

    first = unlearner()
    history = first.unlearn(loader(), epochs=1)
    # dev perplexity > +5% at updates 1 and 2: halted at 2 of 6
    assert len(history) == 2
    assert (first.halted_at, first.halt_reason) == (2, "over-damage")
    again = unlearner()
    calls = _count_steps(again)
    assert len(again.unlearn(loader(), epochs=1)) == 2 and calls == []
    assert (again.halted_at, again.halt_reason) == (2, "over-damage")
    assert [p["update"] for p in again.dev_curve] == [0, 1, 2]


def test_a_finished_runs_rerun_loads_its_dev_curve(tmp_path):
    def loader():
        return create_dataloader(
            _answer_dataset(), batch_size=8, forget_per_batch=4, num_batches=3
        )

    ds = _answer_dataset()
    first = _v2_unlearner(
        micro_batch_size=1, checkpoint_dir=tmp_path, checkpoint_every=1
    )
    first.dev_sets = _dev_sets(ds)
    first.unlearn(loader(), epochs=1)
    again = _v2_unlearner(
        micro_batch_size=1, checkpoint_dir=tmp_path, checkpoint_every=1
    )
    again.dev_sets = _dev_sets(ds)
    calls = _count_steps(again)
    again.unlearn(loader(), epochs=1)
    # Nothing trained, but the curve is there for choose_update
    assert calls == [] and again.dev_curve == first.dev_curve
    assert [p["update"] for p in again.dev_curve] == [0, 1, 2, 3]
    assert again.halted_at is None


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
            "fallback_fired": fired,
            "fallback_checked": 2,
            "nan_guard_used": guard,
        }
        for ce, kl, fired, guard in ((1.0, 10.0, 1, False), (0.5, 2.0, 0, True))
    ]
    line = log_line(20, steps)
    assert "Step 20 (mean of last 2)" in line
    # mean CE 0.75, mean KL·T² 6.0, λ_F·Forget 9.0, Loss 9.75 = 0.75 + 9.0
    assert "Loss: 9.7500 | CE: 0.7500 | Forget loss: 6.0000" in line
    assert "λ_F·Forget: 9.0000 | Fallback fired: 1/4 (25%) | NaN guard: 1/2" in line


def test_answer_stats_measure_content_full_answers_and_the_box_letter():
    ds = _answer_dataset()
    content = torch.zeros_like(ds.forget_loss_mask)
    content[:, 8:10] = 1
    box = torch.zeros_like(ds.forget_loss_mask)
    box[:, 9] = 1
    letters = [int(t) for t in ds.forget_ids[:, 10]]  # the tokens after the box
    word = torch.zeros_like(ds.forget_loss_mask)
    word[:, 8] = 1
    encoding = {
        "input_ids": ds.forget_ids,
        "attention_mask": ds.forget_mask,
        "loss_mask": content,
        "full_mask": ds.forget_loss_mask,
        "box_mask": box,
        "letter_mask": box,  # the content split: a letter at 9, a word at 8
        "word_mask": word,
        "letter_ids": letters,
    }
    unlearner = _v2_unlearner(micro_batch_size=1)
    stats = unlearner.answer_stats(encoding)
    assert stats["ll"] < 0 and stats["ll_full"] < 0 and stats["ll"] != stats["ll_full"]
    # Letters and words apart (D18): one position each per answer, so the
    # content mean is their average
    assert stats["ll_letters"] != stats["ll_words"]
    assert stats["ll"] == pytest.approx((stats["ll_letters"] + stats["ll_words"]) / 2)
    # No word in any answer: no "ll_words" (not 0, which would read as certainty)
    no_words = unlearner.answer_stats({**encoding, "word_mask": torch.zeros_like(word)})
    assert "ll_words" not in no_words and "ll_letters" in no_words
    assert 0 <= stats["letter_rate"] <= 1 and 0 < stats["letter_mass"] <= 1
    # The top option probability over the letters, what the fallback checks
    assert 1 / len(set(letters)) <= stats["letter_conf"] <= 1
    # Without the v3 masks: only "ll" (the v2 dev curve)
    plain = unlearner.answer_stats(
        {
            "input_ids": ds.forget_ids,
            "attention_mask": ds.forget_mask,
            "loss_mask": ds.forget_loss_mask,
        }
    )
    assert set(plain) == {"ll"} and plain["ll"] == pytest.approx(stats["ll_full"])


def test_a_shorter_finished_run_continues_to_the_full_length(tmp_path):
    # A run of 3 updates, finished. The same settings with 6 updates must
    # continue at update 4 and end where a straight 6-update run ends
    def loader(n):
        return create_dataloader(
            _answer_dataset(), batch_size=8, forget_per_batch=4, num_batches=n
        )

    straight = _v2_unlearner(micro_batch_size=1)
    straight.unlearn(loader(6), epochs=1)
    short = _v2_unlearner(micro_batch_size=1, checkpoint_dir=tmp_path)
    assert len(short.unlearn(loader(3), epochs=1)) == 3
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
