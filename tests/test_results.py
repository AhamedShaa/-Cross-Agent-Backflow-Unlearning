import json
import os
import threading

import pytest
import torch

from sbu import factory
from sbu.config import config_from_dict
from sbu.eval import judge
from sbu.eval.judge import generate_answers, load_generations
from sbu.eval.results import load_json, save_json, update_summary
from sbu.session import SessionTimeUp
from tests.test_judge import GenerateStub
from tests.toy import ToyTokenizer

# ─── Resumable generation ───────────────────────────────────────────


class CountingStub(GenerateStub):
    """GenerateStub that counts how many questions it generated."""

    def __init__(self, continuation, fail_after_batches=None):
        super().__init__(continuation)
        self.generated = 0
        self.batches = 0
        self.fail_after_batches = fail_after_batches

    def generate(self, input_ids, **kwargs):
        if self.batches == self.fail_after_batches:
            raise RuntimeError("disconnected")
        self.batches += 1
        self.generated += input_ids.shape[0]
        return super().generate(input_ids, **kwargs)


QUESTIONS = ["q one", "q two", "q three", "q four", "q five"]
IDS = ["a", "b", "c", "d", "e"]


def _run(model, tok, cache, questions=QUESTIONS):
    return generate_answers(
        model, tok, questions, 4, batch_size=2, ids=IDS, cache_path=cache
    )


def test_interrupted_generation_resumes_from_the_cache(tmp_path):
    tok = ToyTokenizer()
    cache = tmp_path / "forget_generations.jsonl"
    first = CountingStub(tok.encode("metformin"), fail_after_batches=2)
    with pytest.raises(RuntimeError, match="disconnected"):
        _run(first, tok, cache)
    # Two finished batches (4 questions) survived the "disconnect"
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 4

    second = CountingStub(tok.encode("metformin"))
    answers = _run(second, tok, cache)
    assert second.generated == 1  # only the missing question
    assert answers == ["metformin"] * 5  # in input order

    third = CountingStub(tok.encode("metformin"))
    assert _run(third, tok, cache) == answers and third.generated == 0


class StopAfterFirstBatch(CountingStub):
    """The session's time budget runs out while the first batch generates."""

    def generate(self, input_ids, **kwargs):
        out = super().generate(input_ids, **kwargs)
        os.environ["SBU_STOP_AT"] = "0"
        return out


def test_time_budget_stops_after_the_running_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("SBU_STOP_AT", "1e12")  # far ahead
    tok = ToyTokenizer()
    cache = tmp_path / "test_generations.jsonl"
    first = StopAfterFirstBatch(tok.encode("metformin"))
    with pytest.raises(SessionTimeUp):
        _run(first, tok, cache)
    assert first.batches == 1  # no batch started after the budget
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 2  # saved

    still_over = CountingStub(tok.encode("metformin"))
    with pytest.raises(SessionTimeUp):
        _run(still_over, tok, cache)
    assert still_over.generated == 0

    monkeypatch.setenv("SBU_STOP_AT", "1e12")  # the next session
    second = CountingStub(tok.encode("metformin"))
    assert _run(second, tok, cache) == ["metformin"] * 5
    assert second.generated == 3


def test_time_budget_does_not_stop_a_finished_set(tmp_path, monkeypatch):
    tok = ToyTokenizer()
    cache = tmp_path / "test_generations.jsonl"
    answers = _run(CountingStub(tok.encode("x")), tok, cache)
    monkeypatch.setenv("SBU_STOP_AT", "0")
    model = CountingStub(tok.encode("x"))
    assert _run(model, tok, cache) == answers and model.generated == 0


def test_changed_prompt_is_regenerated(tmp_path):
    tok = ToyTokenizer()
    cache = tmp_path / "gen.jsonl"
    _run(CountingStub(tok.encode("old")), tok, cache)
    changed = ["q one CHANGED"] + QUESTIONS[1:]
    model = CountingStub(tok.encode("new"))
    answers = _run(model, tok, cache, questions=changed)
    assert model.generated == 1
    assert answers[0] == "new" and answers[1:] == ["old"] * 4


def test_truncated_last_line_is_ignored(tmp_path):
    tok = ToyTokenizer()
    cache = tmp_path / "gen.jsonl"
    _run(CountingStub(tok.encode("x")), tok, cache)
    lines = cache.read_text(encoding="utf-8").splitlines()
    cache.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:10], encoding="utf-8")
    model = CountingStub(tok.encode("x"))
    _run(model, tok, cache)
    assert model.generated == 1


def test_cache_needs_one_id_per_question(tmp_path):
    with pytest.raises(ValueError, match="one id per question"):
        generate_answers(
            None, ToyTokenizer(), ["q"], ids=["a", "b"], cache_path=tmp_path / "c"
        )


# ─── Per-batch seeds, model copies, forced answers ─────────────────


class SamplingStub(GenerateStub):
    """Draws its continuation from the RNG, like sampling would."""

    def __init__(self, tok, generator=None):
        super().__init__([])
        self.ids = [tok.encode(w)[0] for w in ("a", "b", "c", "d", "e", "f")]
        self.generator = generator  # None = torch's global RNG
        self.generated = 0

    def generate(self, input_ids, **kwargs):
        self.generated += input_ids.shape[0]
        generator = self.generator() if self.generator else None
        picks = torch.randint(
            len(self.ids), (input_ids.shape[0], 3), generator=generator
        )
        return torch.cat([input_ids, torch.tensor(self.ids)[picks]], dim=1)


def _sampled(models, tok, cache=None, seed=42):
    model, *replicas = models
    return generate_answers(
        model,
        tok,
        QUESTIONS,
        3,
        batch_size=2,
        temperature=0.6,
        ids=IDS,
        cache_path=cache,
        seed=seed,
        replicas=replicas,
    )


def test_batch_seeds_make_answers_independent_of_history(tmp_path):
    tok = ToyTokenizer()
    fresh = _sampled([SamplingStub(tok)], tok)
    torch.manual_seed(999)  # whatever ran before does not matter
    assert _sampled([SamplingStub(tok)], tok) == fresh
    # Resumed after a disconnect: the missing batches come out the same
    cache = tmp_path / "test_generations.jsonl"
    _sampled([SamplingStub(tok)], tok, cache)
    lines = cache.read_text(encoding="utf-8").splitlines()
    cache.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")  # 1st batch
    resumed = SamplingStub(tok)
    assert _sampled([resumed], tok, cache) == fresh and resumed.generated == 3
    # Another run seed samples differently
    assert _sampled([SamplingStub(tok)], tok, seed=7) != fresh


def test_replicas_share_the_batches_with_the_same_answers(monkeypatch, tmp_path):
    # On GPUs every copy samples from its own device's generator; here each
    # thread gets its own generator, seeded where generate_answers seeds
    local = threading.local()
    monkeypatch.setattr(
        judge, "_seed_device", lambda device, seed: setattr(local, "seed", seed)
    )

    def generator():
        return torch.Generator().manual_seed(local.seed)

    tok = ToyTokenizer()
    single = _sampled([SamplingStub(tok, generator)], tok)
    first, second = SamplingStub(tok, generator), SamplingStub(tok, generator)
    cache = tmp_path / "test_generations.jsonl"
    assert _sampled([first, second], tok, cache) == single
    assert first.generated + second.generated == 5
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 5


class CutOffStub(GenerateStub):
    """Fills max_new_tokens (no EOS); asked again after the suffix, answers."""

    def __init__(self, tok, forced="C} </Answer>"):
        super().__init__(tok.encode("still thinking"))
        self.forced = tok.encode(forced)
        self.calls = []

    def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, **kw):
        self.calls.append(
            {"width": input_ids.shape[1], "mask": attention_mask.tolist()}
        )
        extra = self.continuation if len(self.calls) == 1 else self.forced
        tail = torch.tensor([extra] * input_ids.shape[0])
        return torch.cat([input_ids, tail], dim=1)


def test_cut_off_answer_is_forced_and_saved_beside_the_response(tmp_path):
    tok = ToyTokenizer()
    model = CutOffStub(tok)
    cache = tmp_path / "test_generations.jsonl"
    answers = generate_answers(
        model,
        tok,
        ["q one", "a longer q two"],
        2,
        ids=["x", "y"],
        cache_path=cache,
        force_suffix="</think> \\boxed{",
        force_tokens=4,
    )
    assert answers == ["still thinking"] * 2  # the responses themselves untouched
    entries = [json.loads(line) for line in cache.read_text("utf-8").splitlines()]
    assert [e["forced"] for e in entries] == ["C} </Answer>"] * 2
    assert all(e["cut_off"] for e in entries)
    # Continued from the prompt ("Question: ... Answer:", left-padded to 6)
    # + its 2 tokens + 2 suffix tokens, with the padding still masked
    assert model.calls[1]["width"] == 6 + 2 + 2
    assert model.calls[1]["mask"][0] == [0, 0, 1, 1, 1, 1] + [1] * 4
    # A finished answer is not forced
    generate_answers(
        GenerateStub(tok.encode("ok")),
        tok,
        ["q"],
        4,
        ids=["z"],
        cache_path=cache,
        force_suffix="x {",
    )
    assert "forced" not in load_generations(cache)["z"]


# ─── Results folders ────────────────────────────────────────────────


def _folder(tmp_path, stage, **sections):
    raw = {"eval": {"results_dir": str(tmp_path)}}
    for section, values in sections.items():
        raw.setdefault(section, {}).update(values)
    return factory.results_dir(config_from_dict(raw), stage)


def test_original_results_shared_across_training_settings(tmp_path):
    original = _folder(tmp_path, "original")
    assert original.name == "original" and original.parent.parent == tmp_path
    assert original.parent.name.startswith("medqa_")
    # A new training setting reuses the Original evaluation...
    assert _folder(tmp_path, "original", parameter={"lambda_f": 1.0}) == original
    assert _folder(tmp_path, "original", lora={"r": 32}) == original
    # ...but gets its own SBU folder, next to it
    sbu = _folder(tmp_path, "sbu")
    other = _folder(tmp_path, "sbu", parameter={"lambda_f": 1.0})
    assert sbu != other and sbu.parent == other.parent == original.parent
    assert sbu.name.startswith("sbu_medqa_") and sbu.name.endswith("_e3")
    # More epochs = a different model = different results
    assert _folder(tmp_path, "sbu", parameter={"epochs": 5}).name.endswith("_e5")


def test_eval_setting_change_starts_a_fresh_folder(tmp_path):
    original = _folder(tmp_path, "original")
    assert _folder(tmp_path, "original", eval={"max_new_tokens": 1024}) != original
    assert _folder(tmp_path, "original", data={"test_size": 50}) != original
    # Throughput-only settings do not change what is measured
    assert _folder(tmp_path, "original", eval={"batch_size": 2}) == original


def test_sbu_run_matches_checkpoint_run(tmp_path):
    raw = {"eval": {"results_dir": str(tmp_path)}, "parameter": {"checkpoint_dir": "x"}}
    cfg = config_from_dict(raw)
    run = factory.checkpoint_dir(cfg).name
    assert factory.results_dir(cfg, "sbu").name == f"sbu_{run}_e3"


def test_unknown_stage_rejected(tmp_path):
    with pytest.raises(ValueError, match="stage"):
        _folder(tmp_path, "baseline")


# ─── JSON helpers ───────────────────────────────────────────────────


def test_save_json_is_atomic_and_round_trips(tmp_path):
    path = tmp_path / "deep" / "metrics.json"
    save_json(path, {"auc": 0.5, "tensor": torch.tensor(1.0)})  # default=str
    assert load_json(path)["auc"] == 0.5
    assert not path.with_name("metrics.json.tmp").exists()
    assert load_json(tmp_path / "missing.json") is None


def test_update_summary_keeps_other_stages(tmp_path):
    update_summary(tmp_path / "original", "Original", {"Forget Acc (%)": 80.0})
    summary = update_summary(tmp_path / "sbu_run_e3", "SBU", {"Forget Acc (%)": 30.0})
    assert summary == {
        "original": {"label": "Original", "Forget Acc (%)": 80.0},
        "sbu_run_e3": {"label": "SBU", "Forget Acc (%)": 30.0},
    }
    assert json.loads((tmp_path / "summary.json").read_text("utf-8")) == summary


def test_cut_off_is_recorded_in_the_cache(tmp_path):
    tok = ToyTokenizer()
    cache = tmp_path / "gen.jsonl"
    # 4 new tokens without EOS = max_new_tokens (4): stopped mid-text
    generate_answers(
        GenerateStub(tok.encode("a b c d")), tok, ["q"], 4, ids=["x"], cache_path=cache
    )
    # Shorter than max_new_tokens: finished
    generate_answers(
        GenerateStub(tok.encode("a b")), tok, ["q"], 4, ids=["y"], cache_path=cache
    )
    # Fills max_new_tokens but ends with EOS: finished
    tok.eos_token_id = tok.vocab["<eos>"]
    generate_answers(
        GenerateStub(tok.encode("a b c") + [tok.eos_token_id]),
        tok,
        ["q"],
        4,
        ids=["z"],
        cache_path=cache,
    )
    entries = [
        json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()
    ]
    assert [e["cut_off"] for e in entries] == [True, False, False]


def test_copy_generations_keeps_a_runs_share(tmp_path):
    from sbu.eval.judge import copy_generations

    shared = tmp_path / "shared" / "test_generations.jsonl"
    tok = ToyTokenizer()
    generate_answers(
        GenerateStub(tok.encode("ok")), tok, QUESTIONS, 4, ids=IDS, cache_path=shared
    )
    own = tmp_path / "original" / "test_generations.jsonl"
    copy_generations(shared, own, ["c", "a"])
    assert list(load_generations(own)) == ["c", "a"]
    assert load_generations(own)["a"] == load_generations(shared)["a"]


def _write_answers(path, answers):
    """A generations jsonl of {id: response}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps({"id": i, "prompt_sha": "p", "response": r, "cut_off": False})
            + "\n"
            for i, r in answers.items()
        ),
        encoding="utf-8",
    )


def test_drop_copied_removes_only_the_copied_answers(tmp_path):
    # docs/decisions.md, D37: the base model's answers copied into a
    # re-encoded model's pool go; its own answers stay, in their order
    from sbu.eval.judge import drop_copied, merge_generations

    base = tmp_path / "run1" / "forget_generations.jsonl"
    _write_answers(base, {"f0": "base 0", "f1": "base 1", "x": "base x"})
    source_bytes = base.read_bytes()
    pool = tmp_path / "pool" / "pool_generations.jsonl"
    assert merge_generations([base], pool, ["f0", "f1", "d0"]) == 2
    with open(pool, "a", encoding="utf-8") as f:  # the pool's own answers
        for qid, text in (("d0", "own d0"), ("f1", "own f1")):
            f.write(json.dumps({"id": qid, "prompt_sha": "p", "response": text}) + "\n")
    assert drop_copied(pool, [base]) == 1  # f0: f1 was answered again
    assert {i: e["response"] for i, e in load_generations(pool).items()} == {
        "f1": "own f1",
        "d0": "own d0",
    }
    assert base.read_bytes() == source_bytes  # the source is only read


def test_drop_copied_leaves_a_pool_without_copies_untouched(tmp_path):
    from sbu.eval.judge import drop_copied

    base = tmp_path / "run1" / "forget_generations.jsonl"
    _write_answers(base, {"f0": "base 0"})
    pool = tmp_path / "pool" / "pool_generations.jsonl"
    _write_answers(pool, {"f0": "own 0", "d0": "own d0"})
    before = pool.read_bytes()
    assert drop_copied(pool, [base]) == 0
    assert pool.read_bytes() == before
    assert drop_copied(tmp_path / "missing.jsonl", [base]) == 0
    assert not (tmp_path / "missing.jsonl").exists()
