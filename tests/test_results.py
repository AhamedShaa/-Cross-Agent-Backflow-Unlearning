import json

import pytest
import torch

from sbu import factory
from sbu.config import config_from_dict
from sbu.eval.judge import generate_answers
from sbu.eval.results import load_json, save_json, update_summary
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
