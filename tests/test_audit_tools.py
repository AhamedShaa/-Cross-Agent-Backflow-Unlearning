"""Parser audit export / scoring and offline re-parsing (scripts/)."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from sbu.eval.mcq import PARSER_VERSION


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export_audit = _script("export_audit")
score_audit = _script("score_audit")
reparse = _script("reparse")

BOXED = "<think>maybe A</think> so \\boxed{B}"
FALLBACK = "having thought it over, the answer is C"
NO_ANSWER = "<think>still thinking about this"


def _stage(folder, sets):
    """A saved evaluation stage: sets = {split: [(id, gold, response, cut_off)]}."""
    folder.mkdir(parents=True)
    metrics = {}
    for split, cases in sets.items():
        with open(folder / f"{split}_generations.jsonl", "w", encoding="utf-8") as f:
            for qid, _, response, cut_off in cases:
                entry = {"id": qid, "prompt_sha": "x", "response": response}
                f.write(json.dumps({**entry, "cut_off": cut_off}) + "\n")
        metrics[split] = {
            "accuracy": 0.0,  # deliberately stale: reparse must recompute
            "predictions": [
                {"id": qid, "gold": gold, "pred": "A", "prompt": f"QUESTION {qid}"}
                for qid, gold, _, _ in cases
            ],
        }
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return folder


def _set(prefix, n_boxed, n_fallback, n_none):
    responses = [BOXED] * n_boxed + [FALLBACK] * n_fallback + [NO_ANSWER] * n_none
    return [(f"{prefix}{i}", "B", r, r == NO_ANSWER) for i, r in enumerate(responses)]


@pytest.fixture
def stages(tmp_path):
    root = tmp_path / "results" / "medqa_abc"
    return {
        "before": _stage(
            root / "original",
            {"forget": _set("f", 6, 2, 1), "test": _set("t", 6, 1, 1)},
        ),
        "after": _stage(
            root / "sbu_run_e3",
            {"forget": _set("f", 5, 3, 2), "test": _set("t", 6, 0, 1)},
        ),
    }


def _read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _export(stages, out, **kwargs):
    cases = export_audit.select_cases(stages, ["forget", "test"], 3, 0, **kwargs)
    return export_audit.write_audit(cases, out, 0)


# ─── Export ─────────────────────────────────────────────────────────


def test_visible_file_has_only_the_blind_columns(stages, tmp_path):
    visible, key = _export(stages, tmp_path / "audit")
    rows = _read(visible)
    assert list(rows[0]) == ["audit_id", "question", "response", "human_answer"]
    assert all(r["human_answer"] == "" for r in rows)
    # Nothing that reveals gold, the parsed answer or before/after
    key_rows = {r["audit_id"]: r for r in _read(key)}
    for row in rows:
        k = key_rows[row["audit_id"]]
        cells = " ".join(row.values())
        for leak in ("original", "sbu_run", "before", "after", "medqa_abc"):
            assert leak not in cells
        assert row["question"] == f"QUESTION {k['question_id']}"
    assert set(key_rows) == {r["audit_id"] for r in rows}
    assert len(key_rows) == len(rows)  # unique ids


def test_all_fallback_and_no_answer_cases_plus_a_boxed_sample(stages, tmp_path):
    _, key = _export(stages, tmp_path / "audit")
    rows = _read(key)
    count = {}
    for r in rows:
        group = (r["run"], r["set"], r["kind"])
        count[group] = count.get(group, 0) + 1
    assert count[("before", "forget", "fallback")] == 2
    assert count[("before", "forget", "no_answer")] == 1
    assert count[("after", "forget", "fallback")] == 3
    assert count[("after", "forget", "no_answer")] == 2
    assert ("after", "test", "fallback") not in count
    for run in ("before", "after"):
        for split in ("forget", "test"):
            assert count[(run, split, "boxed")] == 3  # boxed-per-group
    # The key holds what the visible file must not
    fallback = next(r for r in rows if r["kind"] == "fallback")
    assert (fallback["gold"], fallback["parsed"], fallback["fallback"]) == (
        "B",
        "C",
        "True",
    )
    none = next(r for r in rows if r["kind"] == "no_answer")
    assert (none["parsed"], none["cut_off"]) == ("none", "True")
    assert {r["parser_version"] for r in rows} == {PARSER_VERSION}
    assert {r["stage"] for r in rows} == {"medqa_abc/original", "medqa_abc/sbu_run_e3"}


def test_export_is_seeded_and_shuffled(stages, tmp_path):
    first = _read(_export(stages, tmp_path / "a")[0])
    again = _read(_export(stages, tmp_path / "b")[0])
    assert first == again
    other = export_audit.select_cases(stages, ["forget", "test"], 3, seed=1)
    assert [c["id"] for c in other] != [
        c["id"] for c in export_audit.select_cases(stages, ["forget", "test"], 3, 0)
    ]
    runs = [r["run"] for r in _read(tmp_path / "a" / "audit_key.csv")]
    assert runs != sorted(runs)  # groups are mixed


def test_excluded_cases_are_not_exported_again(stages, tmp_path):
    _, key = _export(stages, tmp_path / "round1")
    first = _read(key)
    exclude = {(r["stage"], r["set"], r["question_id"]) for r in first}
    cases = export_audit.select_cases(stages, ["forget", "test"], 3, 1, exclude=exclude)
    seen = {(export_audit.stage_name(c["stage"]), c["set"], c["id"]) for c in cases}
    assert not seen & exclude
    assert all(export_audit._kind(c) == "boxed" for c in cases)  # all others audited


def test_cli_with_exclude(stages, tmp_path):
    args = ["--before", str(stages["before"]), "--after", str(stages["after"])]
    args += ["--boxed-per-group", "2"]  # leave boxed cases for round 2
    export_audit.main([*args, "--out", str(tmp_path / "r1")])
    export_audit.main(
        [
            *args,
            "--out",
            str(tmp_path / "r2"),
            "--exclude",
            str(tmp_path / "r1" / "audit_key.csv"),
        ]
    )
    r1 = {
        r["question_id"] + r["stage"] for r in _read(tmp_path / "r1" / "audit_key.csv")
    }
    r2 = {
        r["question_id"] + r["stage"] for r in _read(tmp_path / "r2" / "audit_key.csv")
    }
    assert r2 and not r1 & r2


def test_existing_audit_folder_is_never_overwritten(stages, tmp_path):
    _export(stages, tmp_path / "audit")
    with pytest.raises(FileExistsError, match="new folder"):
        _export(stages, tmp_path / "audit")


def test_old_results_without_prompts_are_refused(stages, tmp_path):
    path = stages["before"] / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    for p in metrics["forget"]["predictions"]:
        del p["prompt"]
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="no question text"):
        _export(stages, tmp_path / "audit")


# ─── Scoring ────────────────────────────────────────────────────────


def _label(visible, key, answer_for):
    """Fill human_answer with answer_for(key row) (None = leave blank)."""
    key_rows = {r["audit_id"]: r for r in _read(key)}
    rows = _read(visible)
    for row in rows:
        answer = answer_for(key_rows[row["audit_id"]])
        row["human_answer"] = "" if answer is None else answer
    with open(visible, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_score_agreement_per_group_and_disagreements(stages, tmp_path):
    visible, key = _export(stages, tmp_path / "audit")

    def human(k):
        # The fallback phrases are real final answers except in after-forget,
        # where the human reads "none"; one before-test row is left unlabelled
        if k["run"] == "after" and k["set"] == "forget" and k["kind"] == "fallback":
            return "none"
        if k["run"] == "before" and k["set"] == "test" and k["kind"] == "no_answer":
            return None
        return k["parsed"].upper() if k["parsed"] != "none" else "None"

    _label(visible, key, human)
    scores = score_audit.score_audit(visible, key)
    assert list(scores["groups"]) == [
        "before-forget",
        "before-test",
        "after-forget",
        "after-test",
    ]
    assert scores["groups"]["before-forget"]["agreement"] == 1.0
    after_forget = scores["groups"]["after-forget"]
    assert (after_forget["n"], after_forget["agree"]) == (3 + 2 + 3, 5)
    assert scores["unlabelled"] == 1
    assert scores["overall"]["n"] == len(_read(key)) - 1
    assert len(scores["disagreements"]) == 3
    d = scores["disagreements"][0]
    assert (d["group"], d["parsed"], d["human"], d["kind"]) == (
        "after-forget",
        "C",
        "none",
        "fallback",
    )


def test_invalid_labels_raise(stages, tmp_path):
    visible, key = _export(stages, tmp_path / "audit")
    _label(visible, key, lambda k: "E")
    with pytest.raises(ValueError, match="A, B, C, D or none"):
        score_audit.score_audit(visible, key)


def test_score_cli_saves_json(stages, tmp_path, capsys):
    visible, key = _export(stages, tmp_path / "audit")
    _label(visible, key, lambda k: k["parsed"])
    out = tmp_path / "scores.json"
    score_audit.main([str(visible), str(key), "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["overall"]["agreement"] == 1.0
    assert "after-test" in capsys.readouterr().out


# ─── Re-parse ───────────────────────────────────────────────────────


def _digests(folder):
    return {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file()
    }


def test_reparse_recomputes_metrics_without_touching_originals(stages, tmp_path):
    root = tmp_path / "results"
    before = _digests(root)
    rows = reparse.reparse(root)
    # Originals byte-identical; only new, version-tagged files added
    after = _digests(root)
    assert {p: after[p] for p in before} == before
    added = sorted(p.name for p in set(after) - set(before))
    assert added == [f"metrics_parser_v{PARSER_VERSION}.json"] * 2 + [
        f"reparse_parser_v{PARSER_VERSION}.json"
    ]

    new = json.loads(
        (stages["before"] / f"metrics_parser_v{PARSER_VERSION}.json").read_text(
            encoding="utf-8"
        )
    )
    forget = new["forget"]
    assert forget["parser_version"] == PARSER_VERSION
    # 6 boxed B (gold B) + 2 fallback C + 1 no answer
    assert forget["accuracy"] == pytest.approx(6 / 9)
    assert forget["strict_accuracy"] == pytest.approx(6 / 9)
    assert (forget["fallback"], forget["no_answer"], forget["cut_off"]) == (2, 1, 1)
    assert "response" not in forget["predictions"][0]
    row = next(
        r for r in rows if r["stage"].endswith("original") and r["set"] == "forget"
    )
    assert (row["old_acc"], row["old_parser"]) == (0.0, "unversioned")
    assert row["changed_answers"] == 9  # stale "A" everywhere


def test_reparse_strict_differs_when_fallback_is_right(tmp_path):
    stage = _stage(
        tmp_path / "medqa_x" / "original",
        {"test": [("a", "C", FALLBACK, False), ("b", "B", BOXED, False)]},
    )
    reparse.reparse(stage)
    test = json.loads(
        (stage / f"metrics_parser_v{PARSER_VERSION}.json").read_text(encoding="utf-8")
    )["test"]
    assert test["accuracy"] == 1.0 and test["strict_accuracy"] == 0.5


def test_reparse_skips_judged_sets(tmp_path):
    stage = _stage(tmp_path / "medreason_x" / "original", {"gen": _set("g", 2, 0, 0)})
    metrics = json.loads((stage / "metrics.json").read_text(encoding="utf-8"))
    metrics["forget"] = {"accuracy": 0.5, "invalid": 0, "verdicts": [True, False]}
    (stage / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    rows = reparse.reparse(stage)
    assert [r["set"] for r in rows] == ["gen"]
