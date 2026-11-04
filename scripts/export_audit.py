"""
Blind audit of the MCQ answer parser
====================================

The parser must extract the model's FINAL answer, right or wrong. It is
judged only against a human reading of the raw response, never against
accuracy. This script exports cases for that reading:

  - every fallback case (answer phrase, no \\boxed{}), every forced case
    (cut-off response answered after FORCE_SUFFIX; shown with the forced
    continuation) and every no-answer case (nothing parsed: did the parser
    miss an answer?)
  - a seeded random sample of boxed cases
  - from each group: before (Original) / after (SBU) x forget / test

Responses are re-parsed with the CURRENT parser (sbu.eval.mcq). Rows are
shuffled and get a random audit_id. Two files are written:

  audit.csv      audit_id, question (with options), response, human_answer
                 (empty: fill in A, B, C, D or none). Nothing else: no gold,
                 no parsed answer, no before/after.
  audit_key.csv  audit_id -> run, stage, set, question id, gold, parsed
                 answer, kind, fallback, cut-off, parser version. Keep it
                 closed while labelling.

Score the labelled file with scripts/score_audit.py. For a fresh sample
after a parser fix, pass the earlier key files with --exclude.

Usage:
    python scripts/export_audit.py \\
        --before <results>/medqa_<hash>/original \\
        --after  <results>/medqa_<hash>/sbu_<run>_e3 \\
        --out audits/medqa_round1 [--boxed-per-group 10] [--seed 0] \\
        [--sets forget test] [--exclude audits/medqa_round0/audit_key.csv]
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sbu.eval.mcq import (  # noqa: E402
    FORCE_SUFFIX,
    PARSER_VERSION,
    load_saved_set,
    score_mcq,
)

VISIBLE_COLUMNS = ["audit_id", "question", "response", "human_answer"]
KEY_COLUMNS = [
    "audit_id",
    "run",
    "stage",
    "set",
    "question_id",
    "gold",
    "parsed",
    "kind",
    "fallback",
    "cut_off",
    "parser_version",
]


def stage_name(stage_dir: Path) -> str:
    """<dataset>_<eval hash>/<stage>: identifies a stage across exports."""
    return f"{stage_dir.parent.name}/{stage_dir.name}"


def read_key(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _kind(prediction: dict) -> str:
    if prediction["pred"] is None:
        return "no_answer"
    if prediction.get("forced"):
        return "forced"
    return "fallback" if prediction["fallback"] else "boxed"


def select_cases(
    stages: dict[str, Path],
    sets: list[str],
    boxed_per_group: int,
    seed: int,
    exclude: set[tuple[str, str, str]] = frozenset(),
) -> list[dict]:
    """
    stages: {"before": stage dir, "after": stage dir}. All fallback and
    no-answer cases plus up to boxed_per_group seeded boxed cases per
    (run, set); cases in exclude ((stage, set, question id)) are skipped.
    """
    rng = random.Random(seed)
    cases = []
    for run, stage_dir in stages.items():
        stage_dir = Path(stage_dir)
        for split in sets:
            items, responses = load_saved_set(stage_dir, split)
            if not items:
                raise FileNotFoundError(f"{stage_dir}: no saved MCQ set '{split}'")
            no_prompt = [item["id"] for item in items if not item["prompt"]]
            if no_prompt:
                raise ValueError(
                    f"{stage_dir} '{split}': no question text saved for "
                    f"{no_prompt[:3]} (evaluated before prompts were stored); "
                    "re-run its evaluation"
                )
            group = []
            predictions = score_mcq(items, responses)["predictions"]
            for item, p in zip(items, predictions, strict=True):
                if (stage_name(stage_dir), split, str(p["id"])) in exclude:
                    continue
                if p["forced"]:  # the reader sees what the letter came from
                    forced = FORCE_SUFFIX + item["forced"]
                    p = {**p, "response": p["response"] + forced}
                group.append({**p, "run": run, "stage": stage_dir, "set": split})
            boxed = [c for c in group if _kind(c) == "boxed"]
            cases += [c for c in group if _kind(c) != "boxed"]
            cases += rng.sample(boxed, min(boxed_per_group, len(boxed)))
    rng.shuffle(cases)
    return cases


def write_audit(cases: list[dict], out_dir: str | Path, seed: int) -> tuple[Path, Path]:
    """audit.csv (visible) and audit_key.csv (hidden) in a NEW folder."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(
            f"{out_dir} exists: choose a new folder (labels are kept)"
        )
    out_dir.mkdir(parents=True)
    rng = random.Random(f"audit-ids-{seed}")
    ids: set[str] = set()
    visible, key = [], []
    for case in cases:
        audit_id = f"{rng.getrandbits(32):08x}"
        while audit_id in ids:
            audit_id = f"{rng.getrandbits(32):08x}"
        ids.add(audit_id)
        visible.append(
            {
                "audit_id": audit_id,
                "question": case["prompt"],
                "response": case["response"],
                "human_answer": "",
            }
        )
        key.append(
            {
                "audit_id": audit_id,
                "run": case["run"],
                "stage": stage_name(case["stage"]),
                "set": case["set"],
                "question_id": case["id"],
                "gold": case["gold"],
                "parsed": case["pred"] or "none",
                "kind": _kind(case),
                "fallback": case["fallback"],
                "cut_off": case["cut_off"],
                "parser_version": PARSER_VERSION,
            }
        )
    paths = out_dir / "audit.csv", out_dir / "audit_key.csv"
    for path, rows, columns in zip(
        paths, (visible, key), (VISIBLE_COLUMNS, KEY_COLUMNS), strict=True
    ):
        # utf-8-sig: Excel opens it with the right encoding
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--before", required=True, help="Original stage folder")
    parser.add_argument("--after", required=True, help="SBU stage folder")
    parser.add_argument("--out", required=True, help="new folder for the audit")
    parser.add_argument("--boxed-per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sets", nargs="+", default=["forget", "test"])
    parser.add_argument("--exclude", nargs="*", default=[], help="earlier key files")
    args = parser.parse_args(argv)

    exclude = {
        (row["stage"], row["set"], row["question_id"])
        for path in args.exclude
        for row in read_key(path)
    }
    cases = select_cases(
        {"before": Path(args.before), "after": Path(args.after)},
        args.sets,
        args.boxed_per_group,
        args.seed,
        exclude,
    )
    visible, key = write_audit(cases, args.out, args.seed)
    print(f"{len(cases)} cases (parser v{PARSER_VERSION}, {len(exclude)} excluded)")
    print(f"Label:    {visible}  (human_answer: A, B, C, D or none)")
    print(f"Key:      {key}  (keep closed while labelling)")
    print(f"Score:    python scripts/score_audit.py {visible} {key}")


if __name__ == "__main__":
    main()
