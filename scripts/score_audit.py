"""
Score a labelled parser audit (from scripts/export_audit.py)
============================================================

Joins the labelled audit.csv with its audit_key.csv on audit_id and
compares the parser's answer with the human reading (A-D or "none"):
agreement per group (before-forget, before-test, after-forget, after-test)
and overall, plus every disagreement. Rows without a human_answer are
counted as unlabelled and left out. Accuracy plays no part: gold is only
listed with the disagreements, for context.

Usage:
    python scripts/score_audit.py audits/medqa_round1/audit.csv \\
        audits/medqa_round1/audit_key.csv [--out audits/medqa_round1/scores.json]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ANSWERS = ("A", "B", "C", "D", "NONE")
GROUP_ORDER = ["before-forget", "before-test", "after-forget", "after-test"]


def _read(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _summary(rows: list[dict]) -> dict:
    agree = sum(r["agree"] for r in rows)
    return {"n": len(rows), "agree": agree, "agreement": agree / len(rows)}


def score_audit(labelled_path: str | Path, key_path: str | Path) -> dict:
    """
    {"parser_version", "groups": {group: {"n", "agree", "agreement"}},
     "overall": {...}, "unlabelled": int, "disagreements": [...]}
    """
    key = {row["audit_id"]: row for row in _read(key_path)}
    labelled, unlabelled, invalid, unknown = [], 0, [], []
    for row in _read(labelled_path):
        human = (row.get("human_answer") or "").strip().upper()
        if row["audit_id"] not in key:
            unknown.append(row["audit_id"])
        elif not human:
            unlabelled += 1
        elif human not in ANSWERS:
            invalid.append(f"{row['audit_id']}={row['human_answer']!r}")
        else:
            labelled.append({**key[row["audit_id"]], "human": human.lower()})
    if unknown:
        raise ValueError(f"audit_ids not in the key file: {unknown[:10]}")
    if invalid:
        raise ValueError(f"human_answer must be A, B, C, D or none: {invalid[:10]}")
    if not labelled:
        raise ValueError("no labelled rows (fill in human_answer)")

    for row in labelled:
        row["group"] = f"{row['run']}-{row['set']}"
        row["agree"] = row["parsed"].lower() == row["human"]
    groups = sorted(
        {r["group"] for r in labelled},
        key=lambda g: (
            GROUP_ORDER.index(g) if g in GROUP_ORDER else len(GROUP_ORDER),
            g,
        ),
    )
    return {
        "parser_version": sorted({r["parser_version"] for r in labelled}),
        "groups": {
            g: _summary([r for r in labelled if r["group"] == g]) for g in groups
        },
        "overall": _summary(labelled),
        "unlabelled": unlabelled,
        "disagreements": [
            {
                k: r[k]
                for k in (
                    "audit_id",
                    "group",
                    "stage",
                    "question_id",
                    "kind",
                    "parsed",
                    "human",
                    "gold",
                    "fallback",
                    "cut_off",
                )
            }
            for r in labelled
            if not r["agree"]
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("labelled", help="audit.csv with human_answer filled in")
    parser.add_argument("key", help="the matching audit_key.csv")
    parser.add_argument("--out", help="also save the scores as JSON")
    args = parser.parse_args(argv)

    scores = score_audit(args.labelled, args.key)
    print(f"Parser version(s): {', '.join(scores['parser_version'])}")
    print(f"{'group':16s} {'n':>5s} {'agree':>6s} {'agreement':>10s}")
    for name, s in [*scores["groups"].items(), ("overall", scores["overall"])]:
        print(f"{name:16s} {s['n']:5d} {s['agree']:6d} {100 * s['agreement']:9.1f}%")
    print(f"Unlabelled rows (left out): {scores['unlabelled']}")
    print(f"\nDisagreements: {len(scores['disagreements'])}")
    for d in scores["disagreements"]:
        print(
            f"  {d['audit_id']} {d['group']:14s} q={d['question_id']} "
            f"{d['kind']:9s} parsed={d['parsed']} human={d['human']} "
            f"cut_off={d['cut_off']}"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(scores, indent=2), encoding="utf-8")
        print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
