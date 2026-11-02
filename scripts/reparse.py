"""
Re-score saved evaluations with the current answer parser
=========================================================

After a parser change (and a PARSER_VERSION bump in sbu/eval/mcq.py),
re-applies the parser to the raw responses saved in *_generations.jsonl
and recomputes accuracy and strict accuracy (plus no-answer, fallback and
cut-off counts) for every MCQ set (forget, test, gen). No model, no GPU.

Original files are never written. New files, tagged with the version:
  <stage>/metrics_parser_v<V>.json   per stage: the re-scored MCQ sets
  <root>/reparse_parser_v<V>.json    old vs new per stage and set

Usage:
    python scripts/reparse.py <results root, a dataset folder or a stage folder>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sbu.eval.mcq import PARSER_VERSION, load_saved_set, score_mcq  # noqa: E402
from sbu.eval.results import load_json, save_json  # noqa: E402


def reparse(root: str | Path) -> list[dict]:
    """Re-score every stage under root; returns the old-vs-new rows."""
    root = Path(root)
    rows = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        stage_dir = metrics_path.parent
        old = load_json(metrics_path)
        new = {}
        for split in old:
            items, responses = load_saved_set(stage_dir, split)
            if not items:  # not an MCQ set (MedReason's judged forget set)
                continue
            result = score_mcq(items, responses)
            old_preds = {p["id"]: p.get("pred") for p in old[split]["predictions"]}
            rows.append(
                {
                    "stage": (
                        str(stage_dir.relative_to(root)) if stage_dir != root else "."
                    ),
                    "set": split,
                    "n": result["n"],
                    "old_parser": old[split].get("parser_version", "unversioned"),
                    "old_acc": old[split]["accuracy"],
                    "new_acc": result["accuracy"],
                    "old_strict_acc": old[split].get("strict_accuracy"),
                    "new_strict_acc": result["strict_accuracy"],
                    "changed_answers": sum(
                        old_preds.get(p["id"]) != p["pred"]
                        for p in result["predictions"]
                    ),
                }
            )
            for p in result["predictions"]:
                del p["response"]  # the full texts stay in *_generations.jsonl
            new[split] = result
        if new:
            save_json(stage_dir / f"metrics_parser_v{PARSER_VERSION}.json", new)
    save_json(
        root / f"reparse_parser_v{PARSER_VERSION}.json",
        {"parser_version": PARSER_VERSION, "rows": rows},
    )
    return rows


def _pct(value) -> str:
    return "   n/a" if value is None else f"{100 * value:5.1f}%"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="results root, dataset folder or stage folder")
    args = parser.parse_args(argv)

    rows = reparse(args.root)
    print(f"Parser v{PARSER_VERSION}: {len(rows)} set(s) re-scored")
    print(
        f"{'stage':50s} {'set':7s} {'acc old -> new':>17s} {'strict old -> new':>19s} changed"
    )
    for r in rows:
        print(
            f"{r['stage'][-50:]:50s} {r['set']:7s} {_pct(r['old_acc'])} -> "
            f"{_pct(r['new_acc'])}  {_pct(r['old_strict_acc'])} -> "
            f"{_pct(r['new_strict_acc'])} {r['changed_answers']:5d}"
        )
    print(
        f"Saved: metrics_parser_v{PARSER_VERSION}.json per stage, "
        f"{Path(args.root) / f'reparse_parser_v{PARSER_VERSION}.json'}"
    )


if __name__ == "__main__":
    main()
