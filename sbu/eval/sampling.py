"""
Sampling checks
===============

Every split is a seeded simple random sample (docs/decisions.md, D2). These
checks show whether the samples are representative, so the notebook can
display them and the thesis can cite them (D9):

- letter_shares / compare_letters: the answer-letter mix of two sets
  (χ² test of independence on the 2 x k table of counts);
- compare_lengths: question length in characters (two-sample
  Kolmogorov-Smirnov test);
- order_check: whether a file's order is random (Spearman ρ of question
  length against position; χ² of the letter mix across blocks);
- overlap: shared ids and shared question texts (dev and test unseen).

check_splits runs every check of the design on the splits. A p-value of
0.05 or more means no evidence of a difference at the 5% level, not proof
that the sets are equal. The checks are descriptive: about a dozen tests,
with no multiple-testing correction, so one p < 0.05 can occur by chance.
"""

from __future__ import annotations

from collections import Counter

from scipy.stats import chi2_contingency, ks_2samp, spearmanr

ALPHA = 0.05


def letter_counts(records: list[dict]) -> dict[str, int]:
    """Records per answer letter (records without answer_idx are skipped)."""
    counts = Counter(r["answer_idx"] for r in records if r.get("answer_idx"))
    return dict(sorted(counts.items()))


def letter_shares(groups: dict[str, list[dict]]) -> list[dict]:
    """One row per set: its size and the share of each answer letter."""
    letters = sorted({k for records in groups.values() for k in letter_counts(records)})
    rows = []
    for name, records in groups.items():
        counts = letter_counts(records)
        total = sum(counts.values())
        row = {"set": name, "n": len(records)}
        for letter in letters:
            row[letter] = counts.get(letter, 0) / total if total else None
        rows.append(row)
    return rows


def compare_letters(a: list[dict], b: list[dict]) -> dict:
    """χ² test of independence between answer letter and set (a vs b):
    {"statistic", "dof", "p"}; None values when either set has no letters."""
    ca, cb = letter_counts(a), letter_counts(b)
    letters = sorted(set(ca) | set(cb))
    if not ca or not cb or len(letters) < 2:
        return {"statistic": None, "dof": 0, "p": None}
    result = chi2_contingency([[c.get(k, 0) for k in letters] for c in (ca, cb)])
    return {
        "statistic": float(result.statistic),
        "dof": int(result.dof),
        "p": float(result.pvalue),
    }


def question_lengths(records: list[dict]) -> list[int]:
    """Question length in characters."""
    return [len(r["question"]) for r in records]


def compare_lengths(a: list[dict], b: list[dict]) -> dict:
    """Two-sample KS test on question length: {"statistic", "p"}."""
    if not a or not b:
        return {"statistic": None, "p": None}
    result = ks_2samp(question_lengths(a), question_lengths(b))
    return {"statistic": float(result.statistic), "p": float(result.pvalue)}


def order_check(records: list[dict], block: int = 2000) -> dict:
    """
    Is the file order random? Spearman ρ of question length against
    position ("rho", "p"), and the letter mix per block of `block` records
    ("blocks": rows with each letter's share) with a χ² test of letter vs
    block ("blocks_statistic", "blocks_p").
    """
    rho = spearmanr(range(len(records)), question_lengths(records))
    parts = [records[i : i + block] for i in range(0, len(records), block)]
    blocks = []
    for i, part in enumerate(parts):
        counts = letter_counts(part)
        total = sum(counts.values()) or 1
        blocks.append(
            {
                "records": f"{i * block}-{i * block + len(part) - 1}",
                "n": len(part),
                **{k: v / total for k, v in counts.items()},
            }
        )
    letters = sorted({k for part in parts for k in letter_counts(part)})
    blocks_statistic = blocks_p = None
    if len(parts) > 1 and len(letters) > 1:
        table = [[letter_counts(part).get(k, 0) for k in letters] for part in parts]
        result = chi2_contingency(table)
        blocks_statistic, blocks_p = float(result.statistic), float(result.pvalue)
    return {
        "rho": float(rho.statistic),
        "p": float(rho.pvalue),
        "blocks": blocks,
        "blocks_statistic": blocks_statistic,
        "blocks_p": blocks_p,
    }


def overlap(a: list[dict], b: list[dict]) -> dict:
    """Records of a that are also in b: by id, and by question text."""
    ids = {r["id"] for r in b}
    questions = {r["question"].strip() for r in b}
    return {
        "ids": sum(r["id"] in ids for r in a),
        "questions": sum(r["question"].strip() in questions for r in a),
    }


def _without(records: list[dict], *others: list[dict]) -> list[dict]:
    drop = {r["id"] for group in others for r in group}
    return [r for r in records if r["id"] not in drop]


def _verdict(p: float | None) -> str:
    if p is None:
        return "not applicable"
    if p >= ALPHA:
        return "no evidence of a difference"
    return "differs (p < 0.05)"


def check_splits(train: list[dict], splits, block: int = 2000) -> list[dict]:
    """
    Every check of the sampling design (docs/decisions.md, D2, D3, D7) as
    rows {"check", "a", "b", "test", "statistic", "p", "verdict"}:
    - the pool vs the rest of train, and the train file order;
    - forget vs the rest of the pool; retain vs the rest of the pool
      outside forget (what it was drawn from);
    - dev and test: no overlap with train or with each other, and dev vs
      test (both held-out, the same distribution).
    `splits` is a factory.Splits.
    """
    pool = splits.memory_pool
    comparisons = [
        ("pool vs rest of train", "pool", "rest of train", pool, _without(train, pool)),
        (
            "forget vs rest of pool",
            "forget",
            "rest of pool",
            splits.forget,
            _without(pool, splits.forget),
        ),
        (
            "retain vs rest of pool",
            "retain",
            "pool - forget - retain",
            splits.retain,
            _without(pool, splits.forget, splits.retain),
        ),
    ]
    if splits.dev and splits.test:
        comparisons.append(("dev vs test", "dev", "test", splits.dev, splits.test))
    rows = []
    for check, name_a, name_b, a, b in comparisons:
        for test, result in (
            ("answer letters, χ²", compare_letters(a, b)),
            ("question length, KS", compare_lengths(a, b)),
        ):
            rows.append(
                {
                    "check": check,
                    "a": f"{name_a} ({len(a)})",
                    "b": f"{name_b} ({len(b)})",
                    "test": test,
                    "statistic": result["statistic"],
                    "p": result["p"],
                    "verdict": _verdict(result["p"]),
                }
            )
    order = order_check(train, block)
    for test, statistic, p in (
        ("question length vs position, Spearman ρ", order["rho"], order["p"]),
        ("letter mix across blocks, χ²", order["blocks_statistic"], order["blocks_p"]),
    ):
        rows.append(
            {
                "check": "train file order is random",
                "a": f"train ({len(train)})",
                "b": f"blocks of {block}",
                "test": test,
                "statistic": statistic,
                "p": p,
                "verdict": _verdict(p),
            }
        )
    held_out = [("dev", splits.dev), ("test", splits.test)]
    pairs = [(n, s, "train", train) for n, s in held_out if s]
    if splits.dev and splits.test:
        pairs.append(("dev", splits.dev, "test", splits.test))
    for name_a, a, name_b, b in pairs:
        shared = overlap(a, b)
        rows.append(
            {
                "check": f"{name_a} unseen (no overlap with {name_b})",
                "a": f"{name_a} ({len(a)})",
                "b": f"{name_b} ({len(b)})",
                "test": "shared ids / shared question texts",
                "statistic": f"{shared['ids']} / {shared['questions']}",
                "p": None,
                "verdict": (
                    "no overlap"
                    if shared["ids"] == shared["questions"] == 0
                    else "OVERLAP"
                ),
            }
        )
    return rows
