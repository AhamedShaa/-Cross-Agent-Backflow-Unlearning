"""
Paired significance test for before/after accuracy (docs/decisions.md, D20).

The Original and the unlearned model answer the same questions, so a
change in accuracy is tested on the questions whose correctness changed:
McNemar's test (McNemar, 1947; Dietterich, 1998), in its exact form, a
binomial test of the right-to-wrong count out of all changed questions.
Holm's procedure (Holm, 1979) corrects a seed's tests over its splits.
"""

from scipy.stats import binomtest


def paired_test(before: list[dict], after: list[dict]) -> dict:
    """
    McNemar's exact test on two `predictions` lists of `score_mcq` (each
    item has "id" and "correct"), paired by id.

    Returns {"n", "b", "c", "p"}: n paired questions, b right before and
    wrong after, c wrong before and right after, and the exact two-sided
    p-value (1.0 when no answer changed).
    """
    first = {p["id"]: bool(p["correct"]) for p in before}
    second = {p["id"]: bool(p["correct"]) for p in after}
    if len(first) != len(before) or len(second) != len(after):
        raise ValueError("duplicate question ids in the predictions")
    if first.keys() != second.keys():
        raise ValueError(
            f"the two prediction lists cover different questions "
            f"({len(first.keys() - second.keys())} only before, "
            f"{len(second.keys() - first.keys())} only after)"
        )
    b = sum(first[i] and not second[i] for i in first)
    c = sum(second[i] and not first[i] for i in first)
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"n": len(first), "b": b, "c": c, "p": float(p)}


def holm(pvalues: list[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def paired_tests(
    before: dict, after: dict, splits: tuple[str, ...] = ("forget", "test", "gen")
) -> list[dict]:
    """
    One seed's tests: `paired_test` per split of two `metrics.json` (the
    Original's and the unlearned model's), for the splits both have with
    predictions, plus "p_holm" (Holm over those splits).
    """
    rows = [
        {
            "split": split,
            **paired_test(before[split]["predictions"], after[split]["predictions"]),
        }
        for split in splits
        if (before.get(split) or {}).get("predictions")
        and (after.get(split) or {}).get("predictions")
    ]
    for row, adjusted in zip(rows, holm([row["p"] for row in rows]), strict=True):
        row["p_holm"] = adjusted
    return rows
