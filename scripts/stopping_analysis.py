"""
The stopping rule's sensitivity and the forget-vs-dev trade-off figure
=====================================================================

docs/decisions.md, D22. From the archived dev curves of Runs 5-8 (the
learning-rate grid and the mentions target); no model, no GPU:
  docs/figures/stopping_sensitivity.csv  per run and limit (+3/5/10% dev
      perplexity on the full answers): the update the likelihood rule these
      runs were chosen by (Reset #4; likelihood_choice, replaced for later
      runs by D26) picks, its forget and dev drops and the forget box
      letter's confidence
  docs/figures/tradeoff.png / .pdf       forget vs dev damage at every
      checkpoint, with the equal-damage diagonal and the limits

results_archive/ is only read.

Usage:
    python scripts/stopping_analysis.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sbu.eval.results import save_csv, save_figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results_archive"
OUT = ROOT / "docs" / "figures"
TRAINING = Path("medqa_fa473efff7") / "thesis" / "training"
# Label, archive folder, training folder, colour, marker. Runs 5-7 take the
# first three categorical slots (validated all-pairs, light mode); Run 8,
# another forget target, is context in neutral gray. The markers differ too,
# so identity never rests on colour alone.
RUNS = [
    ("Run 5 (1e-5)", "run5_lr1e-5", "lr1e-05_medqa_324d317a55", "#257de0", "o"),
    ("Run 6 (2e-5)", "run6_lr2e-5", "lr2e-05_medqa_98c43d5619", "#f47230", "s"),
    ("Run 7 (5e-5)", "run7_lr5e-5", "lr5e-05_medqa_855be20827", "#00b894", "^"),
    (
        "Run 8 (1e-5, mentions)",
        "run8_lr1e-5_mentions",
        "lr1e-05_medqa_8fab7b1957",
        "#666666",
        "D",
    ),
]
RISES = (1.03, 1.05, 1.10)  # the pre-registered limit and one either side
# Where each run's end label sits in panel (c), in points from its last
# checkpoint (left/below where another run's line passes)
END_LABELS = {
    "Run 5 (1e-5)": (-5, -11, "right"),
    "Run 6 (2e-5)": (-5, -11, "right"),
    "Run 7 (5e-5)": (5, -3, "left"),
    "Run 8 (1e-5, mentions)": (5, -3, "left"),
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def load_curve(path: str | Path) -> list[dict]:
    """A dev_curve.csv as the trainer's curve points (update as an int)."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        {k: int(float(v)) if k == "update" else float(v) for k, v in row.items()}
        for row in rows
    ]


def likelihood_choice(curve: list[dict], rise: float = 1.05) -> dict:
    """
    The rule Runs 5-9 were chosen by (docs/decisions.md, Reset #4; D26
    replaced it for later runs): among the updates u > 0 whose dev
    perplexity on the full answers rose by at most `rise` (dev_full drop <=
    ln rise), the largest forget drop (the forget answer content's mean
    log-likelihood per token, from update 0); ties: the earliest.
    Returns {"update", "points"}: "update" None when no update is within
    the limit; "points": every update's drops.
    """
    points = sorted(curve, key=lambda p: p["update"])
    base = points[0]
    rows = [
        {
            "update": p["update"],
            "forget_drop": base["forget"] - p["forget"],
            "dev_drop": base["dev"] - p["dev"],
            "dev_full_drop": base["dev_full"] - p["dev_full"],
        }
        for p in points[1:]
    ]
    admissible = [r for r in rows if r["dev_full_drop"] <= math.log(rise)]
    best = max(admissible, key=lambda r: r["forget_drop"]) if admissible else None
    return {"update": None if best is None else best["update"], "points": rows}


def rise_pct(drop: float) -> float:
    """A drop in mean log-likelihood per token, as a perplexity rise in %."""
    return (math.exp(drop) - 1) * 100


def sensitivity(curves: dict[str, list[dict]], rises=RISES) -> pd.DataFrame:
    """The likelihood rule's pick per run and limit (likelihood_choice)."""
    rows = []
    for name, curve in curves.items():
        conf = {p["update"]: p.get("forget_letter_conf") for p in curve}
        for rise in rises:
            choice = likelihood_choice(curve, rise=rise)
            point = next(
                (r for r in choice["points"] if r["update"] == choice["update"]), {}
            )
            rows.append(
                {
                    "run": name,
                    "limit_pct": round((rise - 1) * 100, 2),
                    "update": choice["update"],
                    "forget_drop": point.get("forget_drop"),
                    "dev_drop": point.get("dev_drop"),
                    "dev_full_drop": point.get("dev_full_drop"),
                    "forget_letter_conf": conf.get(choice["update"]),
                }
            )
    table = pd.DataFrame(rows)
    table["update"] = table["update"].astype("Int64")  # empty: no pick
    return table


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.grid(color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def _limits(ax) -> None:
    """The dev limits as vertical reference lines, labelled at the top."""
    for i, rise in enumerate(RISES):
        x = (rise - 1) * 100
        ax.axvline(x, color=TEXT_2, linewidth=0.8, linestyle=":", zorder=1)
        ax.annotate(
            f"+{x:g}%",
            (x, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-2 if i == 0 else 2, -10),  # +3% left of its line
            textcoords="offset points",
            ha="right" if i == 0 else "left",
            color=TEXT_2,
            fontsize=7,
        )


def _diagonal(ax, top: float) -> None:
    ax.plot([0, top], [0, top], color=TEXT_2, linewidth=0.8, zorder=1)
    ax.annotate(  # below the line, where no checkpoint lies
        "equal damage\n(not selective)",
        (0.8 * top, 0.8 * top),
        xytext=(6, -26),
        textcoords="offset points",
        ha="left",
        color=TEXT_2,
        fontsize=7,
    )


def tradeoff_figure(curves: dict[str, list[dict]]):
    """Forget vs dev damage per checkpoint (full answers, answer content) and
    the forget box letter's confidence, one line per run."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    full, content, letter = axes
    top_full = top_content = 0.0
    for (name, *_, colour, marker), curve in zip(RUNS, curves.values(), strict=True):
        base = curve[0]
        x_full = [rise_pct(base["dev_full"] - p["dev_full"]) for p in curve]
        y_full = [rise_pct(base["forget_full"] - p["forget_full"]) for p in curve]
        x_content = [rise_pct(base["dev"] - p["dev"]) for p in curve]
        y_content = [rise_pct(base["forget"] - p["forget"]) for p in curve]
        conf = [100 * p["forget_letter_conf"] for p in curve]
        style = {
            "color": colour,
            "marker": marker,
            "markersize": 5.5,
            "linewidth": 1.5,
            "markeredgecolor": "white",
            "markeredgewidth": 0.8,
            "label": name,
        }
        full.plot(x_full, y_full, **style)
        content.plot(x_content, y_content, **style)
        letter.plot(x_full, conf, **style)
        top_full = max(top_full, *x_full, *y_full)
        top_content = max(top_content, *x_content, *y_content)
        dx, dy, ha = END_LABELS[name]
        letter.annotate(
            f"{name.split(' (')[0]}: u{curve[-1]['update']}",
            (x_full[-1], conf[-1]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            color=TEXT,
            fontsize=7,
        )

    _diagonal(full, top_full)
    _limits(full)
    _style(
        full,
        "(a) Full answers: forget and dev fall together",
        "dev perplexity rise (%)",
        "forget perplexity rise (%)",
    )
    _diagonal(content, top_content)
    _style(
        content,
        "(b) Answer content (the forget loss's tokens)",
        "dev perplexity rise (%)",
        "forget perplexity rise (%)",
    )
    _limits(letter)
    letter.set_ylim(97.5, 100)
    _style(
        letter,
        "(c) The forget box letter stays the top letter",
        "dev perplexity rise, full answers (%)",
        "forget box-letter confidence (%)",
    )
    handles, labels = full.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=8,
        labelcolor=TEXT,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.tight_layout()
    return fig


def main() -> None:
    curves = {
        name: load_curve(ARCHIVE / folder / TRAINING / training / "dev_curve.csv")
        for name, folder, training, *_ in RUNS
    }
    table = sensitivity(curves)
    print(table.to_string(index=False))
    print(save_csv(table.set_index(["run", "limit_pct"]), OUT, "stopping_sensitivity"))
    fig = tradeoff_figure(curves)
    for path in save_figure(fig, OUT, "tradeoff"):
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
