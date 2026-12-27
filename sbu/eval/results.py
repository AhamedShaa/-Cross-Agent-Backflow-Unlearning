"""
Evaluation results on disk
==========================

Small helpers for the per-stage results folders that
sbu.factory.results_dir lays out, and for the thesis figures and tables
(sbu.factory.thesis_dir). Writes are atomic (temporary file, then rename),
so a disconnect mid-write never leaves a corrupt file behind.

    <dataset>_<eval hash>/
        summary.json            one row per stage, written after each stage
        original/ ...           metrics.json, mia.json, meta.json, *_generations.jsonl
        sbu_<run id>_e<N>/ ...  the same plus training.json, memory.json
        thesis/ ...             figures (PNG + PDF) and tables (CSV)
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path


def save_json(path: str | Path, obj) -> None:
    """Write obj as JSON, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path: str | Path):
    """The parsed file, or None if it does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_csv(table, folder: str | Path, name: str) -> Path:
    """Write a pandas DataFrame to <folder>/<name>.csv, atomically."""
    path = Path(folder) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    table.to_csv(tmp)
    os.replace(tmp, path)
    return path


def save_html(body: str, folder: str | Path, name: str, title: str) -> Path:
    """Write <folder>/<name>.html (a whole page around body), atomically."""
    path = Path(folder) / f"{name}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        f'<!DOCTYPE html>\n<html><head><meta charset="utf-8"><title>'
        f"{html.escape(title)}</title></head>\n<body>\n{body}\n</body></html>\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def save_figure(fig, folder: str | Path, name: str) -> list[Path]:
    """Write a matplotlib figure as <name>.png (300 dpi) and <name>.pdf
    (vector, for the thesis)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix, options in ((".png", {"dpi": 300}), (".pdf", {})):
        path = folder / f"{name}{suffix}"
        tmp = path.with_name(f"{name}.tmp{suffix}")
        fig.savefig(tmp, bbox_inches="tight", **options)
        os.replace(tmp, path)
        paths.append(path)
    return paths


def update_summary(stage_dir: str | Path, label: str, row: dict) -> dict:
    """
    Add or replace this stage's row in <stage_dir>/../summary.json and
    return the whole summary {stage folder: {"label": ..., **row}}.
    """
    stage_dir = Path(stage_dir)
    path = stage_dir.parent / "summary.json"
    summary = load_json(path) or {}
    summary[stage_dir.name] = {"label": label, **row}
    save_json(path, summary)
    return summary
