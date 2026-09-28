"""
Download and normalise the datasets used in the SBU paper.

Three datasets (schemas verified against the Hugging Face dataset viewer):
  1. MedQA     openlifescienceai/medqa     splits: train, test, dev
               fields nested under "data": Question, Options{A..D},
               "Correct Option" (letter), "Correct Answer" (text)
  2. MedMCQA   openlifescienceai/medmcqa   splits: train, validation
               question, opa..opd, cop (0-3). The test split is unlabelled
               (cop = -1), so validation is the labelled held-out split.
  3. MedReason UCSC-VLAA/MedReason         split: train only
               question, answer, reasoning, options (string), dataset_name

MCQ datasets are written in one normalised schema:
  {"id", "question", "options": {"A".."D"}, "answer_idx": "A".."D", "answer"}
MedReason records:
  {"id", "question", "answer", "options", "dataset_name"}

Usage:
    python scripts/download_data.py                 # all datasets
    python scripts/download_data.py medqa medmcqa   # a subset
"""

import json
import sys
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).parent.parent / "data"
LETTERS = ("A", "B", "C", "D")


def normalise_medqa(item: dict) -> dict | None:
    data = item["data"]
    options = data["Options"]
    if set(options) != set(LETTERS) or data["Correct Option"] not in LETTERS:
        return None
    return {
        "id": item["id"],
        "question": data["Question"],
        "options": {k: options[k] for k in LETTERS},
        "answer_idx": data["Correct Option"],
        "answer": data["Correct Answer"],
    }


def normalise_medmcqa(item: dict) -> dict | None:
    cop = item["cop"]
    if cop not in (0, 1, 2, 3):  # test split: cop = -1 (no label)
        return None
    options = {
        letter: item[key]
        for letter, key in zip(LETTERS, ("opa", "opb", "opc", "opd"), strict=True)
    }
    answer_idx = LETTERS[cop]
    return {
        "id": item["id"],
        "question": item["question"],
        "options": options,
        "answer_idx": answer_idx,
        "answer": options[answer_idx],
    }


def normalise_medreason(item: dict, index: int) -> dict | None:
    if not item.get("question") or not item.get("answer"):
        return None
    return {
        "id": f"medreason_{index}",
        "question": item["question"],
        "answer": item["answer"],
        "options": item.get("options") or "",
        "dataset_name": item.get("dataset_name") or "",
    }


def save_split(records: list[dict], out_dir: Path, split: str, skipped: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    note = f" (skipped {skipped} invalid)" if skipped else ""
    print(f"  {split}: {len(records)} samples{note}")


def download(name: str, hf_name: str, splits: tuple[str, ...], normalise) -> None:
    print(f"Downloading {name} ({hf_name})...")
    ds = load_dataset(hf_name)
    out_dir = DATA_DIR / name
    for split in splits:
        records, skipped = [], 0
        for index, item in enumerate(ds[split]):
            record = normalise(item, index) if name == "medreason" else normalise(item)
            if record is None:
                skipped += 1
            else:
                records.append(record)
        save_split(records, out_dir, split, skipped)
    print(f"  Saved to {out_dir}")


DATASETS = {
    "medqa": ("openlifescienceai/medqa", ("train", "test", "dev"), normalise_medqa),
    "medmcqa": (
        "openlifescienceai/medmcqa",
        ("train", "validation"),
        normalise_medmcqa,
    ),
    "medreason": ("UCSC-VLAA/MedReason", ("train",), normalise_medreason),
}


if __name__ == "__main__":
    selected = sys.argv[1:] or list(DATASETS)
    unknown = set(selected) - set(DATASETS)
    if unknown:
        sys.exit(f"Unknown dataset(s): {sorted(unknown)}. Choose from {list(DATASETS)}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Data directory: {DATA_DIR}\n")
    for name in selected:
        hf_name, splits, normalise = DATASETS[name]
        download(name, hf_name, splits, normalise)
        print()
    print("Done.")
