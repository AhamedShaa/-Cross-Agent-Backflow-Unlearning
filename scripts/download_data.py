"""
Download and prepare datasets used in the SBU paper.

Three datasets:
  1. MedQA     (~10k MCQ from medical board exams)
  2. MedMCQA   (~183k MCQ from AIIMS/NEET-PG)
  3. MedReason (~33k Q&A pairs from seven medical datasets)

Usage:
    python scripts/download_data.py
"""

import json
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).parent.parent / "data"


def download_medqa():
    """Download MedQA (Jin et al., 2021)."""
    print("Downloading MedQA...")
    ds = load_dataset("openlifescienceai/medqa", "4_options_en")

    out_dir = DATA_DIR / "medqa"
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "test"]:
        if split in ds:
            records = []
            for item in ds[split]:
                records.append(
                    {
                        "question": item["question"],
                        "options": item.get("options", {}),
                        "answer": item.get("answer", ""),
                        "answer_idx": item.get("answer_idx", ""),
                    }
                )
            with open(out_dir / f"{split}.jsonl", "w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            print(f"  {split}: {len(records)} samples")

    print(f"  Saved to {out_dir}")


def download_medmcqa():
    """Download MedMCQA (Pal et al., 2022)."""
    print("Downloading MedMCQA...")
    ds = load_dataset("openlifescienceai/medmcqa")

    out_dir = DATA_DIR / "medmcqa"
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "validation", "test"]:
        if split in ds:
            records = []
            for item in ds[split]:
                records.append(
                    {
                        "question": item["question"],
                        "opa": item.get("opa", ""),
                        "opb": item.get("opb", ""),
                        "opc": item.get("opc", ""),
                        "opd": item.get("opd", ""),
                        "cop": item.get("cop", ""),
                        "subject_name": item.get("subject_name", ""),
                        "topic_name": item.get("topic_name", ""),
                    }
                )
            with open(out_dir / f"{split}.jsonl", "w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            print(f"  {split}: {len(records)} samples")

    print(f"  Saved to {out_dir}")


def download_medreason():
    """Download MedReason (Wu et al., 2025)."""
    print("Downloading MedReason...")
    try:
        ds = load_dataset("UCSC-VLAA/MedReason")
        out_dir = DATA_DIR / "medreason"
        out_dir.mkdir(parents=True, exist_ok=True)

        for split in ds.keys():
            records = []
            for item in ds[split]:
                records.append(
                    {
                        "question": item.get("question", ""),
                        "answer": item.get("answer", ""),
                    }
                )
            with open(out_dir / f"{split}.jsonl", "w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            print(f"  {split}: {len(records)} samples")

        print(f"  Saved to {out_dir}")
    except Exception as e:
        print(f"  MedReason download failed: {e}")
        print("  You may need to manually download from HuggingFace.")
        print("  Dataset: UCSC-VLAA/MedReason")


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Data directory: {DATA_DIR}\n")

    download_medqa()
    print()
    download_medmcqa()
    print()
    download_medreason()

    print("\nDone. All datasets saved to data/")
