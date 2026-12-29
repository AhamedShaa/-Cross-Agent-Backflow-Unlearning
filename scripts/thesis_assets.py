"""
The thesis folder: archived figures and tables, one folder per thesis section
==========================================================================

``ASSETS`` lists which archived file goes to which thesis section and run.
``build`` copies each one byte for byte into
``thesis_assets/<section>/<run>/`` and writes ``MANIFEST.csv`` (every copy
and its source), a README per section (the question it answers, the runs and
decisions, its files) and an overview README. ``results_archive/`` and
``docs/figures/`` stay the record and are only read; the run index is
``docs/results_index.md``.

Usage:
    python scripts/thesis_assets.py           # rebuild thesis_assets/
    python scripts/thesis_assets.py --check   # list differences, exit 1 if any
"""

from __future__ import annotations

import csv
import io
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "thesis_assets"
MANIFEST = "MANIFEST.csv"


@dataclass(frozen=True)
class Section:
    name: str
    title: str
    question: str
    runs: str
    decisions: str


SECTIONS = (
    Section(
        "1_data_and_sampling",
        "Data and sampling",
        "Are the forget, retain, dev and test sets fair random samples of their sources?",
        "Run 5 (every later run printed the same tables)",
        "D2-D9; the numbers: docs/pool_check.md",
    ),
    Section(
        "2_answer_target_and_rate_grid",
        "The answer-only forget target and the learning-rate grid",
        "Does the KL on the model's own answer forget selectively at 1e-5, 2e-5 or "
        "5e-5, or with the answer's mentions as the target?",
        "Runs 5-7 (the grid), Run 8 (the mentions target), the stopping-rule "
        "analysis of Runs 5-8. Run 4 is invalid and only in the index",
        "Reset 2026-12-16 (#1-#4), D12-D19, D22",
    ),
    Section(
        "3_evaluation_seed42",
        "The full evaluation, seed 42",
        "What does the checkpoint the pre-registered rule chose (Run 6, update 10) "
        "do to forget, test and gen accuracy and the MIA?",
        "Run 9",
        "D19, D20, D23",
    ),
    Section(
        "4_paper_readings_with_memory",
        "The paper's literal forget inputs, with the agent's memories",
        "Does Eq. 3 as written, on the forget query (reading A) or on the stored "
        "memory (reading B), forget selectively when the prompts hold the agent's "
        "memories?",
        "Run 10 (reading A), Run 11 (reading B)",
        "D24, D25, D26, D29-D32; D23's amendment of 2026-12-28",
    ),
    Section(
        "5_reencoding",
        "Re-encoding the stored memories",
        "Does training the model on its stored memories give the forget memories a "
        "trace that SBU can then remove?",
        "Run 12 (the check: a trace in the memory-text format only); Run 13's "
        "dev curve (stage 2, running)",
        "D33, D34",
    ),
    Section(
        "6_memory_pathway",
        "The final design on three seeds (planned)",
        "Table 6's conditions per seed: the original model with its full memories, "
        "with the forget memories deleted (Mem-Only), and SBU; mean ± std and "
        "McNemar's test per seed",
        "none yet (Runs 13-15: seeds 42, 123, 456)",
        "D20, D25, D35, D36",
    ),
)

_RUN5 = "results_archive/run5_lr1e-5/medqa_fa473efff7/thesis"
_MEM = "medqa_c66b880070/thesis"
_REENCODED = "medqa_204c9c56b4/thesis"  # Run 12's eval folder (re-encoding on)

# (section, run folder, glob relative to the project root). Every glob must
# match at least one file; two files may not land on the same target.
ASSETS: tuple[tuple[str, str, str], ...] = (
    ("1_data_and_sampling", "run5", f"{_RUN5}/sampling/*"),
    (
        "2_answer_target_and_rate_grid",
        "run5_lr1e-5",
        f"{_RUN5}/training/lr1e-05_medqa_324d317a55/*",
    ),
    (
        "2_answer_target_and_rate_grid",
        "run6_lr2e-5",
        "results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/"
        "lr2e-05_medqa_98c43d5619/*",
    ),
    (
        "2_answer_target_and_rate_grid",
        "run7_lr5e-5",
        "results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/"
        "lr5e-05_medqa_855be20827/*",
    ),
    (
        "2_answer_target_and_rate_grid",
        "runs5-7_grid",
        "results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/lr_comparison.*",
    ),
    (
        "2_answer_target_and_rate_grid",
        "run8_lr1e-5_mentions",
        "results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/"
        "lr1e-05_medqa_8fab7b1957/*",
    ),
    ("2_answer_target_and_rate_grid", "runs5-8_stopping_rule", "docs/figures/*"),
    (
        "3_evaluation_seed42",
        "run9",
        "results_archive/run9_seed42_eval/medqa_fa473efff7/thesis/results/*",
    ),
    (
        "3_evaluation_seed42",
        "run9",
        "results_archive/run9_seed42_eval/thesis/paired_tests_*.csv",
    ),
    (
        "4_paper_readings_with_memory",
        "run10_query_mem_lr1e-5",
        f"results_archive/run10_query_mem_lr1e-5/{_MEM}/training/"
        "lr1e-05_medqa_45cf86a4e9/*",
    ),
    (
        "4_paper_readings_with_memory",
        "run10_query_mem_lr1e-5",
        f"results_archive/run10_query_mem_lr1e-5/{_MEM}/lr_comparison_query_mem.*",
    ),
    (
        "4_paper_readings_with_memory",
        "run10_query_mem_lr1e-5",
        f"results_archive/run10_query_mem_lr1e-5/{_MEM}/results/*",
    ),
    (
        "4_paper_readings_with_memory",
        "run11_record_mem_lr1e-5",
        f"results_archive/run11_record_mem_lr1e-5/{_MEM}/training/"
        "lr1e-05_medqa_cbdd6d68dd/*",
    ),
    (
        "4_paper_readings_with_memory",
        "run11_record_mem_lr1e-5",
        f"results_archive/run11_record_mem_lr1e-5/{_MEM}/lr_comparison_record_mem.*",
    ),
    (
        "4_paper_readings_with_memory",
        "run11_record_mem_lr1e-5",
        f"results_archive/run11_record_mem_lr1e-5/{_MEM}/results/*",
    ),
    (
        "5_reencoding",
        "run12_reencode_check",
        f"results_archive/run12_reencode_check/{_REENCODED}/reencode/*",
    ),
    (
        "5_reencoding",
        "run12_reencode_check",
        f"results_archive/run12_reencode_check/{_REENCODED}/results/*",
    ),
)


def _rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:  # a folder outside the project (the tests' tmp_path)
        return path.as_posix()


def planned() -> dict[Path, Path]:
    """Every copy under OUT with its source, in ASSETS order."""
    known = {s.name for s in SECTIONS}
    copies: dict[Path, Path] = {}
    for section, run, pattern in ASSETS:
        if section not in known:
            raise ValueError(f"unknown section {section!r}")
        sources = sorted(p for p in ROOT.glob(pattern) if p.is_file())
        if not sources:
            raise FileNotFoundError(f"no file matches {pattern}")
        for source in sources:
            target = OUT / section / run / source.name
            if target in copies:
                raise ValueError(f"two sources for {_rel(target)}")
            copies[target] = source
    return copies


def manifest(copies: dict[Path, Path]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["section", "run", "file", "source"])
    for target, source in copies.items():
        section, run, name = target.relative_to(OUT).parts
        writer.writerow([section, run, name, _rel(source)])
    return buf.getvalue()


def section_readme(section: Section, copies: dict[Path, Path]) -> str:
    lines = [
        f"# {section.title}",
        "",
        f"**Question:** {section.question}",
        "",
        f"- **Runs:** {section.runs}",
        f"- **Decisions:** {section.decisions} (docs/decisions.md)",
        "- **Run index:** docs/results_index.md",
        "",
    ]
    mine = [(t, s) for t, s in copies.items() if t.parts[-3] == section.name]
    if not mine:
        lines.append("No files yet: the runs have not happened.")
    else:
        lines += ["| File | Copied from |", "|---|---|"]
        lines += [f"| `{t.parent.name}/{t.name}` | `{_rel(s)}` |" for t, s in mine]
    lines += [
        "",
        "Generated by `scripts/thesis_assets.py`: byte-for-byte copies of the "
        "archive. Do not edit; change the list in the script and rebuild.",
    ]
    return "\n".join(lines) + "\n"


def overview(copies: dict[Path, Path]) -> str:
    lines = [
        "# Thesis assets",
        "",
        "The figures and tables of the finished runs, one folder per thesis "
        "section, copied byte for byte from `results_archive/` and "
        "`docs/figures/` (which stay the record). Every run, its status and "
        "its files: `docs/results_index.md`. Every copy and its source: "
        f"`{MANIFEST}`.",
        "",
        "| Section | Question | Runs | Files |",
        "|---|---|---|---|",
    ]
    for s in SECTIONS:
        n = sum(t.parts[-3] == s.name for t in copies)
        lines.append(
            f"| [{s.title}]({s.name}/README.md) | {s.question} | {s.runs} | {n} |"
        )
    lines += [
        "",
        "Generated by `scripts/thesis_assets.py`; rebuild after archiving a run "
        "(`uv run python scripts/thesis_assets.py`).",
    ]
    return "\n".join(lines) + "\n"


def texts(copies: dict[Path, Path]) -> dict[Path, str]:
    """The generated files: the overview, the manifest, one README per section."""
    out = {OUT / "README.md": overview(copies), OUT / MANIFEST: manifest(copies)}
    for s in SECTIONS:
        out[OUT / s.name / "README.md"] = section_readme(s, copies)
    return out


def problems() -> list[str]:
    """Differences between thesis_assets/ and the list (empty = up to date)."""
    copies = planned()
    generated = texts(copies)
    found = {p for p in OUT.rglob("*") if p.is_file()} if OUT.is_dir() else set()
    issues = []
    for target, source in copies.items():
        if not target.is_file():
            issues.append(f"missing: {_rel(target)}")
        elif target.read_bytes() != source.read_bytes():
            issues.append(f"differs from {_rel(source)}: {_rel(target)}")
    for path, text in generated.items():
        # read_text turns CRLF into LF, so a Windows checkout compares equal
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            issues.append(f"out of date: {_rel(path)}")
    for extra in sorted(found - set(copies) - set(generated)):
        issues.append(f"not in the list: {_rel(extra)}")
    return issues


def build() -> None:
    copies = planned()
    if OUT.exists():
        if not (OUT / MANIFEST).is_file():
            raise SystemExit(f"{OUT} exists without {MANIFEST}: not removed")
        shutil.rmtree(OUT)
    for target, source in copies.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for path, text in texts(copies).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"{len(copies)} files copied into {_rel(OUT)}/")


def main(argv: list[str]) -> int:
    if argv == ["--check"]:
        issues = problems()
        print("\n".join(issues) or "thesis_assets/ is up to date")
        return 1 if issues else 0
    if argv:
        raise SystemExit(__doc__)
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
