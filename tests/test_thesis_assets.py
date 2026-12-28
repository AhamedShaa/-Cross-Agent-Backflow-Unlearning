"""The thesis folder (scripts/thesis_assets.py): byte-for-byte copies of the archive."""

import importlib.util
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "thesis_assets",
    Path(__file__).resolve().parents[1] / "scripts" / "thesis_assets.py",
)
thesis_assets = importlib.util.module_from_spec(_spec)
sys.modules["thesis_assets"] = thesis_assets  # @dataclass looks the module up
_spec.loader.exec_module(thesis_assets)


def test_the_committed_folder_matches_the_list_and_the_archive():
    # Every listed file is there and equal to its source byte for byte, the
    # READMEs and the manifest are current, and nothing else is in the folder.
    assert thesis_assets.problems() == []


def test_every_section_has_a_folder_and_every_asset_a_section():
    copies = thesis_assets.planned()
    names = [s.name for s in thesis_assets.SECTIONS]
    assert len(names) == len(set(names))
    assert {t.relative_to(thesis_assets.OUT).parts[0] for t in copies} <= set(names)
    for name in names:
        assert (thesis_assets.OUT / name / "README.md").is_file()


def test_sources_are_only_read_from_the_archive_and_docs_figures():
    for source in thesis_assets.planned().values():
        rel = source.relative_to(thesis_assets.ROOT).as_posix()
        assert rel.startswith(("results_archive/", "docs/figures/"))


def test_build_copies_and_check_finds_a_changed_copy(tmp_path, monkeypatch):
    out = tmp_path / "thesis_assets"
    monkeypatch.setattr(thesis_assets, "OUT", out)
    thesis_assets.build()
    assert thesis_assets.problems() == []
    target, source = next(iter(thesis_assets.planned().items()))
    assert target.read_bytes() == source.read_bytes()
    target.write_bytes(target.read_bytes() + b"x")
    (out / "stray.txt").write_text("not listed", encoding="utf-8")
    issues = thesis_assets.problems()
    assert any(i.startswith("differs from") for i in issues)
    assert any(i.startswith("not in the list") for i in issues)
    assert thesis_assets.main(["--check"]) == 1


def test_build_refuses_a_folder_it_did_not_make(tmp_path, monkeypatch):
    out = tmp_path / "thesis_assets"
    out.mkdir()
    (out / "notes.md").write_text("someone's notes", encoding="utf-8")
    monkeypatch.setattr(thesis_assets, "OUT", out)
    with pytest.raises(SystemExit, match="not removed"):
        thesis_assets.build()
    assert (out / "notes.md").is_file()


def test_a_glob_without_files_stops(monkeypatch):
    monkeypatch.setattr(
        thesis_assets,
        "ASSETS",
        (("3_evaluation_seed42", "run9", "results_archive/none/*"),),
    )
    with pytest.raises(FileNotFoundError, match="no file matches"):
        thesis_assets.planned()
