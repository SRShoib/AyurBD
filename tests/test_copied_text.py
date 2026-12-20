"""Tests for the copied-text check used by the pre-commit hook. All source text here is made up."""

from pathlib import Path

import pytest

from kb.config import load_config
from tools.hooks import copied_text as ct

# Sixty distinct words standing in for a source page.
SOURCE = " ".join(f"word{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(60))


def _words(n: int, start: int = 0) -> str:
    return " ".join(SOURCE.split()[start:start + n])


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A repository folder with the three source kinds the check requires."""
    files = {
        "data/raw/kb/mpbd/mpbd_plants.csv": "name,use\nAlpha,made up cell\n",
        "data/processed/kb/staging/X.jsonl": '{"raw_text": "another made up record"}\n',
        "data/processed/kb/raw/X/p0001.txt": SOURCE,
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return tmp_path


def _problems(root: Path, files: dict[str, bytes]) -> list[str]:
    return ct.check_files(files, files.__getitem__, root)


def test_25_copied_words_are_blocked_and_24_are_not(root):
    assert _problems(root, {"docs/a.md": _words(24).encode()}) == []
    [problem] = _problems(root, {"docs/a.md": f"note\n{_words(25)}".encode()})
    assert problem.startswith("docs/a.md:2: 25 words")


def test_run_survives_line_breaks_punctuation_case_and_json_escapes(root):
    words = _words(30).upper().split()
    text = ",\n".join(words[:10]) + r"\n" + " ".join(words[10:])
    assert len(_problems(root, {"a.json": text.encode()})) == 1


def test_short_quotes_from_different_places_do_not_add_up(root):
    text = f"{_words(15)} our own words in between {_words(15, 30)}"
    assert _problems(root, {"a.py": text.encode()}) == []


@pytest.mark.parametrize("path", [
    "data/processed/kb/x.json", "data/raw/a.csv", "kb/reports/BD_TG_sample_g1.jsonl",
    "kb/reports/MPBD_sample.jsonl", "somewhere/transcribed/p0001.json", "notes_transcript.txt",
    "docs/Book.PDF",
])
def test_forbidden_paths(root, path):
    [problem] = _problems(root, {path: b"short"})
    assert "forbidden path" in problem


def test_hand_curated_label_files_and_code_are_allowed(root):
    files = {p: b"label,species" for p in
             ["data/label_map.csv", "data/powo_check.csv", "tools/transcript_check.py"]}
    assert _problems(root, files) == []


def test_large_files_are_blocked(root):
    [problem] = _problems(root, {"big.txt": b"x" * (ct.MAX_BYTES + 1)})
    assert "larger than 5 MB" in problem


def test_missing_sources_block_instead_of_passing(tmp_path):
    with pytest.raises(ct.SourcesMissing):
        _problems(tmp_path, {"a.md": b"text"})


def test_index_is_rebuilt_when_a_source_changes(root):
    assert _problems(root, {"a.md": _words(30).encode()})
    new = " ".join(f"other{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(40))
    (root / "data/processed/kb/raw/X/p0002.txt").write_text(new, encoding="utf-8")
    assert _problems(root, {"a.md": new.encode()})


def test_staged_check_reads_the_staged_content(root, monkeypatch):
    def fake_git(repo, *args, stdin=None):
        if args[0] == "diff":
            return b"docs/a.md\0kb/reports/X_sample.jsonl\0"
        assert args == ("cat-file", "blob", ":docs/a.md")
        return _words(40).encode()

    monkeypatch.setattr(ct, "_git", fake_git)
    assert [p.split(":")[0] for p in ct.check_staged(root)] == [
        "docs/a.md", "kb/reports/X_sample.jsonl"]


def test_history_keeps_every_version_and_skips_deletions(monkeypatch):
    log = (":000000 100644 0000 aaaa A\ta.md\n:100644 100644 aaaa bbbb M\ta.md\n"
           ":100644 000000 bbbb 0000 D\ta.md\n")
    monkeypatch.setattr(ct, "_git", lambda repo, *a, stdin=None: log.encode())
    assert ct.history_versions(Path(".")) == [("a.md", "aaaa"), ("a.md", "bbbb")]


def test_samples_and_parse_reports_are_written_to_an_ignored_folder():
    cfg = load_config()
    assert cfg.private_dir.as_posix().endswith("data/processed/kb/reports")
    for module in ["kb/verify.py", "kb/extract/sources/ayush_stg.py",
                   "kb/extract/sources/bd_tg_notes.py"]:
        text = Path(module).read_text(encoding="utf-8")
        assert "cfg.private_dir /" in text
        assert not any(f"reports_dir / {name}" in text for name in
                       ['f"{name}_sample', 'f"{args.source.lower()}_parse', '"bd_tg_note_changes'])
