"""Find text copied from the source documents, for the pre-commit hook and the history scan.

The sources are read from the ignored ``data/`` folder (MPBD CSV, extracted page text,
transcripts, staging records, KOSHA, GRAYU, leaf descriptions). A file is blocked when it
sits in a forbidden path, is larger than 5 MB, or holds a run of 25 or more words copied
from those sources.

Usage (from the repository root):
    python -m tools.hooks.copied_text staged               # what the pre-commit hook checks
    python -m tools.hooks.copied_text changes              # changed and new files, before staging
    python -m tools.hooks.copied_text history              # every file version in every commit
    python -m tools.hooks.copied_text history --repo PATH  # the same for another clone
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pickle
import re
import subprocess
import sys
import unicodedata
import zipfile
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

GRAM = 8
"""Length of the indexed word runs. Overlapping matches join into longer runs."""
BLOCK_WORDS = 25
MAX_BYTES = 5 * 1024 * 1024
CACHE = Path("data/processed/copied_text_index.pkl")

ALLOWED_DATA = {"data/label_map.csv", "data/powo_check.csv"}
SKIPPED_KEYS = {"flags", "matched_via", "raw_text_ref", "source_id"}
ZIPPED_TEXT = {".docx", ".xlsx", ".pptx"}
# A source kind that must be present, or the check would silently cover less than it claims.
REQUIRED = ("data/raw/kb/mpbd/*.csv", "data/processed/kb/staging/*.jsonl",
            "data/processed/kb/raw/**/*.txt")
PATTERNS = REQUIRED + (
    "data/processed/kb/raw/**/*.json", "data/raw/kb/*.json", "data/raw/kb/grayu/*.docx",
    "data/raw/descriptions/*.txt", "data/interim/description_pages/*.txt")

# Letters and digits, plus Bangla and Devanagari vowel signs (not the danda full stop).
WORD = re.compile("(?:[^\\W_]|[\u0300-\u036f\u0900-\u0963\u0966-\u09ff\u200c\u200d])+")


class SourcesMissing(RuntimeError):
    """The source documents are not on this machine, so copied text cannot be checked."""


def _unescape(text: str) -> str:
    """Turn JSON-style escapes into the characters they stand for, keeping the line count."""
    text = re.sub(r"\\[ntr]", " ", text)
    return re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)


def words(text: str) -> list[tuple[str, int]]:
    """Lower-case words of ``text`` with the line each one starts on."""
    text = unicodedata.normalize("NFC", _unescape(text))
    breaks = [m.start() for m in re.finditer("\n", text)]
    return [(m.group().lower(), bisect_right(breaks, m.start()) + 1) for m in WORD.finditer(text)]


def _grams(tokens: list[str]) -> Iterator[tuple[int, int]]:
    """(start, hash) of every run of ``GRAM`` words that is more than numbers or repeats."""
    for i in range(len(tokens) - GRAM + 1):
        run = tokens[i:i + GRAM]
        if len(set(run)) > 2 and sum(not w.isdigit() for w in run) >= 4:
            digest = hashlib.blake2b(" ".join(run).encode("utf-8"), digest_size=8).digest()
            yield i, int.from_bytes(digest, "big")


def build_index(texts: Iterable[str]) -> set[int]:
    """Hashes of every word run in the source texts."""
    index: set[int] = set()
    for text in texts:
        index.update(h for _, h in _grams([w for w, _ in words(text)]))
    return index


def _strings(value: object) -> Iterator[str]:
    """Every string inside a parsed JSON value, except bookkeeping fields."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in SKIPPED_KEYS:
                yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _zip_text(data: bytes) -> str:
    """The text of an Office file (docx, xlsx, pptx)."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        parts = [zf.read(n).decode("utf-8", "replace") for n in zf.namelist()
                 if n.endswith(".xml")]
    return re.sub(r"<[^>]+>", "", "\n".join(parts).replace("</w:p>", "\n"))


def _source_texts(path: Path) -> Iterator[str]:
    """The text of one source file."""
    if path.suffix == ".csv":
        csv.field_size_limit(10**9)
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as fh:
            for row in csv.reader(fh):
                yield from row
    elif path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield from _strings(json.loads(line))
    elif path.suffix == ".json":
        yield from _strings(json.loads(path.read_text(encoding="utf-8")))
    elif path.suffix in ZIPPED_TEXT:
        yield _zip_text(path.read_bytes())
    else:
        yield path.read_text(encoding="utf-8", errors="replace")


def source_files(root: Path) -> list[Path]:
    """The source files under ``root``; raises ``SourcesMissing`` if a required kind is absent."""
    for pattern in REQUIRED:
        if not any(root.glob(pattern)):
            raise SourcesMissing(f"no file matches {pattern}")
    return sorted({p for pattern in PATTERNS for p in root.glob(pattern) if p.is_file()})


def load_index(root: Path) -> set[int]:
    """The index of the sources under ``root``, rebuilt only when a source file changed."""
    files = source_files(root)
    stamp = (GRAM, [(str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns)
                    for p in files])
    cache = root / CACHE
    if cache.is_file():
        with cache.open("rb") as fh:
            saved_stamp, index = pickle.load(fh)  # our own file, in an ignored folder
        if saved_stamp == stamp:
            return index
    index = build_index(t for p in files for t in _source_texts(p))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as fh:
        pickle.dump((stamp, index), fh)
    return index


def copied_runs(text: str, index: set[int]) -> list[tuple[int, int]]:
    """(line, length in words) of every run of ``text`` that also occurs in the sources."""
    tokens = words(text)
    covered = [False] * len(tokens)
    for i, h in _grams([w for w, _ in tokens]):
        if h in index:
            covered[i:i + GRAM] = [True] * GRAM
    runs: list[tuple[int, int]] = []
    start = None
    for i, hit in enumerate([*covered, False]):
        if hit and start is None:
            start = i
        elif not hit and start is not None:
            runs.append((tokens[start][1], i - start))
            start = None
    return runs


def forbidden_reason(path: str) -> str | None:
    """Why a path may never be committed, or None."""
    p = PurePosixPath(path)
    lower = path.lower()
    if lower.startswith("data/") and path not in ALLOWED_DATA:
        return "data/ is not committed (only label_map.csv and powo_check.csv)"
    if fnmatch(lower, "kb/reports/*_sample*"):
        return "verification samples hold source records and page text"
    if any(part.startswith("transcri") for part in lower.split("/")[:-1]) or (
            "transcript" in p.name.lower() and p.suffix.lower() in {".json", ".jsonl", ".txt"}):
        return "transcripts are source text"
    if p.suffix.lower() == ".pdf":
        return "PDF files are not committed"
    return None


def file_text(path: str, data: bytes) -> str | None:
    """The readable text of a file, or None for other binary files."""
    if PurePosixPath(path).suffix.lower() in ZIPPED_TEXT:
        try:
            return _zip_text(data)
        except zipfile.BadZipFile:
            return None
    if b"\0" in data[:8000]:
        return None
    return data.decode("utf-8", "replace")


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], input=stdin, capture_output=True,
                          check=True).stdout


def check_files(paths: Iterable[str], read: Callable[[str], bytes], root: Path) -> list[str]:
    """Problems with the files at ``paths``; ``read`` returns a file's content."""
    problems: list[str] = []
    index: set[int] | None = None
    for path in paths:
        reason = forbidden_reason(path)
        if reason:
            problems.append(f"{path}: forbidden path, {reason}")
            continue
        data = read(path)
        if len(data) > MAX_BYTES:
            problems.append(f"{path}: larger than 5 MB ({len(data) / 1024 / 1024:.1f} MB)")
            continue
        text = file_text(path, data)
        if text is None:
            continue
        index = load_index(root) if index is None else index
        problems += [f"{path}:{line}: {length} words in a row copied from a source text "
                     f"(limit {BLOCK_WORDS - 1})"
                     for line, length in copied_runs(text, index) if length >= BLOCK_WORDS]
    return problems


def _names(repo: Path, *args: str) -> list[str]:
    return [n for n in _git(repo, *args).decode("utf-8").split("\0") if n]


def check_staged(root: Path) -> list[str]:
    """Problems with what is staged for commit; an empty list lets the commit through."""
    names = _names(root, "diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR")
    return check_files(names, lambda p: _git(root, "cat-file", "blob", f":{p}"), root)


def check_changes(root: Path) -> list[str]:
    """The same for every changed or new file that is not ignored, before anything is staged."""
    names = set(_names(root, "diff", "--name-only", "-z", "--diff-filter=ACMR", "HEAD"))
    names |= set(_names(root, "ls-files", "-z", "--others", "--exclude-standard"))
    return check_files(sorted(names), lambda p: (root / p).read_bytes(), root)


def history_versions(repo: Path) -> list[tuple[str, str]]:
    """Every (path, blob) that any commit reachable from any ref has ever held."""
    log = _git(repo, "-c", "core.quotepath=false", "log", "--all", "-m", "--raw", "--no-renames",
               "--no-abbrev", "--format=").decode("utf-8")
    found: set[tuple[str, str]] = set()
    for line in log.splitlines():
        if line.startswith(":"):
            meta, path = line.split("\t", 1)
            fields = meta.split()
            if fields[4] != "D" and fields[1] != "160000":
                found.add((path, fields[3]))
    return sorted(found)


def _blobs(repo: Path, shas: list[str]) -> Iterator[tuple[str, bytes]]:
    out = _git(repo, "cat-file", "--batch", stdin=("\n".join(shas) + "\n").encode("ascii"))
    pos = 0
    for _ in shas:
        end = out.index(b"\n", pos)
        sha, _kind, size = out[pos:end].decode("ascii").split()
        yield sha, out[end + 1:end + 1 + int(size)]
        pos = end + 2 + int(size)


def scan_history(repo: Path, root: Path) -> list[dict]:
    """Per path: worst version's copied words, longest run, size and forbidden reason."""
    index = load_index(root)
    versions = history_versions(repo)
    paths: dict[str, list[str]] = {}
    for path, sha in versions:
        paths.setdefault(sha, []).append(path)
    rows: dict[str, dict] = {}
    for sha, data in _blobs(repo, sorted(paths)):
        for path in paths[sha]:
            text = file_text(path, data)
            runs = copied_runs(text, index) if text is not None else []
            row = rows.setdefault(path, {"path": path, "versions": 0, "longest": 0, "copied": 0,
                                         "long_runs": 0, "bytes": 0,
                                         "forbidden": forbidden_reason(path)})
            row["versions"] += 1
            row["bytes"] = max(row["bytes"], len(data))
            row["longest"] = max([row["longest"], *[n for _, n in runs]])
            row["copied"] = max(row["copied"], sum(n for _, n in runs))
            row["long_runs"] = max(row["long_runs"], sum(n >= BLOCK_WORDS for _, n in runs))
    return sorted(rows.values(), key=lambda r: (-r["copied"], r["path"]))


def blocked(row: dict) -> bool:
    """True if the hook would refuse this file."""
    return bool(row["forbidden"]) or row["longest"] >= BLOCK_WORDS or row["bytes"] > MAX_BYTES


def main(argv: list[str] | None = None) -> int:
    """Run the check; returns 1 when something is blocked."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["staged", "changes", "history"])
    ap.add_argument("--repo", type=Path, help="history: scan this clone instead of the project")
    args = ap.parse_args(argv)
    root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").decode("utf-8").strip())
    try:
        if args.mode == "history":
            rows = scan_history(args.repo or root, root)
        else:
            problems = (check_staged if args.mode == "staged" else check_changes)(root)
    except SourcesMissing as exc:
        print(f"copied-text check cannot run: {exc}. Commit blocked.", file=sys.stderr)
        return 1
    if args.mode != "history":
        for problem in problems:
            print(f"BLOCKED {problem}", file=sys.stderr)
        if problems:
            print("Keep source text in an ignored folder (data/processed/). To unstage a file: "
                  "git restore --staged <file>", file=sys.stderr)
        else:
            print(f"copied-text check: {args.mode} files are clean")
        return int(bool(problems))
    print(f"{'copied':>7} {'longest':>7} {'runs25':>6}  path")
    for row in rows:
        if row["copied"] or blocked(row):
            mark = "  <- blocked" if blocked(row) else ""
            print(f"{row['copied']:7d} {row['longest']:7d} {row['long_runs']:6d}  "
                  f"{row['path']}{mark}")
    bad = [r for r in rows if blocked(r)]
    print(f"\n{len(rows)} paths in history, {len(bad)} blocked")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
