"""Append-only ID registry so Plant/Disease/Formulation ids stay stable across rebuilds.

The registry is a CSV `id,kind,key`. A key, once given an id, keeps it forever; new keys get
the next free number for their kind. Rows are never deleted or renumbered.
"""

from __future__ import annotations

import csv
from pathlib import Path

PREFIX = {"plant": "P", "disease": "D", "formulation": "F"}


class IdRegistry:
    """Maps (kind, key) to a stable id such as `P0012`."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._ids: dict[tuple[str, str], str] = {}
        self._next: dict[str, int] = dict.fromkeys(PREFIX, 1)
        self._new: list[tuple[str, str, str]] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self._remember(row["id"], row["kind"], row["key"])

    def _remember(self, id_: str, kind: str, key: str) -> None:
        if (kind, key) in self._ids:
            raise ValueError(f"registry has two ids for {kind} {key!r}")
        self._ids[(kind, key)] = id_
        self._next[kind] = max(self._next[kind], int(id_[1:]) + 1)

    def get(self, kind: str, key: str) -> str | None:
        """Return the id for (kind, key), or None if it has none yet."""
        return self._ids.get((kind, key))

    def get_or_create(self, kind: str, key: str) -> str:
        """Return the id for (kind, key), assigning the next free id if it is new."""
        if kind not in PREFIX:
            raise ValueError(f"unknown kind {kind!r}")
        if not key:
            raise ValueError("empty registry key")
        existing = self._ids.get((kind, key))
        if existing:
            return existing
        id_ = f"{PREFIX[kind]}{self._next[kind]:04d}"
        self._remember(id_, kind, key)
        self._new.append((id_, kind, key))
        return id_

    def save(self) -> int:
        """Append new rows to the CSV; return how many were written."""
        if not self._new:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.exists()
        with self.path.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if write_header:
                w.writerow(["id", "kind", "key"])
            w.writerows(self._new)
        n, self._new = len(self._new), []
        return n
