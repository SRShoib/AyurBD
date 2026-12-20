"""The built knowledge base (`data/processed/kb/*.jsonl`) loaded once, with the lookups the
index and the remedy pipeline need."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from kb.disease_names import GROUPS_PATH, load_ask_terms, load_groups
from kb.schema import Disease, Formulation, Plant

DEFAULT_KB_DIR = Path("data/processed/kb")
FILES = ("diseases.jsonl", "formulations.jsonl", "plants.jsonl")
M = TypeVar("M", bound=BaseModel)


@dataclass(frozen=True)
class KnowledgeBase:
    """All records by id, the disease groups and a disease -> formulations index."""

    diseases: dict[str, Disease]
    formulations: dict[str, Formulation]
    plants: dict[str, Plant]
    groups: dict[str, tuple[str, ...]]
    by_disease: dict[str, tuple[str, ...]]
    #: hash of the three KB files and the group config; an index built from another is stale
    fingerprint: str
    #: match keys of over-broad words (`ask_terms` of the group config)
    ask_terms: frozenset[str] = frozenset()

    def group_key(self, disease_id: str) -> str:
        """The id that stands for the disease's whole group."""
        return self.groups[disease_id][0]

    def red_flag_diseases(self) -> frozenset[str]:
        """Ids of the diseases that never get a remedy."""
        return frozenset(i for i, d in self.diseases.items() if d.red_flag)


def make_kb(diseases: list[Disease], formulations: list[Formulation], plants: list[Plant],
            *, groups_path: Path = GROUPS_PATH, fingerprint: str = "in-memory"
            ) -> KnowledgeBase:
    """Assemble a `KnowledgeBase` from records."""
    by_id = {d.id: d for d in diseases}
    by_disease: dict[str, list[str]] = {i: [] for i in by_id}
    for f in formulations:
        for d in f.indications:
            by_disease[d].append(f.id)
    return KnowledgeBase(by_id, {f.id: f for f in formulations}, {p.id: p for p in plants},
                         load_groups(by_id, groups_path),
                         {k: tuple(v) for k, v in by_disease.items()}, fingerprint,
                         load_ask_terms(groups_path))


def _read(path: Path, model: type[M]) -> list[M]:
    return [model.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fingerprint(kb_dir: Path, groups_path: Path = GROUPS_PATH) -> str:
    """sha256 over the KB files and the disease-group config."""
    h = hashlib.sha256()
    for path in [*(kb_dir / name for name in FILES), groups_path]:
        h.update(path.read_bytes())
    return h.hexdigest()


def load_kb(kb_dir: Path = DEFAULT_KB_DIR, groups_path: Path = GROUPS_PATH) -> KnowledgeBase:
    """Read and validate the built KB."""
    missing = [n for n in FILES if not (kb_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{kb_dir} lacks {missing}; run `python -m kb.build` first")
    return make_kb(_read(kb_dir / "diseases.jsonl", Disease),
                   _read(kb_dir / "formulations.jsonl", Formulation),
                   _read(kb_dir / "plants.jsonl", Plant),
                   groups_path=groups_path, fingerprint=fingerprint(kb_dir, groups_path))
