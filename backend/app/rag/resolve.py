"""User text -> disease.

1. Exact name match (any KB name, after normalisation / transliteration). One disease group:
   resolved. Several groups sharing the name (e.g. 'cough'): "did you mean".
2. Otherwise vector search over all disease names; the score of a disease group is its best
   name's cosine similarity. >= tau_high: resolved; >= tau_low: "did you mean"; else no match.
Nothing here decides safety: red flags are checked on the query and on the chosen disease by
`backend.app.rag.safety`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from kb.disease_names import match_keys, name_strings
from kb.embed import Embedder
from kb.store import KnowledgeBase

Status = Literal["resolved", "did_you_mean", "no_match"]
_SEARCH_DEPTH = 100  # names fetched per query; enough for top-k distinct diseases


@dataclass(frozen=True)
class Candidate:
    """One disease group that may be what the user meant."""

    disease_id: str  # first id of the group
    disease_ids: tuple[str, ...]
    name: str
    name_bn: str | None
    score: float
    matched: str  # the stored name that matched
    red_flag: bool


@dataclass(frozen=True)
class Resolution:
    """Outcome of resolving one query."""

    status: Status
    method: Literal["exact", "vector", "selected"]
    candidates: tuple[Candidate, ...]

    @property
    def disease(self) -> Candidate | None:
        """The chosen disease, only when resolved."""
        return self.candidates[0] if self.status == "resolved" else None


def candidate(kb: KnowledgeBase, disease_id: str, score: float, matched: str) -> Candidate:
    """The group of `disease_id` as a candidate."""
    ids = kb.groups[disease_id]
    first = kb.diseases[ids[0]]
    bangla = next((n for n in first.names_bangla if not n.isascii()), None)
    return Candidate(ids[0], ids, first.name_english, bangla, score, matched,
                     any(kb.diseases[i].red_flag for i in ids))


def rank_groups(kb: KnowledgeBase, hits: Iterable[tuple[str, float, str]]) -> list[Candidate]:
    """(disease id, similarity, name) hits -> disease groups, best score per group first."""
    best: dict[str, tuple[float, str]] = {}
    for disease_id, score, name in hits:
        key = kb.group_key(disease_id)
        if key not in best or score > best[key][0]:
            best[key] = (score, name)
    ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    return [candidate(kb, key, score, name) for key, (score, name) in ranked]


def exact_index(kb: KnowledgeBase) -> dict[str, dict[str, str]]:
    """match key -> {group key: stored name}."""
    index: dict[str, dict[str, str]] = {}
    for d in kb.diseases.values():
        for name in name_strings(d):
            for key in match_keys(name.text):
                index.setdefault(key, {}).setdefault(kb.group_key(d.id), name.text)
    return index


class Resolver:
    """Loaded once; `resolve` is called per request."""

    def __init__(self, kb: KnowledgeBase, embedder: Embedder, collection: Any, *,
                 tau_high: float, tau_low: float, top_k: int = 5) -> None:
        self.kb = kb
        self.embedder = embedder
        self.collection = collection
        self.tau_high, self.tau_low, self.top_k = tau_high, tau_low, top_k
        self._exact = exact_index(kb)

    def exact(self, query: str) -> list[Candidate]:
        """Groups that carry the query as a name."""
        found: dict[str, str] = {}
        for key in sorted(match_keys(query)):
            for group_key, name in self._exact.get(key, {}).items():
                found.setdefault(group_key, name)
        return [candidate(self.kb, k, 1.0, name) for k, name in sorted(found.items())]

    def search(self, query: str) -> list[Candidate]:
        """Vector search, grouped and ranked."""
        vector = self.embedder.embed_queries([query])
        res = self.collection.query(query_embeddings=vector.tolist(),
                                    n_results=min(_SEARCH_DEPTH, self.collection.count()),
                                    include=["metadatas", "distances", "documents"])
        hits = ((m["disease_id"], 1.0 - dist, doc) for m, dist, doc in
                zip(res["metadatas"][0], res["distances"][0], res["documents"][0], strict=True))
        return rank_groups(self.kb, hits)

    def resolve(self, query: str) -> Resolution:
        """Resolve one query (see module docstring)."""
        if not query.strip():
            return Resolution("no_match", "exact", ())
        exact = self.exact(query)
        if exact:
            broad = bool(match_keys(query) & self.kb.ask_terms)
            status: Status = "resolved" if len(exact) == 1 and not broad else "did_you_mean"
            return Resolution(status, "exact", tuple(exact[:self.top_k]))
        ranked = self.search(query)[:self.top_k]
        score = ranked[0].score if ranked else 0.0
        if score >= self.tau_high:
            return Resolution("resolved", "vector", tuple(ranked))
        if score >= self.tau_low:
            return Resolution("did_you_mean", "vector",
                              tuple(c for c in ranked if c.score >= self.tau_low))
        return Resolution("no_match", "vector", tuple(ranked))

    def select(self, disease_id: str) -> Resolution:
        """The user picked a "did you mean" candidate."""
        if disease_id not in self.kb.diseases:
            raise KeyError(f"unknown disease id {disease_id}")
        return Resolution("resolved", "selected",
                          (candidate(self.kb, disease_id, 1.0, ""),))
