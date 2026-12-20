"""Build the Chroma collections used by the remedy pipeline.

- `disease_names`: one vector per name of every disease (English parts, Ayurvedic, Bangla,
  synonyms), metadata `disease_id`, `name_kind`, `red_flag`.
- `formulations`: one vector per formulation (name, variants, Bangla names), metadata
  `formulation_id`, `in_bd_official`.
Vectors are computed here (`kb.embed`) and passed in; Chroma's own embedding functions are not
used. Each collection records the embedding model and the KB fingerprint, and opening an index
built from anything else fails.

Run: `python -m kb.index [--model multilingual-e5-base]` (default: the model in
`backend/app/rag/config.yaml`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from kb.disease_names import name_strings
from kb.embed import MODELS, Embedder, TransformerEmbedder
from kb.store import DEFAULT_KB_DIR, KnowledgeBase, load_kb

DEFAULT_INDEX_DIR = Path("artifacts/chroma")
RAG_CONFIG = Path("backend/app/rag/config.yaml")
DISEASES = "disease_names"
FORMULATIONS = "formulations"
_BATCH = 500


class StaleIndexError(RuntimeError):
    """The index is missing or was built from another model or KB."""


def client(path: Path) -> Any:
    """A persistent Chroma client with telemetry off."""
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def disease_documents(kb: KnowledgeBase) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Ids, texts and metadata of the `disease_names` collection."""
    ids, texts, metas = [], [], []
    for d in kb.diseases.values():
        for i, name in enumerate(name_strings(d)):
            ids.append(f"{d.id}:{i}")
            texts.append(name.text)
            metas.append({"disease_id": d.id, "name_kind": name.kind, "red_flag": d.red_flag})
    return ids, texts, metas


def formulation_documents(kb: KnowledgeBase) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Ids, texts and metadata of the `formulations` collection."""
    ids, texts, metas = [], [], []
    for f in kb.formulations.values():
        ids.append(f.id)
        texts.append("; ".join([f.name, *f.name_variants, *f.names_bangla]))
        metas.append({"formulation_id": f.id, "in_bd_official": f.in_bd_official})
    return ids, texts, metas


def build_index(kb: KnowledgeBase, embedder: Embedder, path: Path = DEFAULT_INDEX_DIR
                ) -> dict[str, int]:
    """(Re)create both collections; returns the number of vectors in each."""
    from chromadb.api.shared_system_client import SharedSystemClient

    db = client(path)
    stamp = {"embedding_model": embedder.name, "kb_fingerprint": kb.fingerprint,
             "hnsw:space": "cosine"}
    existing = {c.name for c in db.list_collections()}
    counts = {}
    for name, documents in ((DISEASES, disease_documents(kb)),
                            (FORMULATIONS, formulation_documents(kb))):
        if name in existing:
            db.delete_collection(name)
        col = db.create_collection(name, metadata=stamp, embedding_function=None)
        ids, texts, metas = documents
        vectors = embedder.embed_passages(texts)
        for start in range(0, len(ids), _BATCH):
            end = start + _BATCH
            col.add(ids=ids[start:end], embeddings=vectors[start:end].tolist(),
                    documents=texts[start:end], metadatas=metas[start:end])
        counts[name] = col.count()
    # Chroma keeps one in-process system per path; querying through the one that just wrote can
    # fail ('hnsw segment reader: Nothing found on disk'), so the next client starts afresh
    SharedSystemClient.clear_system_cache()
    return counts


def open_collection(name: str, *, model: str, kb: KnowledgeBase,
                    path: Path = DEFAULT_INDEX_DIR) -> Any:
    """Open one collection, checking it matches the embedding model and the KB."""
    db = client(path)
    if name not in {c.name for c in db.list_collections()}:
        raise StaleIndexError(f"no index at {path}; run `python -m kb.index`")
    col = db.get_collection(name, embedding_function=None)
    meta = col.metadata or {}
    if meta.get("embedding_model") != model or meta.get("kb_fingerprint") != kb.fingerprint:
        raise StaleIndexError(f"index at {path} is stale; run `python -m kb.index`")
    return col


def main() -> None:
    """Build the index from the built KB with the configured embedding model."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=list(MODELS), help="default: embedding_model in config")
    ap.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR)
    args = ap.parse_args()
    model = args.model or yaml.safe_load(RAG_CONFIG.read_text(encoding="utf-8"))["embedding_model"]
    if not model:
        ap.error("no model chosen yet: run kb.eval.embed_bench or pass --model")
    counts = build_index(load_kb(args.kb_dir), TransformerEmbedder(model), args.out)
    print(f"{args.out} ({model}): {counts}")


if __name__ == "__main__":
    main()
