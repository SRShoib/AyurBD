"""Choose the embedding model and the resolver thresholds on the development queries.

Every model ranks the disease groups for every benchmark query by vector search alone (no
exact-name lookup). The model with the highest Recall@5 wins; on a tie the smaller one. Its
thresholds follow the fixed rule in `kb/eval/README.md`. `queries.jsonl` is never read.

Run: `python -m kb.eval.embed_bench [--write-config]`
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from backend.app.rag.config import CONFIG_PATH, load_config
from backend.app.rag.resolve import Candidate, rank_groups
from kb.embed import MODELS, Embedder, TransformerEmbedder
from kb.eval.metrics import Scored, first_hit, ranking_metrics, thresholds
from kb.eval.queries import (
    BENCH_PATH,
    NEGATIVES_PATH,
    QUERY_FILES,
    Query,
    assert_frozen,
    load_queries,
)
from kb.index import disease_documents
from kb.store import KnowledgeBase, load_kb

OUT_DIR = Path("runs/rag/embed_bench")
REPORT = Path("kb/reports/embed_bench.md")


def rank_all(kb: KnowledgeBase, embedder: Embedder, queries: list[Query]
             ) -> list[list[Candidate]]:
    """The full group ranking for each query, by cosine similarity to every disease name."""
    _, texts, metas = disease_documents(kb)
    passages = embedder.embed_passages(texts)
    scores = embedder.embed_queries([q.query for q in queries]) @ passages.T
    ids = [m["disease_id"] for m in metas]
    return [rank_groups(kb, zip(ids, map(float, row), texts, strict=True))
            for row in np.asarray(scores)]


def evaluate(kb: KnowledgeBase, embedder: Embedder, bench: list[Query], negatives: list[Query]
             ) -> dict:
    """Metrics, thresholds and per-query ranks of one model."""
    ranked = rank_all(kb, embedder, [*bench, *negatives])
    rows, scored = [], []
    for q, candidates in zip(bench, ranked[:len(bench)], strict=True):
        rank = first_hit([c.disease_ids for c in candidates], set(q.gold_disease_ids))
        top = candidates[0]
        scored.append(Scored(top.score, rank == 1, rank is not None and rank <= 5))
        rows.append({"id": q.id, "kind": q.kind, "lang": q.lang, "rank": rank,
                     "top_score": round(top.score, 6), "top": top.name, "matched": top.matched})
    neg_scores = [c[0].score for c in ranked[len(bench):]]
    result = {
        **ranking_metrics([r["rank"] for r in rows]),
        "by_kind": {k: ranking_metrics([r["rank"] for r in rows if r["kind"] == k])
                    for k in sorted({q.kind for q in bench})},
        "by_lang": {k: ranking_metrics([r["rank"] for r in rows if r["lang"] == k])
                    for k in sorted({q.lang for q in bench})},
        "thresholds": thresholds(scored, neg_scores),
        "negative_top_scores": [round(s, 6) for s in neg_scores],
        "per_query": rows,
    }
    tau_high = result["thresholds"]["tau_high"]
    kept = [s for s in scored if s.score >= tau_high]
    result["at_tau_high"] = {"resolved": len(kept), "correct": sum(s.top1 for s in kept),
                             "negatives_resolved": sum(s >= tau_high for s in neg_scores)}
    return result


def choose(results: dict[str, dict]) -> str:
    """Highest Recall@5; `results` is ordered smallest model first, so a tie keeps that one."""
    return max(results, key=lambda name: results[name]["recall@5"])


def report(results: dict[str, dict], chosen: str, n_neg: int) -> str:
    """The Markdown summary."""
    lines = ["# Embedding benchmark (development queries)", "",
             f"{results[chosen]['n']} disease-name queries, {n_neg} out-of-scope queries, vector "
             "search only. Numbers from `runs/rag/embed_bench/results.json`.", "",
             "| model | Recall@1 | Recall@5 | MRR@5 | tau_low | tau_high |",
             "|---|---|---|---|---|---|"]
    for name, r in results.items():
        t = r["thresholds"]
        lines.append(f"| {name}{' (chosen)' if name == chosen else ''} | {r['recall@1']:.3f} | "
                     f"{r['recall@5']:.3f} | {r['mrr@5']:.3f} | {t['tau_low']:.4f} | "
                     f"{t['tau_high']:.4f} |")
    lines += ["", "Recall@5 by query kind:", "",
              "| kind | n | " + " | ".join(results) + " |", "|---|---|" + "---|" * len(results)]
    for kind, m in results[chosen]["by_kind"].items():
        cells = " | ".join(f"{r['by_kind'][kind]['recall@5']:.3f}" for r in results.values())
        lines.append(f"| {kind} | {m['n']} | {cells} |")
    return "\n".join(lines) + "\n"


def write_config(model: str, tau: dict[str, float], path: Path = CONFIG_PATH) -> None:
    """Set the three values in `config.yaml`, keeping its comments."""
    text = path.read_text(encoding="utf-8")
    for key, value in (("embedding_model", model), ("tau_high", f"{tau['tau_high']:.6f}"),
                       ("tau_low", f"{tau['tau_low']:.6f}")):
        text, n = re.subn(rf"(?m)^({key}:\s*)[^\s#]+", rf"\g<1>{value}", text)
        if n != 1:
            raise ValueError(f"{key} not found in {path}")
    path.write_text(text, encoding="utf-8")
    load_config(path)


def main() -> None:
    """Run the benchmark over all candidate models."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write-config", action="store_true",
                    help="store the chosen model and thresholds in config.yaml")
    args = ap.parse_args()
    hashes = assert_frozen(QUERY_FILES)
    kb = load_kb()
    bench, negatives = load_queries(BENCH_PATH), load_queries(NEGATIVES_PATH)
    results = {}
    for name in MODELS:
        embedder = TransformerEmbedder(name)
        results[name] = {"hf_id": MODELS[name].hf_id, "revision": embedder.revision,
                         **evaluate(kb, embedder, bench, negatives)}
        del embedder
    chosen = choose(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"time": datetime.now().isoformat(timespec="seconds"),
               "kb_fingerprint": kb.fingerprint, "query_sha256": hashes, "chosen": chosen,
               "models": results}
    (OUT_DIR / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    text = report(results, chosen, len(negatives))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    print(text)
    if args.write_config:
        write_config(chosen, results[chosen]["thresholds"])
        print(f"config.yaml updated: {chosen}")


if __name__ == "__main__":
    main()
