"""Fake embedder shared by the RAG tests (no model download, deterministic)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace

import numpy as np


class TrigramEmbedder:
    """Unit vectors of hashed character trigrams: similar spellings get similar vectors."""

    name = "fake-trigram"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        padded = f"  {text.lower()}  "
        for i in range(len(padded) - 2):
            digest = hashlib.md5(padded[i:i + 3].encode("utf-8")).digest()
            v[int.from_bytes(digest[:4], "big") % self.dim] += 1
        return v / (np.linalg.norm(v) or 1.0)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts])

    embed_passages = embed_queries


def _ref(source_id: str, page: int | None, raw: str | None = None) -> dict:
    return {"source_id": source_id, "page": page, "raw_text_ref": raw or f"{source_id}/p{page}"}


def _text(text: str, source_id: str, page: int, disease_id: str, route: str | None = "oral"
          ) -> dict:
    return {"text": text, "source_id": source_id, "page": page, "disease_id": disease_id,
            "route": route, "route_basis": "source" if route else None}


def mini_kb(tmp_path):
    """Constipation (with a BD, an Indian-only and a heavy-metal formulation), an ambiguous
    name shared by two diseases, a red-flagged disease, and two folk-use plants (one toxic)."""
    from kb.safety.hazards import load_hazards
    from kb.schema import Disease, Formulation, Plant
    from kb.store import make_kb

    book = [_ref("BD_TG", 24)]
    diseases = [
        Disease(id="D0001", name_english="Constipation", names_bangla=["কোষ্ঠকাঠিন্য"],
                sources=book),
        Disease(id="D0002", name_english="Bronchitis", synonyms=["kashi"], sources=book),
        Disease(id="D0003", name_english="Cough", synonyms=["kashi"], sources=book),
        Disease(id="D0004", name_english="Grahani disorder", red_flag=True, sources=book),
    ]
    metal = next(h.id for h in load_hazards() if h.kind == "heavy_metal")
    stg = _ref("AYUSH_STG_2017", 10)
    formulations = [
        Formulation(
            id="F0001", name="Triphala Churna", type="churna", in_bd_official=True,
            ingredients=[{"raw_name": n} for n in ("Haritaki", "Bibhitaki", "Amalaki")],
            indications=["D0001", "D0004"], sources=[_ref("BD_TG", 24), stg],
            dose=[_text("5 gm at night", "AYUSH_STG_2017", 10, "D0001"),
                  _text("3-6 gm with water", "BD_TG", 24, "D0001"),
                  _text("99 gm", "BD_TG", 24, "D0004")]),
        Formulation(id="F0002", name="Abhayarishta", type="arishta", indications=["D0001"],
                    sources=[stg], dose=[_text("20 ml", "AYUSH_STG_2017", 10, "D0001")]),
        Formulation(id="F0003", name="Parpati Rasayan", type="vati", in_bd_official=True,
                    heavy_metal=True, hazard_ids=[metal], indications=["D0001"],
                    sources=[_ref("BD_TG", 25)],
                    dose=[_text("1 tablet", "BD_TG", 25, "D0001")]),
        Formulation(id="F0004", name="Kanakasava Special", type="asava", indications=["D0002"],
                    sources=[stg]),
    ]
    mpbd = _ref("MPBD", None, "https://example.org/plant")
    plants = [
        Plant(id="P0001", scientific_name="Terminalia chebula", names_bangla=["হরীতকী"],
              sources=[mpbd], traditional_uses_bd=[{"ailment": "constipation", "source": mpbd}]),
        Plant(id="P0002", scientific_name="Abrus precatorius", sources=[mpbd],
              traditional_uses_bd=[{"ailment": "Constipation", "source": mpbd}]),
    ]
    tmp_path.mkdir(parents=True, exist_ok=True)
    groups = tmp_path / "groups.yaml"
    groups.write_text("version: 1\nreviewed: true\ngroups: []\n", encoding="utf-8")
    return make_kb(diseases, formulations, plants, groups_path=groups, fingerprint="mini")


class FakeLLM:
    """Answers from the prompt's own records; `edit` changes the answer to inject faults."""

    model = "fake-llm"

    def __init__(self, edit=None, fail: bool = False) -> None:
        self.edit, self.fail = edit, fail
        self.calls: list[tuple[str, str]] = []

    def structured(self, *, system, schema, text=None, images=None):
        import json

        from backend.app.llm import LLMResult
        from backend.app.rag.prompt import LLMDose, LLMItem, RagAnswer

        self.calls.append((system, text))
        if self.fail:
            raise RuntimeError("provider down")
        payload = json.loads(text)
        items = [LLMItem(record_id=r["record_id"], formulation_name=r["formulation_name"],
                         doses=[LLMDose(source_ref=d["source_ref"], dose_text=d["dose_text"])
                                for d in r["doses"] if d["dose_text"]],
                         explanation="A preparation listed by the named source.")
                 for r in payload["records"]]
        answer = RagAnswer(overview="The sources list these preparations.", items=items)
        if self.edit:
            self.edit(answer)
        return LLMResult(parsed=answer, raw_json=answer.model_dump_json(), model=self.model)


def ask(pipe, query: str, lang: str = "en", **kw):
    """`pipe.answer` with the form filled in by an adult with nothing ticked, unless `patient`
    says otherwise."""
    from backend.app.rag.models import PatientContext

    adult = PatientContext(age_years=30, pregnancy_breastfeeding="not_applicable",
                           emergency_signs=frozenset())
    kw.setdefault("patient", adult)
    return pipe.answer(query, lang, **kw)


def mini_pipeline(tmp_path, llm=None, *, show_model_text: bool = True, **kw):
    """The pipeline over `mini_kb` with the trigram embedder and a fresh index."""
    from backend.app.rag.config import RagConfig
    from backend.app.rag.pipeline import RemedyPipeline
    from backend.app.rag.resolve import Resolver
    from kb.index import DISEASES, build_index, open_collection

    kb = mini_kb(tmp_path)
    embedder = TrigramEmbedder()
    build_index(kb, embedder, tmp_path / "chroma")
    collection = open_collection(DISEASES, model=embedder.name, kb=kb, path=tmp_path / "chroma")
    config = RagConfig(embedding_model=embedder.name, tau_high=0.6, tau_low=0.35,
                       show_model_text=show_model_text)
    resolver = Resolver(kb, embedder, collection, tau_high=0.6, tau_low=0.35)
    kw.setdefault("allow_unreviewed", True)
    kw.setdefault("cache_dir", None)
    kw.setdefault("red_flag_check", False)  # its own tests turn it on, with a fake model
    pipe = RemedyPipeline(kb, resolver, llm, config, **kw)
    # F0002 has no ingredient list; it is sorted as a single plant so that it can show a dose
    pipe.rules = replace(pipe.rules, single_plants=frozenset({("F0002", "Abhayarishta")}))
    return pipe
