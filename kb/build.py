"""Build the knowledge base (PLAN task 17): normalize -> merge per id -> validate -> write.

Records of one id from different sources are merged into one Plant / Disease / Formulation:
- identity fields (name, scientific name, type, family) come from the highest-priority source
  (Bangladeshi official sources first: BD_TG, APB_BD, then the AYUSH STGs, KOSHA, AFI, MPBD);
  other printed names become variants / synonyms;
- doses, anupana, contraindications, therapeutic uses and posology are concatenated, never
  merged: every entry keeps its own source and page (duplicates of the same entry dropped);
- hazard flags are the union (normalize already spread them across sources);
- `in_bd_official` and `plants_found_in_bd` are recomputed (`kb.bd_fields`).

Outputs: data/processed/kb/{plants,diseases,formulations}.jsonl and kb/reports/summary.md.
Usage: python -m kb.build
"""

from __future__ import annotations

import json
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

from kb.bd_fields import apply_bd_fields
from kb.config import KBConfig, load_config
from kb.normalize import Normalized, normalize, write_reports
from kb.safety.dose_display import is_external_type
from kb.schema import Disease, Formulation, Plant
from kb.textnorm import translit_key

PRIORITY = ("BD_TG", "APB_BD_V4", "APB_BD_V5", "AYUSH_STG_2017", "AYUSH_STG_metabolic",
            "AYUSH_STG_dermatological", "KOSHA", "AFI", "MPBD")
FLAGS = ("toxic", "heavy_metal", "practitioner_only", "dose_dependent")


def _uniq(items: list[Any], key: Any = lambda x: x) -> list[Any]:
    out: OrderedDict[Any, Any] = OrderedDict()
    for it in items:
        out.setdefault(key(it), it)
    return list(out.values())


def _sources(recs: list[Any]) -> list[dict[str, Any]]:
    return _uniq([s.model_dump() for r in recs for s in r.sources],
                 key=lambda s: (s["source_id"], s["page"], s["raw_text_ref"]))


def _sourced(recs: list[Any], field: str) -> list[dict[str, Any]]:
    return _uniq([st.model_dump() for r in recs for st in getattr(r, field)],
                 key=lambda s: (s["source_id"], s["page"], s.get("ref"), s.get("disease_id"),
                                s["text"]))


def majority_type(recs: list[Formulation]) -> str:
    """The formulation type most sources give (ties: the higher-priority source); 'other'
    only if no source gives a type."""
    types = [r.type for r in recs if r.type != "other"]
    if not types:
        return recs[0].type
    return max(dict.fromkeys(types), key=types.count)


def merge_formulations(recs: list[Formulation]) -> Formulation:
    """One Formulation from the per-source records of one id (highest priority first)."""
    top = recs[0]
    names = _uniq([n for r in recs for n in [r.name, *r.name_variants]], key=str.lower)
    ings = _uniq([i.model_dump() for r in recs for i in r.ingredients],
                 key=lambda i: translit_key(i["raw_name"]))
    data = {
        "id": top.id, "name": top.name,
        "name_variants": [n for n in names if n.lower() != top.name.lower()],
        "names_bangla": _uniq([n for r in recs for n in r.names_bangla]),
        "type": majority_type(recs),
        "ingredients": ings,
        "indications": _uniq([d for r in recs for d in r.indications]),
        "dose": _sourced(recs, "dose"), "anupana": _sourced(recs, "anupana"),
        "contraindications": _sourced(recs, "contraindications"),
        "sources": _sources(recs),
        "hazard_ids": sorted({h for r in recs for h in r.hazard_ids}),
        **{k: any(getattr(r, k) for r in recs) for k in FLAGS},
        "in_bd_official": False,
    }
    data["in_bd_official"] = any(s["source_id"] in {"BD_TG", "BD_EDL", "APB_BD_V4", "APB_BD_V5"}
                                 for s in data["sources"])
    return Formulation.model_validate(data)


def merge_diseases(recs: list[Disease]) -> Disease:
    """One Disease from the per-source records of one id."""
    top = recs[0]
    english = [r.name_english for r in recs]
    data = {
        "id": top.id, "name_english": top.name_english,
        "name_ayurvedic": next((r.name_ayurvedic for r in recs if r.name_ayurvedic), None),
        "names_bangla": _uniq([n for r in recs for n in r.names_bangla]),
        "synonyms": [s for s in _uniq([*english[1:], *(s for r in recs for s in r.synonyms)])
                     if s != top.name_english],
        "mesh_id": next((r.mesh_id for r in recs if r.mesh_id), None),
        "red_flag": any(r.red_flag for r in recs),
        "sources": _sources(recs),
    }
    return Disease.model_validate(data)


def merge_plants(recs: list[Plant]) -> Plant:
    """One Plant from the per-source records of one id (APB before MPBD)."""
    top = recs[0]
    data = {
        "id": top.id, "scientific_name": top.scientific_name,
        "family": next((r.family for r in recs if r.family), None),
        "names_bangla": _uniq([n for r in recs for n in r.names_bangla]),
        "names_sanskrit": _uniq([n for r in recs for n in r.names_sanskrit]),
        "names_english": _uniq([n for r in recs for n in r.names_english]),
        "parts_used": _uniq([n for r in recs for n in r.parts_used]),
        "leaf_description": next((r.leaf_description for r in recs if r.leaf_description), None),
        "found_in_bangladesh": True if any(r.found_in_bangladesh for r in recs) else
        next((r.found_in_bangladesh for r in recs if r.found_in_bangladesh is not None), None),
        "traditional_uses_bd": _uniq([u.model_dump() for r in recs
                                      for u in r.traditional_uses_bd],
                                     key=lambda u: (u["ailment"].lower(),
                                                    u["source"]["raw_text_ref"])),
        "in_image_model": any(r.in_image_model for r in recs),
        "therapeutic_uses": _sourced(recs, "therapeutic_uses"),
        "posology": _sourced(recs, "posology"),
        "contraindications": _sourced(recs, "contraindications"),
        "sources": _sources(recs),
    }
    return Plant.model_validate(data)


def group(n: Normalized, kind: str) -> dict[str, list[Any]]:
    """Records of one kind by id, ordered by source priority."""
    by: dict[str, list[tuple[int, Any]]] = defaultdict(list)
    for src, items in n.staged.items():
        rank = PRIORITY.index(src) if src in PRIORITY else len(PRIORITY)
        for s in items:
            if s.kind == kind:
                by[s.record.id].append((rank, s.record))
    return {i: [r for _, r in sorted(v, key=lambda x: x[0])] for i, v in by.items()}


def build(cfg: KBConfig) -> tuple[dict[str, list[Any]], Normalized]:
    """Normalize and merge; returns the final records per kind."""
    n = normalize(cfg)
    plants = [merge_plants(v) for v in group(n, "plant").values()]
    diseases = [merge_diseases(v) for v in group(n, "disease").values()]
    forms = [merge_formulations(v) for v in group(n, "formulation").values()]
    forms = apply_bd_fields(forms, {p.id: p for p in plants})
    ext = external_types(n)
    forms = [f.model_copy(update={"external_type": ext.get(f.id, False)}) for f in forms]
    return {"plants": plants, "diseases": diseases, "formulations": forms}, n


def external_types(n: Normalized) -> dict[str, bool]:
    """Formulation id -> external-type preparation (oil, lepa, malahara, vapour, ointment,
    inhaler) by any of its sources' name, type or printed dosage forms (most cautious wins)."""
    out: dict[str, bool] = defaultdict(bool)
    for items in n.staged.values():
        for s in items:
            if s.kind == "formulation":
                f = s.record
                forms = [x for x in (s.aux or {}).get("printed_forms", []) if x]
                out[f.id] |= is_external_type(f.name, str(f.type), forms) or any(
                    is_external_type(v, None, []) for v in f.name_variants)
    return dict(out)


def write_kb(cfg: KBConfig, kb: dict[str, list[Any]]) -> dict[str, Path]:
    """Write one JSONL per kind (records sorted by id)."""
    out_dir = cfg.processed_dir
    paths = {}
    for kind, recs in kb.items():
        path = out_dir / f"{kind}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in sorted(recs, key=lambda r: r.id):
                f.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n")
        paths[kind] = path
    return paths


def accuracy_lines(reports: Path) -> list[str]:
    """Field-level accuracy lines from the verification reports (copied, not computed)."""
    out = []
    for p in sorted(reports.glob("*_verification.md")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if re.search(r"field-level accuracy", line, re.I):
                out.append(f"- `{p.name}`: {line.strip('- *').strip()}")
    return out


def summary(cfg: KBConfig, kb: dict[str, list[Any]], n: Normalized) -> str:
    """Markdown summary of the built KB."""
    forms: list[Formulation] = kb["formulations"]
    diseases: list[Disease] = kb["diseases"]
    plants: list[Plant] = kb["plants"]
    per_src = Counter(s.source_id for f in forms for s in f.sources)
    ings = [i for f in forms for i in f.ingredients]
    lines = [
        "# Knowledge base build summary", "",
        "Generated by `python -m kb.build`. Counts are computed from the built files.", "",
        "## Records", "",
        f"- Formulations: {len(forms)} ({sum(f.in_bd_official for f in forms)} in a "
        f"Bangladeshi official source; {sum(not f.in_bd_official for f in forms)} Indian-only "
        "or MPBD, shown 'for information')",
        f"- Diseases: {len(diseases)} ({sum(d.red_flag for d in diseases)} red-flagged; "
        f"{sum(bool(d.mesh_id) for d in diseases)} with a MeSH id)",
        f"- Plants: {len(plants)} ({sum(p.in_image_model for p in plants)} image-model species)",
        "", "Formulation records citing each source: "
        + ", ".join(f"{k} {v}" for k, v in sorted(per_src.items())), "",
        "## Doses", "",
        f"- Dose entries: {sum(len(f.dose) for f in forms)} (never merged across sources), "
        f"suspect: {sum(d.suspect for f in forms for d in f.dose)}, with a care level 2-3: "
        f"{sum(1 for f in forms for d in f.dose if (d.care_level or 0) >= 2)}",
        "- Hazard flags: " + ", ".join(f"{k} {sum(getattr(f, k) for f in forms)}"
                                      for k in FLAGS),
        f"- Records that received a hazard from another source of the same formulation: "
        f"{len(n.hazard_spread)} (`kb/reports/hazard_propagation.csv`)", "",
        "## Linking", "",
        f"- Formulation ids linked as pure spelling variants: {len(n.variants.alias)} "
        f"(`kb/reports/name_variants_auto.csv`)",
        f"- Suffix variants for the researcher's decision: {len(n.variants.suffix)} pairs "
        "(`kb/reports/name_variants_suffix.csv`)",
        f"- Ingredients linked to a plant: {sum(bool(i.plant_id) for i in ings)} of {len(ings)}"
        f" (unresolved, ambiguous or metal names in `kb/reports/unresolved_plants.csv`)", "",
        "## Extraction accuracy (from the verification reports)", "",
        *accuracy_lines(cfg.reports_dir), "",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI: build the KB and write the files, review reports and summary."""
    cfg = load_config()
    kb, n = build(cfg)
    paths = write_kb(cfg, kb)
    write_reports(cfg, n)
    text = summary(cfg, kb, n)
    (cfg.reports_dir / "summary.md").write_text(text, encoding="utf-8")
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
