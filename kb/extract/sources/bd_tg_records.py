"""BD_TG transcripts -> staged Disease and Formulation records (`staging/BD_TG.jsonl`).

Copy-only: every name, dose and contraindication is the transcribed text as printed. Rules:
- One Disease per disease heading (name as printed in `name_english`; `name_ayurvedic` null;
  `red_flag` from `kb/safety/red_flags.yaml`).
- One Formulation per drug name (matched by `translit_key`), with an indication and one dose
  entry per (disease, page): doses are never merged; each keeps `disease_id`, `alignment` and
  `suspect` from the transcript. `UNCLEAR` doses are not stored (the row is flagged).
- Single drugs ("Single drugs" group) get their printed name split on " + " as ingredients;
  compound drugs get no ingredients (BD_TG does not list them).
- Each dose carries its printed route in `SourcedText.route` (None if not printed, UNCLEAR,
  or contradicted; `route_conflict=True` in the last case). `alignment` is `ambiguous` when the
  dose, form or route cell was copied from an uncertain line band. Full transcript rows are
  kept in `raw_text`.
- Hazard flags (toxic / heavy_metal / practitioner_only / dose_dependent) come from
  `kb/safety/hazards.yaml`, matched on the drug name and dose text.
- Pages with `display=False` (purification) are skipped via `iter_kb_rows`.

Usage: python -m kb.extract.sources.bd_tg_records [--config kb/config/sources.yaml]
"""

from __future__ import annotations

import argparse
import re
from collections import OrderedDict
from typing import Any

from kb.config import KBConfig, load_config
from kb.extract.sources.bd_tg import SOURCE_ID, UNCLEAR, PageTranscript, TGRow, iter_kb_rows
from kb.registry import IdRegistry
from kb.safety.hazards import Hazard, find_hazards, load_hazards
from kb.safety.red_flags import load_red_flags, match_red_flags
from kb.schema import Disease, Formulation, FormulationType, Ingredient, SourcedText, SourceRef
from kb.staging import Staged, write_staged
from kb.textnorm import translit_key

SINGLE = "Single drugs"
HAZARD_FLAGS = ("toxic", "heavy_metal", "practitioner_only", "dose_dependent")


def dosage_type(form: str | None, name: str) -> FormulationType:
    """Map a printed dosage form (and, for liquids, the name) to a FormulationType."""
    f = (form or "").lower()
    key = translit_key(name)
    if not f or f == UNCLEAR.lower():
        return FormulationType.other
    if re.search(r"churn|powder|chuma", f):
        return FormulationType.churna
    if re.search(r"\btab|\bcap|boti|bati|gurika|t/cap", f):
        return FormulationType.vati
    if re.search(r"kwath|kath|decoction|kvath", f):
        return FormulationType.kvatha
    if re.search(r"ghrit|ghreet", f):
        return FormulationType.ghrita
    if re.search(r"\boil|tel\b|taila", f):
        return FormulationType.taila
    if re.search(r"abaleh|aboleh|abeleh|abaleha|madak|semi|leha|linctus", f):
        return FormulationType.avaleha
    if re.search(r"bhasma", f):
        return FormulationType.bhasma
    if re.search(r"arisht|arist", f) or "arist" in key:
        return FormulationType.arishta
    if re.search(r"asob|asav|ashob", f) or re.search(r"asob|asab|asav", key):
        return FormulationType.asava
    return FormulationType.other


def _clean(v: str | None) -> str | None:
    return None if v is None or not v.strip() or v == UNCLEAR else v.strip()


def dose_alignment(row: TGRow) -> str:
    """Alignment of a dose entry: the dose's own value, raised to `ambiguous` when the row's
    form or route cell is ambiguous (the row the values belong to is then uncertain)."""
    if row.dose_alignment != "as_printed":
        return row.dose_alignment
    if "ambiguous" in (row.form_alignment, row.route_alignment):
        return "ambiguous"
    return "as_printed"


def _row_hazards(row: TGRow, hazards: list[Hazard]) -> list[Hazard]:
    return find_hazards(f"{row.drug} {row.dose or ''}", hazards)


def build_bd_tg(cfg: KBConfig, registry: IdRegistry) -> tuple[list[Staged], dict[str, Any]]:
    """Build staged Disease and Formulation records from all displayable BD_TG pages."""
    hazards, flags = load_hazards(), load_red_flags()
    rows: list[tuple[PageTranscript, TGRow]] = list(iter_kb_rows(cfg))
    diseases: OrderedDict[str, dict[str, Any]] = OrderedDict()
    forms: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for t, r in rows:
        dname = (r.disease or "").strip()
        dkey = translit_key(dname)
        d = diseases.setdefault(dkey, {"name": dname, "pages": OrderedDict()})
        d["pages"][t.printed_page] = t.pdf_page
        fkey = translit_key(r.drug)
        forms.setdefault(fkey, {"rows": []})["rows"].append((t, r, dkey))

    staged: list[Staged] = []
    disease_ids: dict[str, str] = {}
    for dkey, d in diseases.items():
        did = registry.get_or_create("disease", dkey)
        disease_ids[dkey] = did
        refs = [SourceRef(source_id=SOURCE_ID, page=p, raw_text_ref=f"{SOURCE_ID}/p{pdf:04d}")
                for p, pdf in d["pages"].items()]
        rf = match_red_flags(d["name"], flags, disease=True)
        staged.append(Staged("disease", Disease(id=did, name_english=d["name"], red_flag=bool(rf),
                                                sources=refs),
                             raw_text=d["name"], aux={"red_flags": rf}))

    stats = {"rows": len(rows), "diseases": len(diseases), "formulations": 0,
             "doses": 0, "doses_skipped_unclear": 0, "contraindications": 0,
             "red_flag_diseases": sum(1 for s in staged if s.record.red_flag)}
    for fkey, f in forms.items():
        frows = f["rows"]
        t0, r0, _ = frows[0]
        names = list(OrderedDict.fromkeys(r.drug for _, r, _ in frows))
        refs: OrderedDict[int, SourceRef] = OrderedDict()
        doses, contras, indications, flags_out = [], [], [], []
        hz: dict[str, Hazard] = {}
        seen_dose, seen_ci = set(), set()
        for t, r, dkey in frows:
            did = disease_ids[dkey]
            refs.setdefault(t.printed_page, SourceRef(
                source_id=SOURCE_ID, page=t.printed_page,
                raw_text_ref=f"{SOURCE_ID}/p{t.pdf_page:04d}"))
            if did not in indications:
                indications.append(did)
            for h in _row_hazards(r, hazards):
                hz[h.id] = h
            dose = _clean(r.dose)
            if dose is None:
                if r.dose == UNCLEAR:
                    stats["doses_skipped_unclear"] += 1
                    flags_out.append(f"dose UNCLEAR on pdf p{t.pdf_page} ({r.disease}); not stored")
            else:
                k = (t.printed_page, did, dose)
                if k not in seen_dose:
                    seen_dose.add(k)
                    route = None if r.route_conflict else _clean(r.route)
                    doses.append(SourcedText(
                        text=dose, source_id=SOURCE_ID, page=t.printed_page, disease_id=did,
                        alignment=dose_alignment(r),
                        suspect=r.dose_suspect or dose_alignment(r) == "ambiguous",
                        route=route, route_basis="source" if route else None,
                        route_conflict=r.route_conflict))
            ci = _clean(r.contraindication)
            if ci is not None:
                k = (t.printed_page, did, ci)
                if k not in seen_ci:
                    seen_ci.add(k)
                    contras.append(SourcedText(text=ci, source_id=SOURCE_ID,
                                               page=t.printed_page, disease_id=did))
            if UNCLEAR in r.model_dump().values():
                cells = [c for c, v in r.model_dump().items() if v == UNCLEAR]
                flags_out.append(f"UNCLEAR {cells} on pdf p{t.pdf_page}")
        single = all(r.group == SINGLE for _, r, _ in frows)
        ingredients = []
        if single:
            parts = [p.strip() for p in re.split(r"\s\+\s|\+(?=\s*[A-Z])", r0.drug) if p.strip()]
            for p in parts:
                ih = find_hazards(p, hazards)
                kw = {k: any(h.kind == k for h in ih) for k in HAZARD_FLAGS}
                ingredients.append(Ingredient(
                    raw_name=p, part=_clean(r0.part_used) if len(parts) == 1 else None,
                    hazard_ids=sorted({h.id for h in ih}), **kw))
        form_type = dosage_type(next((r.dosage_form for _, r, _ in frows
                                      if _clean(r.dosage_form)
                                      and r.form_alignment != "ambiguous"), None), r0.drug)
        rec = Formulation(
            id=registry.get_or_create("formulation", fkey),
            name=names[0], name_variants=names[1:], type=form_type,
            ingredients=ingredients, indications=indications, dose=doses,
            contraindications=contras, in_bd_official=True,
            sources=list(refs.values()), hazard_ids=sorted(hz),
            **{k: any(h.kind == k for h in hz.values()) for k in HAZARD_FLAGS},
        )
        raw = [{"pdf_page": t.pdf_page, "printed_page": t.printed_page, **r.model_dump()}
               for t, r, _ in frows]
        printed_forms = sorted({r.dosage_form or "" for _, r, _ in frows
                                if r.form_alignment != "ambiguous"})
        staged.append(Staged("formulation", rec, raw_text=raw,
                             aux={"group": sorted({r.group or "" for _, r, _ in frows}),
                                  "printed_forms": printed_forms,
                                  "alternatives": [a.strip() for a in names[0].split("/")
                                                   if a.strip()] if "/" in names[0] else []},
                             flags=flags_out))
        stats["formulations"] += 1
        stats["doses"] += len(doses)
        stats["contraindications"] += len(contras)
    stats["hazard_formulations"] = {k: sum(1 for s in staged if s.kind == "formulation"
                                           and getattr(s.record, k)) for k in HAZARD_FLAGS}
    return staged, stats


def main() -> None:
    """CLI: build `staging/BD_TG.jsonl` from the transcripts."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    registry = IdRegistry(cfg.registry)
    staged, stats = build_bd_tg(cfg, registry)
    out = cfg.processed_dir / "staging" / f"{SOURCE_ID}.jsonl"
    write_staged(out, staged)
    registry.save()
    print(f"{out}: {stats}")


if __name__ == "__main__":
    main()
