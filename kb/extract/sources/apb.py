"""Ayurvedic Pharmacopeia of Bangladesh Vol. IV and V -> Plant records (rule-based, no LLM).

Each monograph starts with a title line (local name) followed by `Botanical Name:`; its
sections carry fixed headings (Family, Synonyms with Bangla/Hindi/Sanskrit/Urdu/English lines,
Part Used, Macroscopic Description, Therapeutic Usages, Posology, Formulations, ...). The parser
splits the page text into monographs and sections and remembers the printed page each section
starts on.

Bangla names are printed in Bijoy encoding and converted to Unicode (`kb.extract.bijoy`);
the romanised names printed next to them are kept as well. Sections with no Plant field
(therapeutic use, posology, formulations, descriptions) are kept verbatim in `aux.sections`
with their page, for the leaf-description export and later use.

Usage: python -m kb.extract.sources.apb [--config kb/config/sources.yaml]
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass, field

from kb.config import KBConfig, load_config
from kb.extract.bijoy import convert
from kb.extract.pdf_text import raw_page_dir, read_pages
from kb.registry import IdRegistry
from kb.schema import Plant, SourcedText, SourceRef
from kb.species import canonical_genus_species, load_classes, load_label_lookup
from kb.staging import Staged, write_staged
from kb.textnorm import clean_spaces, species_key

VOLUMES = ("APB_BD_V4", "APB_BD_V5")
EXPECTED_MONOGRAPHS = 50

HEADINGS = [
    "Botanical Name", "Family", "Synonyms", "Geographical Distribution", "Plant Descriptions",
    "Plant Description", "General Description", "Macroscopic Description",
    "Microscopic Description", "Part Used", "Parts Used", "Used parts", "Organoleptic Properties",
    "Purity and Safety Test", "Thin Layer Chromatography", "TLC profile with marker constituents",
    "Major Chemical Constituents", "Therapeutic Usages", "Therapeutic Usage", "Therapeutic Uses",
    "Therapeutic Use", "Pharmacological Studies", "Pharmacological Study", "Precautions",
    "Precaution", "Contraindications", "Contraindication", "Adverse Effects", "Adverse Effect",
    "Dosage Forms", "Dosage Form", "Posology", "Formulations", "Formulation", "Storage",
    "Pregnancy and lactation",
    "References", "Reference", "Vernacular name",
]
# Canonical section key for heading variants.
CANON = {
    "Plant Description": "Plant Descriptions", "Parts Used": "Part Used", "Used parts": "Part Used",
    "Therapeutic Usage": "Therapeutic Usages", "Therapeutic Uses": "Therapeutic Usages",
    "Therapeutic Use": "Therapeutic Usages", "Pharmacological Study": "Pharmacological Studies",
    "Precaution": "Precautions", "Contraindication": "Contraindications",
    "Adverse Effect": "Adverse Effects", "Dosage Form": "Dosage Forms",
    "Formulation": "Formulations", "Reference": "References", "Vernacular name": "Synonyms",
}
_HEAD = re.compile(
    r"^\s*(" + "|".join(sorted((re.escape(h).replace(r"\ ", r"\s+") for h in HEADINGS),
                               key=len, reverse=True))
    + r")\s*(?::\s*(.*)|()\s*)$", re.I)  # needs a colon unless the heading is alone on the line
_SYN = re.compile(r"^\s*(Bangla|Hindi|Sanskrit|Urdu/Unani/Tibb|Urdu|English)\s*:\s*(.*)$", re.I)
_BINOMIAL = re.compile(r"^[A-Z][a-z]+\s+(?:x\s+|×\s*)?[a-z-]{3,}")
_PAGE_NUM = re.compile(r"^\s*(\d{1,4}|[ivxlc]{1,6})\s*$")
#: picture captions: "Fig. 2" and "Fig. Momordica dioica Roxb. ex Willd." (no number)
_FIGURE = re.compile(r"^\s*Fig(?:ure)?\.?\s*(\d+|[A-Z][a-z]+\s+[a-z])")


@dataclass
class Section:
    """A monograph section: heading, verbatim text and the printed page it starts on."""

    heading: str
    text: str
    page: int | None
    pdf_page: int


@dataclass
class Monograph:
    """One APB monograph as parsed from the page text."""

    title: str
    page: int | None
    pdf_page: int
    sections: dict[str, Section] = field(default_factory=dict)
    synonyms: dict[str, str] = field(default_factory=dict)


def _lines(cfg: KBConfig, source_id: str) -> list[tuple[int, int | None, str]]:
    raw = raw_page_dir(cfg, source_id)
    out = []
    for info in read_pages(raw):
        for line in (raw / f"p{info.pdf_page:04d}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not _PAGE_NUM.match(line) and not _FIGURE.match(line):
                out.append((info.pdf_page, info.printed_page, line))
    return out


def split_monographs(lines: list[tuple[int, int | None, str]]) -> list[Monograph]:
    """Split (pdf_page, printed_page, line) triples into monographs and sections."""
    starts = []
    for i, (_, _, line) in enumerate(lines):
        m = _HEAD.match(line)
        if m and m[1].lower().startswith("botanical") and _BINOMIAL.match((m[2] or "").strip()):
            starts.append(i)
    monos: list[Monograph] = []
    for k, s in enumerate(starts):
        title_idx = s - 1
        end = (starts[k + 1] - 1) if k + 1 < len(starts) else len(lines)
        pdf_page, page, title = lines[title_idx]
        mono = Monograph(clean_spaces(title), page, pdf_page)
        cur: Section | None = None
        in_syn = False
        last_syn: str | None = None
        for pdf_p, printed, line in lines[s:end]:
            m = _HEAD.match(line)
            if m:
                head = CANON.get(_canon_case(m[1]), _canon_case(m[1]))
                cur = Section(head, (m[2] or "").strip(), printed, pdf_p)
                if head not in mono.sections:  # keep the first occurrence
                    mono.sections[head] = cur
                in_syn, last_syn = head == "Synonyms", None
                continue
            if in_syn:
                sm = _SYN.match(line)
                if sm:
                    last_syn = sm[1].title().replace("Urdu/Unani/Tibb", "Urdu")
                    mono.synonyms[last_syn] = sm[2].strip()
                    continue
                if last_syn:  # wrapped synonym line
                    mono.synonyms[last_syn] += " " + line.strip()
                    continue
            if cur is not None:
                cur.text = (cur.text + " " + line.strip()).strip()
        for sec in mono.sections.values():
            sec.text = clean_spaces(sec.text)
        monos.append(mono)
    return monos


def _canon_case(h: str) -> str:
    h = clean_spaces(h)
    for known in HEADINGS:
        if known.lower() == h.lower():
            return known
    return h


def _split_names(text: str) -> list[str]:
    parts = re.split(r"\s*[,;/]\s*", text)
    out = []
    for p in parts:
        p = clean_spaces(p).strip(" .")
        if p and p not in out:
            out.append(p)
    return out


def parse_bangla(text: str) -> tuple[list[str], list[str], list[str]]:
    """APB Bangla synonyms -> (Bengali-script names, romanised names, conversion problems).

    Format: `<Bijoy> (<romanised>), <romanised>, ...`, e.g. `fvs (Bang), Ganja, Sidhi`.
    """
    m = re.match(r"^\s*([^(]*)(?:\(([^)]*)\))?\s*,?\s*(.*)$", text)
    bijoy, paren, rest = (m[1], m[2], m[3]) if m else (text, None, "")
    bengali, problems = [], []
    if bijoy.strip():
        uni, probs = convert(bijoy.strip())
        problems += probs
        bengali = [x for x in _split_names(uni) if x]
    roman = _split_names(paren or "") + _split_names(rest)
    return bengali, roman, problems


def parse_parts(text: str) -> list[str]:
    """`Part Used` text -> lowercased parts: 'Leaves and root' -> ['leaves', 'root'].
    Prose around the parts is cut: a leading article ('the whole plant'), a trailing clause
    ('ashes of the plant are extensively used' -> 'ashes'), and a figure caption."""
    text = re.split(r"\s+Fig\.\s", text)[0]
    parts = re.split(r"\s*(?:,|;|&|\band\b)\s*", text.strip().rstrip("."))
    out = []
    for p in (clean_spaces(x).lower() for x in parts):
        p = re.sub(r"^(the|a|an)\s+", "", p)
        p = re.sub(r"\s+(of the plant|are|is)\b.*$", "", p).strip(" .")
        if p and p not in out:
            out.append(p)
    return out


def sourced_section(mono: Monograph, heading: str, source_id: str) -> list[SourcedText]:
    """A monograph section as one verbatim SourcedText (with its start page), or []."""
    sec = mono.sections.get(heading)
    if sec is None or not sec.text.strip():
        return []
    return [SourcedText(text=sec.text, source_id=source_id, page=sec.page)]


#: sections whose text is stored as contraindications (user decision 2026-11-30), in this order
SAFETY_SECTIONS = ("Contraindications", "Precautions", "Adverse Effects",
                   "Pregnancy and lactation")


def safety_sections(mono: Monograph, source_id: str) -> list[SourcedText]:
    """Contraindications plus the Precautions / Adverse Effects / Pregnancy and lactation
    sections, each verbatim with its page; the heading is kept in front of the other
    sections' text ('Adverse Effects: ...') so the reader sees what kind of warning it is."""
    out = []
    for head in SAFETY_SECTIONS:
        for st in sourced_section(mono, head, source_id):
            text = st.text if head == "Contraindications" else f"{head}: {st.text}"
            out.append(st.model_copy(update={"text": text}))
    return out


def extract_apb(cfg: KBConfig, registry: IdRegistry, source_id: str
                ) -> tuple[list[Staged], list[dict[str, str]], dict[str, int]]:
    """Parse one APB volume: staged Plants, Bangla-name review rows, and counts."""
    lookup = load_label_lookup(cfg.label_map)
    classes = set(load_classes(cfg.classes))
    monos = split_monographs(_lines(cfg, source_id))
    staged: list[Staged] = []
    review: list[dict[str, str]] = []
    for mono in monos:
        bot = mono.sections["Botanical Name"]
        key = species_key(bot.text)
        entry = lookup.get(key)
        sci = entry.scientific_name if entry else canonical_genus_species(bot.text)
        flags: list[str] = []
        bengali, roman, problems = parse_bangla(mono.synonyms.get("Bangla", ""))
        if problems:
            # a converted name with a reported problem is not used until a human approves it
            # (kept in the review CSV); the printed romanised names stay
            flags.append(f"Bangla name conversion problems: {problems}; Bengali-script name "
                         f"{bengali} kept out of names_bangla until reviewed")
        review.append({"source": source_id, "page": str(bot.page or ""),
                       "title": mono.title, "scientific_name": sci,
                       "bangla_bijoy": mono.synonyms.get("Bangla", ""),
                       "bangla_unicode": "; ".join(bengali), "romanised": "; ".join(roman),
                       "problems": "; ".join(problems)})
        ref = SourceRef(source_id=source_id, page=bot.page,
                        raw_text_ref=f"{source_id}/p{bot.pdf_page:04d}")
        family = mono.sections.get("Family")
        part = mono.sections.get("Part Used")

        plant = Plant(
            id=registry.get_or_create("plant", species_key(sci)),
            scientific_name=sci,
            family=family.text.strip(" .") if family and family.text else None,
            names_bangla=([] if problems else bengali) + [r for r in roman if r not in bengali],
            names_sanskrit=_split_names(mono.synonyms.get("Sanskrit", "")),
            names_english=_split_names(mono.synonyms.get("English", "")),
            parts_used=parse_parts(part.text) if part and part.text else [],
            found_in_bangladesh=True,
            in_image_model=sci in classes,
            therapeutic_uses=sourced_section(mono, "Therapeutic Usages", source_id),
            posology=sourced_section(mono, "Posology", source_id),
            contraindications=safety_sections(mono, source_id),
            sources=[ref],
        )
        if part is None:
            flags.append("no 'Part Used' section found")
        sections = {h: {"text": s.text, "page": s.page, "pdf_page": s.pdf_page}
                    for h, s in mono.sections.items()}
        raw_text = {"title": mono.title, "synonyms": mono.synonyms,
                    **{h: s.text for h, s in mono.sections.items()}}
        staged.append(Staged("plant", plant, raw_text=raw_text,
                             aux={"title": mono.title, "botanical_name": bot.text,
                                  "matched_via": "label_map" if entry else "apb",
                                  "hindi": mono.synonyms.get("Hindi", ""),
                                  "urdu": mono.synonyms.get("Urdu", ""),
                                  "sections": sections},
                             flags=flags))
    stats = {"monographs": len(monos), "expected": EXPECTED_MONOGRAPHS,
             "with_part_used": sum("Part Used" in m.sections for m in monos),
             "with_macroscopic": sum("Macroscopic Description" in m.sections for m in monos),
             "with_therapeutic": sum("Therapeutic Usages" in m.sections for m in monos),
             "bangla_problems": sum(bool(r["problems"]) for r in review),
             "in_image_model": sum(s.record.in_image_model for s in staged)}
    return staged, review, stats


def main() -> None:
    """CLI: parse both APB volumes; write staging JSONL and the Bangla-name review CSV."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    registry = IdRegistry(cfg.registry)
    all_review: list[dict[str, str]] = []
    for sid in VOLUMES:
        staged, review, stats = extract_apb(cfg, registry, sid)
        if stats["monographs"] != EXPECTED_MONOGRAPHS:
            raise SystemExit(f"{sid}: {stats['monographs']} monographs, "
                             f"expected {EXPECTED_MONOGRAPHS}")
        write_staged(cfg.processed_dir / "staging" / f"{sid}.jsonl", staged)
        all_review += review
        print(f"{sid}: {stats}")
    registry.save()
    out = cfg.reports_dir / "apb_bangla_names_review.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_review[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(all_review)
    print(f"Bangla-name review list: {out}")


if __name__ == "__main__":
    main()
