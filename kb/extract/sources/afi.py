"""AFI Part II formulation list (`afi_part2_list.pdf`, 5 pages) -> name-only Formulation records.

Rule-based, no LLM. Each item reads `<class> : <item> <Name>` (IAST diacritics), e.g.
`1 : 2 Punarnavādyariṣṭa`; some lines hold two items. The list gives names and classes only:
no ingredients, doses or indications. Records are Indian (`in_bd_official=False`) and mainly
serve as spelling variants when normalize merges formulations across sources.

Usage: python -m kb.extract.sources.afi [--config kb/config/sources.yaml]
"""

from __future__ import annotations

import argparse
import re

from kb.config import KBConfig, load_config
from kb.extract.pdf_text import raw_page_dir, read_pages
from kb.registry import IdRegistry
from kb.schema import Formulation, FormulationType, SourceRef
from kb.staging import Staged, write_staged
from kb.textnorm import clean_spaces, strip_diacritics, translit_key

SOURCE_ID = "AFI"
EXPECTED_ITEMS = 191
# Class number -> (heading as printed, FormulationType or None = decide by name).
CLASSES: dict[int, tuple[str, FormulationType | None]] = {
    1: ("Āsava and Ariṣṭa", None),
    2: ("Arka", FormulationType.other),
    3: ("Avaleha or Leha and Pākā", FormulationType.avaleha),
    4: ("Kvātha Cūrṇa", FormulationType.kvatha),
    5: ("Guggulu", FormulationType.other),
    6: ("Ghṛta", FormulationType.ghrita),
    7: ("Cūrṇa", FormulationType.churna),
    8: ("Taila", FormulationType.taila),
    9: ("Lepa", FormulationType.other),
    10: ("Vaṭī and Guṭikā", FormulationType.vati),
    11: ("Varti, Netrabindu and Añjana", FormulationType.other),
    12: ("Parpaṭī", FormulationType.other),
    13: ("Piṣṭī", FormulationType.other),
    14: ("Bhasma", FormulationType.bhasma),
    15: ("Maṇḍūra", FormulationType.other),
    16: ("Rasa Yoga", FormulationType.other),
    17: ("Lauha", FormulationType.other),
}
ITEM = re.compile(r"(\d{1,2})\s*:\s*(\d{1,3})\s+([^\d\n]+?)\s*(?=\d{1,3}\.|$)", re.M)


def parse_items(text: str) -> list[tuple[int, int, str]]:
    """All `(class, item, name)` entries in page text, in order."""
    return [(int(c), int(i), clean_spaces(n)) for c, i, n in ITEM.findall(text)]


def item_type(cls: int, name: str) -> FormulationType:
    """FormulationType for an AFI class; Āsava/Ariṣṭa is decided by the name."""
    t = CLASSES[cls][1]
    if t is not None:
        return t
    return FormulationType.arishta if "arist" in translit_key(name) else FormulationType.asava


def extract_afi(cfg: KBConfig, registry: IdRegistry) -> tuple[list[Staged], dict[str, int]]:
    """Parse the AFI list into staged name-only Formulation records."""
    raw = raw_page_dir(cfg, SOURCE_ID)
    staged: list[Staged] = []
    seen: set[tuple[int, int]] = set()
    for info in read_pages(raw):
        text = (raw / f"p{info.pdf_page:04d}.txt").read_text(encoding="utf-8")
        for cls, item, name in parse_items(text):
            if cls not in CLASSES:
                raise ValueError(f"AFI p{info.pdf_page}: unknown class {cls} ({name})")
            if (cls, item) in seen:
                raise ValueError(f"AFI p{info.pdf_page}: duplicate item {cls}:{item}")
            seen.add((cls, item))
            ascii_name = strip_diacritics(name)
            rec = Formulation(
                id=registry.get_or_create("formulation", translit_key(name)),
                name=name,
                name_variants=[ascii_name] if ascii_name != name else [],
                type=item_type(cls, name),
                in_bd_official=False,
                sources=[SourceRef(source_id=SOURCE_ID, page=info.printed_page,
                                   raw_text_ref=f"{SOURCE_ID}/p{info.pdf_page:04d}")],
            )
            staged.append(Staged("formulation", rec, raw_text=f"{cls} : {item} {name}",
                                 aux={"afi_class": CLASSES[cls][0], "afi_number": f"{cls}:{item}"}))
    # Items are numbered consecutively within each class: check nothing was missed.
    for cls in CLASSES:
        nums = sorted(i for c, i in seen if c == cls)
        if nums != list(range(1, len(nums) + 1)):
            raise ValueError(f"AFI class {cls}: item numbers not consecutive: {nums}")
    stats = {"items": len(staged), "expected": EXPECTED_ITEMS}
    return staged, stats


def main() -> None:
    """CLI: parse AFI and write `staging/AFI.jsonl`."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="kb/config/sources.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    registry = IdRegistry(cfg.registry)
    staged, stats = extract_afi(cfg, registry)
    if stats["items"] != EXPECTED_ITEMS:
        raise SystemExit(f"AFI: parsed {stats['items']} items, expected {EXPECTED_ITEMS}")
    out = cfg.processed_dir / "staging" / f"{SOURCE_ID}.jsonl"
    write_staged(out, staged)
    registry.save()
    print(f"{out}: {stats}")


if __name__ == "__main__":
    main()
