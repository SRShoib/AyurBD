"""BD_TG contraindication (note) rules, user decisions of 2026-11-29 and 2026-11-30.

The contraindication column prints general notes ("Not yet known.", "avoid in pregnancy")
and notes that name a drug ("Josti modhu Not to be taken in case of pleurisy ..."). Rules:

1. Every general note printed for a disease applies to every row of that disease on that page.
   BD_TG draws no rule between the 'Single drugs' and 'Compound drugs' groups, so the
   contraindication cell spans the whole disease ("a note printed across a whole disease
   applies to both groups"). Exceptions (notes for one group only, after a human check) are
   listed in `kb/config/bd_tg_note_scope.yaml`; there the block is (disease, group).
2. Two different general notes in one block: every row gets both.
3. A note that names a drug stays only on that drug's row, before the general notes.
4. "Not yet known" is dropped from a row that has any other note (a named note, or another
   general note): the row then states a known caution, and "not yet known" would contradict it.
5. Notes are compared ignoring case and final punctuation; the first printed spelling is kept.

Usage: python -m kb.extract.sources.bd_tg_notes   (rewrites the transcripts, lists changes)
"""

from __future__ import annotations

import json
import sys
from collections import OrderedDict
from pathlib import Path

import yaml

from kb.extract.sources.bd_tg import PageTranscript

SEP = " ; "
DEFAULT_SCOPE = Path(__file__).resolve().parents[2] / "config" / "bd_tg_note_scope.yaml"
#: drug names that occur in BD_TG notes (a note naming one of them stays on its row)
NAMED = ("josti", "kuchila", "kuch ", "kuch&", "konakasob", "dhutura", "dhatura", "dhatra",
         "datura", "bach", "anaras", "castor", "erindo", "erando", "erondo", "sapeagandha",
         "rasa manikya", "paradadi", "chitraka", "alum", "handa maruta")
NOT_YET_KNOWN = "not yet known"


def norm(note: str) -> str:
    """Comparison key of a note: lower case, final punctuation and extra spaces removed."""
    return " ".join(note.lower().strip(" .;,").split())


def names_drug(note: str) -> bool:
    """True if the note names a drug (then it belongs to that drug's row only)."""
    n = note.lower().replace("&", " & ")
    for k in NAMED:
        key = k.strip()
        if " " not in key and len(key) > 4:
            if key in n.split() or key in n:
                return True
        elif k in n + " ":
            return True
    return False


def split_notes(text: str | None) -> list[str]:
    """The separate notes of one contraindication cell."""
    return [p.strip() for p in (text or "").split(SEP) if p.strip()]


def load_group_only(path: Path = DEFAULT_SCOPE) -> set[tuple[int, str]]:
    """(pdf page, disease) pairs whose general notes belong to one group only (exceptions)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {(int(e["pdf_page"]), e["disease"]) for e in data.get("group_only") or []}


def _unique(notes: list[str]) -> list[str]:
    out: OrderedDict[str, str] = OrderedDict()
    for n in notes:
        out.setdefault(norm(n), n)
    return list(out.values())


def apply_note_rules(t: PageTranscript, group_only: set[tuple[int, str]]
                     ) -> list[dict[str, str | int | None]]:
    """Apply rules 1-5 to one page in place; return the changed cells."""
    def key(r) -> tuple[str | None, str | None]:
        return r.disease, (r.group if (t.pdf_page, r.disease) in group_only else None)

    pool: OrderedDict[tuple[str | None, str | None], list[str]] = OrderedDict()
    for r in t.rows:
        pool.setdefault(key(r), []).extend(p for p in split_notes(r.contraindication)
                                           if not names_drug(p))
    changes = []
    for r in t.rows:
        general = _unique(pool[key(r)])
        named = [p for p in split_notes(r.contraindication) if names_drug(p)]
        if named or len(general) > 1:
            general = [g for g in general if norm(g) != NOT_YET_KNOWN]
        new = SEP.join(named + general) or None
        scope = "block" if general else r.note_scope
        if new != r.contraindication:
            changes.append({"pdf_page": t.pdf_page, "disease": r.disease, "group": r.group,
                            "drug": r.drug, "before": r.contraindication, "after": new})
        r.contraindication, r.note_scope = new, scope
    return changes


def main() -> None:
    """CLI: apply the note rules to every BD_TG transcript and write the change list."""
    from kb.config import load_config
    from kb.extract.pdf_text import raw_page_dir
    from kb.extract.sources.bd_tg import load_transcript

    cfg = load_config()
    group_only = load_group_only()
    folder = raw_page_dir(cfg, "BD_TG") / "transcribed"
    changes: list[dict[str, str | int | None]] = []
    for f in sorted(folder.glob("p*.json")):
        t = load_transcript(f)
        if not t.display or not t.rows:
            continue
        ch = apply_note_rules(t, group_only)
        if ch:
            f.write_text(t.model_dump_json(indent=1), encoding="utf-8")
            changes += ch
    out = cfg.private_dir / "bd_tg_note_changes.json"  # source rows: ignored folder
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(changes, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(changes)} contraindication cells changed -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
