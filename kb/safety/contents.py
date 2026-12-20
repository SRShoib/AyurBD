"""What a preparation contains: metal and mineral preparations (rasaushadhi), and which
Bangladeshi records without an ingredient list are a single plant.

User decision 2026-12-19: every bhasma and every metal or mineral preparation is
practitioner-only (no dose). This is judged per record at display time and is not spread to
records with similar names ('Triphala Mandura' does not make 'Triphala Churna' metallic).
Salts and alkalis (lavana, kshara, tankana) are not counted as metals or minerals.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

from kb.schema import Formulation
from kb.textnorm import strip_diacritics

SORT_PATH = Path("kb/config/composition_sort.csv")
SORT_CLASSES = ("single_plant", "borderline", "multi_ingredient", "mineral")

#: Sanskrit/Bangla names of metals, minerals and mineral preparations, as they are romanised
_NAMES = (
    r"[a-z]*bhas(?:h)?m[a-z]*", r"vasma", r"pishti", r"sindur[a-z]*", r"sindoor", r"parpati",
    r"parpoti", r"loha", r"louha", r"lauha", r"lowha", r"lauh", r"loh", r"lohasav[a-z]*",
    r"lohadi", r"lauhadi", r"mandur[a-z]*", r"mandoor", r"ayaskriti", r"tamra", r"vanga",
    r"bangeshar", r"bangesher", r"bangesor", r"swarnabanga", r"swarnavanga", r"abhrak[a-z]*",
    r"swarna\s+makshik[a-z]*", r"tapyadi", r"parad[a-z]*", r"kajjali", r"hingul[a-z]*",
    r"mak[a-z]*d[h]?waj[a-z]*", r"rasamanikya", r"manikya", r"hartal", r"haratal[a-z]*",
    r"harital[a]?", r"manahshila", r"man[a]?shila",
    r"man(?:ah|as|a)?s[h]?il[a-z]*", r"sankhiya", r"g[a]?[nm]dhak[a-z]*",
    r"gairik[a-z]*", r"gerumati", r"fitkiri", r"phitkiri",
    r"fatkiri", r"kasis[a-z]*", r"kasees[a-z]*", r"tuttha", r"shilaj[a-z]*", r"silaj[a-z]*",
    r"godanti", r"mukta", r"praval[a-z]*", r"prabal", r"kapardik[a-z]*", r"varatika", r"shukti",
    r"shankha", r"sankha", r"rasa\s*karpur[a-z]*", r"rasha\s*karpur[a-z]*", r"yashad[a-z]*",
    r"yasad[a-z]*", r"jasad[a-z]*", r"raupya", r"rajat[a]?", r"sphatika",
    r"(?:subarna|suvarna|survana|swarna)\s*(?:banga|vanga|parpati|bhasma|malini)[a-z]*",
    # iron preparations written as one word: 'Lohaarishta', 'Loharishta', 'Sarvajvaraharaloha'
    r"[a-z]*(?:loha|louha|lauha|lowha)(?:m|di|a?rishta[a-z]*|a?sava[a-z]*)?",
    r"(?:loh|lauh)a?rishta[a-z]*",
    r"(?:subarna\s+|suvarna\s*|survana\s+)?(?:basant|vasant)a?\s*(?:malati|malini)",
)
#: English words, used on names and ingredient lines only
_ENGLISH = (
    r"mercury", r"mercuric", r"lead", r"arsenic", r"iron", r"copper", r"tin", r"zinc", r"gold",
    r"silver", r"mica", r"sul(?:ph|f)[ue]r", r"alum",
    r"cop+er\s+sul[a-z]*", r"calx", r"gypsum", r"pearl", r"coral", r"conch",
    r"cowrie", r"oyster\s+shell", r"asphalt", r"bitum[a-z]*", r"ochre",
)
_BANGLA = re.compile(r"ভস্ম|লৌহ|লোহ|সিন্দুর|সিঁদুর|পর্পট|পারদ|হিঙ্গুল|গন্ধক|হরিতাল|মনঃশিলা|"
                     r"শিলাজ|মকরধ্বজ|মুক্তা|প্রবাল|শঙ্খ(?!পুষ্প)|মাণ্ডুর|মান্ডুর")


#: hazard-list entries that are metals or minerals (kb/safety/hazards.yaml)
METAL_HAZARDS = frozenset({"parada", "hingula", "manashila", "rasa_sindura", "swarna_sindur",
                           "malla_sindura", "haratala", "naga_bhasma", "makaradhwaja"})


def _words(patterns: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z])(?:" + "|".join(patterns) + r")(?![a-z])")


_NAME_OR_INGREDIENT = _words(_NAMES + _ENGLISH)
_TEXT = _words(_NAMES)  # dose and anupana texts: no English words ('lead to', 'iron deficiency')
#: also written onto the name before it: 'Vatagajankusharasa' (not 'swarasa', the fresh juice)
_RASA = _words((r"ras", r"rasa", r"ros", r"rosh", r"rash",
                r"(?![a-z]*(?:swa?rasa?|svarasa?|surasa?)(?![a-z]))[a-z]{4,}rasa"))
#: 'ras' also means juice: a name that says leaf or juice is not a mineral preparation
_JUICE = _words((r"juice", r"leaf", r"leaves", r"pata", r"patar", r"swarasa?", r"svarasa?"))


def _plain(text: str) -> str:
    return strip_diacritics(text).lower()


def mineral_text(text: str) -> bool:
    """True if a dose or anupana text names a metal or mineral preparation."""
    return bool(_TEXT.search(_plain(text))) or bool(_BANGLA.search(text))


def is_mineral(f: Formulation, *, ingredients_complete: bool) -> bool:
    """True for a metal or mineral preparation: by dosage form, name, ingredient or what its
    dose/anupana texts add; and for a "Rasa" preparation whose ingredients are not fully known."""
    names = [f.name, *f.name_variants]
    if f.type.value == "bhasma" or f.heavy_metal or METAL_HAZARDS & set(f.hazard_ids):
        return True
    if any(_NAME_OR_INGREDIENT.search(_plain(n)) for n in names):
        return True
    if any(_BANGLA.search(unicodedata.normalize("NFC", n)) for n in f.names_bangla):
        return True
    if any(_NAME_OR_INGREDIENT.search(_plain(i.raw_name)) for i in f.ingredients):
        return True
    if any(mineral_text(st.text) for st in [*f.dose, *f.anupana]):
        return True
    return (not ingredients_complete and any(_RASA.search(_plain(n)) for n in names)
            and not any(_JUICE.search(_plain(n)) for n in names))


def read_sort(path: Path = SORT_PATH) -> list[dict[str, str]]:
    """The rows of `composition_sort.csv` (record_id, name, class, reason)."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["class"] = (row.get("class") or "").strip().lower()
        if row["class"] not in SORT_CLASSES:
            raise ValueError(f"{path.name}: class of {row['record_id']} must be one of "
                             f"{', '.join(SORT_CLASSES)}, not {row['class']!r}")
    return rows


def single_plants(path: Path = SORT_PATH) -> frozenset[tuple[str, str]]:
    """(record id, name) of the records sorted as one plant: their dose may stay although no
    ingredient list exists. The name guards against a KB rebuild that renumbers records."""
    return frozenset((r["record_id"], r["name"]) for r in read_sort(path)
                     if r["class"] == "single_plant")
