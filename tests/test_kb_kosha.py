"""Tests for kb/ingest/kosha.py on a synthetic JSON file."""

from __future__ import annotations

import json
from pathlib import Path

from kb.config import load_config
from kb.ingest.kosha import formulation_type, ingest_kosha, parse_ingredients
from kb.registry import IdRegistry
from kb.schema import FormulationType
from tests.kb_fixtures import make_kb_tree

TRIPHALA = {
    "name": "Triphala Churna", "type": "Churna", "category": "Digestive System",
    "main_ingredients": ["Haritaki", "Bibhitaki", "Amalaki"],
    "ingredients": "Haritaki (Terminalia chebula), Bibhitaki (Terminalia bellirica), "
                   "Amalaki (Emblica officinalis) in equal parts.",
    "reference": "Bhavaprakasha", "indications": "Mild laxative (Anulomana), Constipation "
    "(Vibandha). Primarily a Vata pacifier.", "dosage": "3-6 grams", "anupana": "Warm water.",
}
PROSE = {
    "name": "Sudarshan Churna", "type": "Churna", "category": "Fever (Jwara)",
    "main_ingredients": ["Chirayata (Kalmegh)", "Guduchi"],
    "ingredients": "A simpler version of Mahasudarshan Churna, with Chirayata as the main "
                   "ingredient, combined with Guduchi, Triphala, and other bitter herbs.",
    "reference": "Siddha Yoga Sangraha", "indications": "Fever (Jwara).",
    "dosage": "3-6 grams", "anupana": "Warm water",
}


def _cfg(tmp_path: Path, entries: list[dict]) -> object:
    path = make_kb_tree(tmp_path, {"kosha.json": json.dumps(entries)})
    return load_config(path, root=tmp_path)


def test_type_mapping() -> None:
    assert formulation_type("Asava/Arishta", "Ashokarishta") is FormulationType.arishta
    assert formulation_type("Asava/Arishta", "Punarnavasava") is FormulationType.asava
    assert formulation_type("Bhasma/Pishti", "Pravala Pishti") is FormulationType.other
    assert formulation_type("Bhasma/Pishti", "Godanti Bhasma") is FormulationType.bhasma
    assert formulation_type("Kwatha/Kashayam", "Dashamoola Kwatha") is FormulationType.kvatha


def test_parse_ingredients_list_and_prose() -> None:
    ing, mode, _ = parse_ingredients(TRIPHALA["ingredients"], TRIPHALA["main_ingredients"])
    assert mode == "list"
    assert [i.raw_name for i in ing][-1] == "Amalaki (Emblica officinalis)"
    assert ing[-1].quantity == "equal parts"
    ing, mode, _ = parse_ingredients(PROSE["ingredients"], PROSE["main_ingredients"])
    assert mode == "main" and [i.raw_name for i in ing] == ["Chirayata (Kalmegh)", "Guduchi"]
    ing, mode, other = parse_ingredients("Triphala, Shuddha Guggulu, processed with Eranda "
                                         "Taila (Castor Oil).", [])
    assert mode == "partial"
    assert [i.raw_name for i in ing] == ["Triphala", "Shuddha Guggulu", "Eranda Taila (Castor Oil)"]
    assert other == ["processed with Eranda Taila (Castor Oil)"]
    ing, mode, other = parse_ingredients("A fermented decoction of Arjuna bark, Draksha, "
                                         "Dhataki, and Madhuka.", [])
    assert mode == "partial"
    assert [i.raw_name for i in ing] == ["Arjuna bark", "Draksha", "Dhataki", "Madhuka"]
    assert other == ["A fermented decoction of Arjuna bark"]


def test_ingest_copies_dose_with_source_and_dedupes(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, [TRIPHALA, PROSE, dict(TRIPHALA)])
    staged, stats = ingest_kosha(cfg, IdRegistry(cfg.registry))
    assert stats == {"entries": 3, "formulations": 2, "identical_duplicates": 1,
                     "conflicting_duplicates": 0, "ingredients_list": 1,
                     "ingredients_partial": 0, "ingredients_main": 1}
    tri = staged[0].record
    assert [(d.text, d.source_id, d.page) for d in tri.dose] == [("3-6 grams", "KOSHA", None)]
    assert tri.anupana[0].text == "Warm water"
    assert tri.sources[0].raw_text_ref == "KOSHA#0" and tri.in_bd_official is False
    assert staged[0].raw_text == TRIPHALA  # raw entry kept verbatim
    assert staged[0].aux["indications_raw"] == ["Mild laxative (Anulomana)",
                                                "Constipation (Vibandha)",
                                                "Primarily a Vata pacifier"]
    assert staged[1].flags == ["ingredients given as prose; main_ingredients list used"]


def test_conflicting_duplicate_flagged_not_merged(tmp_path: Path) -> None:
    other = dict(TRIPHALA, dosage="5 grams")
    cfg = _cfg(tmp_path, [TRIPHALA, other])
    staged, stats = ingest_kosha(cfg, IdRegistry(cfg.registry))
    assert stats["conflicting_duplicates"] == 1 and len(staged) == 1
    assert staged[0].record.dose[0].text == "3-6 grams"
    assert "KOSHA#1" in staged[0].flags[0]
