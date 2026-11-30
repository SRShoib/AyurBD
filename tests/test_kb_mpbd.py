"""Tests for kb/ingest/mpbd.py on a synthetic CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from kb.config import load_config
from kb.ingest.mpbd import ingest_mpbd, parse_ailments, parse_bangla_names
from kb.registry import IdRegistry
from kb.staging import read_staged, write_staged
from tests.kb_fixtures import make_kb_tree

COLS = ["scientific_name", "family", "bangla_name", "local_names", "english_name", "habit",
        "description", "parts_used", "traditional_uses", "distribution_bd", "source_url",
        "synonyms", "disease", "chemical_constituents"]
CUT = ("Constipation, diarrhoea, duodenal ulcer, fever, flatulence, gastric tumor, hiccup, "
       "hook worm infestation, hyper acidity, ill health, impotence, indigestion, jaundice, "
       "leucorrhoea, lumbago, malaria, painful micturition, piles, skin diseases, sprue, "
       "tooth ache, urinary troubles, worm infesta")


def _row(name: str, url: str, **kw: str) -> dict[str, str]:
    return {c: kw.get(c, "") for c in COLS} | {"scientific_name": name, "source_url": url}


def _tree(tmp_path: Path) -> Path:
    rows = [
        _row("Piper betle L.", "u/1", family="Piperaceae",
             bangla_name="Pan,Tambuli,Pandongma(Barma),Beda (Mymensingh),Sheth(B).",
             english_name="Betel vine", disease="Stomach pain, cold, fever."),
        _row("Murraya koenigii (L.)Spreng.", "u/2", family="Rutaceae",
             bangla_name="Choto kamini,Shatley(Khumi).", disease="Dysentery, vomiting."),
        _row("Piper BETLE L.", "u/3", family="Piperaceae", bangla_name="Pan",
             disease="Cold, cough."),
        _row("Fooia barii Auth.", "u/4", family="Fooaceae", disease=CUT),
    ]
    pd.DataFrame(rows, columns=COLS).to_csv(tmp_path / "mpbd.csv", index=False)
    return make_kb_tree(tmp_path, {"mpbd.csv": (tmp_path / "mpbd.csv").read_text()})


def test_parse_bangla_names_splits_tribal() -> None:
    bn, tribal = parse_bangla_names("Pan,Tambuli,Mra(Khumi),Beda (Mymensingh). ,Velama (Garo).")
    assert bn == ["Pan", "Tambuli", "Beda"]
    assert tribal == ["Mra (Khumi)", "Velama (Garo)"]
    assert parse_bangla_names("-") == ([], [])
    assert parse_bangla_names(float("nan")) == ([], [])


def test_parse_ailments_drops_cut_item() -> None:
    items, cut = parse_ailments(CUT)
    assert cut and items[-1] == "urinary troubles" and "worm infesta" not in items
    items, cut = parse_ailments(": Purgative, ,rheumatic pains, jaundice.")
    assert not cut and items == ["Purgative", "rheumatic pains", "jaundice"]


def test_ingest_merges_maps_and_keeps_raw(tmp_path: Path) -> None:
    cfg = load_config(_tree(tmp_path), root=tmp_path)
    staged, stats = ingest_mpbd(cfg, IdRegistry(cfg.registry))
    by_name = {s.record.scientific_name: s for s in staged}
    assert stats["rows"] == 4 and stats["plants"] == 3 and stats["merged_rows"] == 1

    betle = by_name["Piper betle"]
    assert [s.raw_text_ref for s in betle.record.sources] == ["u/1", "u/3"]
    assert betle.record.names_bangla == ["Pan", "Tambuli", "Beda", "Sheth"]
    assert betle.aux["tribal_names"] == ["Pandongma (Barma)"]
    ailments = [(u.ailment, u.source.raw_text_ref) for u in betle.record.traditional_uses_bd]
    assert ("cold", "u/1") in ailments and ("Cold", "u/3") in ailments  # per-source, not merged
    assert all(u.source.source_id == "MPBD" for u in betle.record.traditional_uses_bd)
    assert betle.record.found_in_bangladesh is True and not betle.record.in_image_model
    assert isinstance(betle.raw_text, list) and len(betle.raw_text) == 2

    curry = by_name["Bergera koenigii"]  # via label map bd_name
    assert curry.record.in_image_model and curry.aux["matched_via"] == ["label_map"]

    foo = by_name["Fooia barii"]
    assert foo.flags and "cut off" in foo.flags[0]


def test_ingest_ids_stable_and_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(_tree(tmp_path), root=tmp_path)
    reg = IdRegistry(cfg.registry)
    first, _ = ingest_mpbd(cfg, reg)
    reg.save()
    again, _ = ingest_mpbd(cfg, IdRegistry(cfg.registry))
    assert [s.record.id for s in first] == [s.record.id for s in again]
    out = tmp_path / "MPBD.jsonl"
    write_staged(out, first)
    assert [s.record for s in read_staged(out)] == [s.record for s in first]


def test_cut_cells_and_english_label() -> None:
    from kb.ingest.mpbd import parse_ailments, parse_bangla_cell

    bn, tr, en, cut = parse_bangla_cell("Akh, Kusur, Khet paw(Muro")
    assert bn == ["Akh", "Kusur"] and cut == ["Khet paw(Muro"] and tr == []
    bn, _, en, _ = parse_bangla_cell("Tit Begun, Kakmachi. English name: Black Night Shade, "
                                     "Common Night shade.")
    assert "Kakmachi" in bn and en == ["Black Night Shade", "Common Night shade"]
    items, cut = parse_ailments("Diarrhoea, fever, antenata car",
                                "It is used for diarrhoea, fever and antenata care.")
    assert cut and items == ["Diarrhoea", "fever"]
    items, cut = parse_ailments("Diarrhoea, fever", "Used for diarrhoea and fever")
    assert not cut and items == ["Diarrhoea", "fever"]
