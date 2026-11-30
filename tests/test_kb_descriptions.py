"""Tests for kb/export_descriptions.py and the description reader in ayurleaf.text_prototypes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ayurleaf.text_prototypes import description_texts
from kb.export_descriptions import leaf_sentences, split_sentences

REPO = Path(__file__).resolve().parents[1]
DESC = REPO / "data" / "processed" / "descriptions.json"


def test_leaf_sentences_selects_verbatim() -> None:
    text = ("Climbers dioecious. Stems rooted at nodes. Petiole, very finely powdery pubescent."
            "leaf blade ovate to ovate-oblong, apex acuminate; veins 7. Spikes leaf-opposed. "
            "Drupes fused.")
    out = leaf_sentences(text)
    assert "Petiole, very finely powdery pubescent." in out
    assert "Spikes leaf-opposed." not in out  # mentions a leaf but is about the spikes
    assert "Climbers" not in out and "Drupes" not in out


def test_leaf_sentences_keeps_abbreviations_and_lead_words() -> None:
    text = ("Leaflets 4-6 pairs, c. 10-20 cm long, oblong. Flowers in axils of fallen leaves. "
            "The young leaves are hairy. Other characters as in O. basilicum.")
    out = leaf_sentences(text)
    assert "Leaflets 4-6 pairs, c. 10-20 cm long, oblong." in out  # no split after 'c.'
    assert "The young leaves are hairy." in out
    assert "Flowers" not in out and "basilicum" not in out


def test_description_texts_formats() -> None:
    assert description_texts("Leaves ovate.") == ["Leaves ovate."]
    assert description_texts(["a", " ", "b"]) == ["a", "b"]
    entries = [{"text": "Leaves ovate.", "full_text": "Tree. Leaves ovate.", "source_id": "MPBD"},
               {"text": "", "full_text": "Herb.", "source_id": "MPBD"}]
    assert description_texts(entries) == ["Leaves ovate."]


@pytest.mark.skipif(not DESC.exists(), reason="descriptions.json not built")
def test_real_descriptions_are_sourced_and_verbatim() -> None:
    data = json.loads(DESC.read_text(encoding="utf-8"))
    classes = set(__import__("yaml").safe_load(
        (REPO / "ml/configs/classes.yaml").read_text(encoding="utf-8"))["classes"])
    assert set(data) <= classes
    for entries in data.values():
        for e in entries:
            assert e["source_id"] in {"MPBD", "APB_BD_V4", "APB_BD_V5"}
            assert e["url"] if e["source_id"] == "MPBD" else e["page"]
            for sent in split_sentences(e["text"]):
                assert sent in e["full_text"]  # copied, never written
    missing = (DESC.parent / "species_without_description.txt").read_text(
        encoding="utf-8").splitlines()
    assert set(data) | set(missing) == classes and not set(data) & set(missing)
