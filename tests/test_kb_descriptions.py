"""Tests for kb/export_descriptions.py and the description reader in ayurleaf.text_prototypes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ayurleaf.text_prototypes import MAX_TOKENS, description_texts, species_texts, token_counts
from kb.export_descriptions import leaf_sentences, read_description_file, split_sentences

REPO = Path(__file__).resolve().parents[1]
DESC = REPO / "data" / "processed" / "descriptions.json"


def test_leaf_sentences_selects_verbatim() -> None:
    text = ("Shrubs evergreen. Branches swollen at joints. Petiole, thinly felted with grey hairs."
            "leaf blade broadly rounded, tip notched; veins 5. Spikes leaf-opposed. "
            "Drupes free.")
    out = leaf_sentences(text)
    assert "Petiole, thinly felted with grey hairs." in out
    assert "Spikes leaf-opposed." not in out  # mentions a leaf but is about the spikes
    assert "Climbers" not in out and "Drupes" not in out


def test_leaf_sentences_keeps_abbreviations_and_lead_words() -> None:
    text = ("Leaflets 2-3 pairs, c. 4-7 cm long, rounded. Flowers borne above the old leaves. "
            "The young leaves are glossy. Other characters as in O. basilicum.")
    out = leaf_sentences(text)
    assert "Leaflets 2-3 pairs, c. 4-7 cm long, rounded." in out  # no split after 'c.'
    assert "The young leaves are glossy." in out
    assert "Flowers" not in out and "basilicum" not in out


def test_description_texts_formats() -> None:
    assert description_texts("Leaves ovate.") == ["Leaves ovate."]
    assert description_texts(["a", " ", "b"]) == ["a", "b"]
    entries = [{"text": "Leaves ovate.", "full_text": "Tree. Leaves ovate.", "source_id": "MPBD"},
               {"text": "", "full_text": "Herb.", "source_id": "MPBD"}]
    assert description_texts(entries) == ["Leaves ovate."]


def test_text_file_is_used_in_full_with_the_genus_label_in_the_citation(tmp_path) -> None:
    path = tmp_path / "Calophyllum_inophyllum__FOC.txt"
    path.write_text("Source: Flora of China Vol. 13, pp. 1, 39 (eFloras taxon 1)\n"
                    "Petiole robust; leaf blade shiny.\n"
                    "Genus (FOC Vol. 13, p. 38): secondary veins many.\n", encoding="utf-8")
    entry = read_description_file(path)
    assert entry["text"] == "Petiole robust; leaf blade shiny. secondary veins many."
    assert entry["citation"].endswith("(eFloras taxon 1); Genus (FOC Vol. 13, p. 38):")
    assert (entry["source_id"], entry["page"], entry["url"]) == ("FOC", "1, 39", None)
    assert "Genus (FOC Vol. 13, p. 38):" in entry["full_text"]


@pytest.mark.parametrize("name, body, error", [
    ("A_b__Wiki.txt", "Source: x p. 1\nLeaves.", "unknown source"),
    ("A_b__FOC.txt", "Flora p. 1\nLeaves.", "Source: "),
    ("A_b__FOC.txt", "Source: x p. 1\n", "no description text"),
    ("A_b__NYBG.txt", "Source: a web page\nLeaves.", "no page"),
])
def test_text_file_errors(tmp_path, name, body, error) -> None:
    (tmp_path / name).write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        read_description_file(tmp_path / name)


@pytest.mark.skipif(not DESC.exists(), reason="descriptions.json not built")
def test_real_descriptions_are_sourced_and_verbatim() -> None:
    data = json.loads(DESC.read_text(encoding="utf-8"))
    classes = set(__import__("yaml").safe_load(
        (REPO / "ml/configs/classes.yaml").read_text(encoding="utf-8"))["classes"])
    assert set(data) <= classes
    for entries in data.values():
        for e in entries:
            files = {"FOC", "NYBG", "NPARKS", "ICRAF_AFT"}
            assert e["source_id"] in {"MPBD", "APB_BD_V4", "APB_BD_V5"} | files
            if e["source_id"] in files:
                assert e["citation"] and (e["page"] or e["url"])
            else:
                assert e["url"] if e["source_id"] == "MPBD" else e["page"]
            for sent in split_sentences(e["text"]):
                assert sent in e["full_text"]  # copied, never written
    missing = (DESC.parent / "species_without_description.txt").read_text(
        encoding="utf-8").splitlines()
    assert set(data) | set(missing) == classes and not set(data) & set(missing)


def test_species_entries_are_joined_into_one_prompt() -> None:
    data = {"B b": [{"text": "Leaves ovate."}, {"text": ""}, {"text": "Margin entire."}],
            "A a": ["Leaves linear."]}
    texts = species_texts(data, ["B b", "A a"])
    assert list(texts) == ["A a", "B b"]
    assert texts["B b"] == "Leaf of B b. Leaves ovate. Margin entire."
    with pytest.raises(ValueError, match="C c"):
        species_texts(data, ["A a", "C c"])


def test_a_text_over_the_token_limit_is_an_error_not_cut_off() -> None:
    def words(text, truncation):
        assert truncation is False
        return {"input_ids": text.split()}

    assert token_counts({"A a": "one two"}, words) == {"A a": 2}
    with pytest.raises(ValueError, match="cut off"):
        token_counts({"A a": "w " * (MAX_TOKENS + 1)}, words)
