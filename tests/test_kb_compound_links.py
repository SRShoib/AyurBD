"""Matching hidden compound names to known records: proposals by spelling, effect only on `yes`."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from kb import compound_links as C


def test_name_parts_keeps_the_stem_of_a_bare_form_word() -> None:
    assert C.name_parts("Amlapittantok louha/ras") == ["amlapittantok louha", "amlapittantok ras"]
    assert C.name_parts("Br. somneth ros") == ["brihat somneth ros"]
    assert C.name_parts("Tab. Yogoraj guggulu (250mg)") == ["yogoraj guggulu"]
    assert C.name_parts("Dhatri louha (Vabna)") == ["dhatri louha"]


@pytest.mark.parametrize(
    ("a", "b"),
    [("Basanta kusumakar ros", "Vasanta Kusumakara Rasa"), ("Jogendro ros", "Yogendra Rasa"),
     ("Chandraprova gurika", "Chandraprabha Vati"), ("Eladi gurika", "Eladi Vati")],
)
def test_transliterations_match(a: str, b: str) -> None:
    score, _ = C.similarity(C.fold_name(a), C.fold_name(b))
    assert score >= 0.9


@pytest.mark.parametrize(
    ("a", "b"),
    [("Abhaya boti", "Abhayarishta"), ("Gokhuradi gurika", "Gokshuradi Guggulu"),
     ("Pranda gurika", "Eronda"), ("Narayan ros", "Narayana Churna")],
)
def test_other_forms_and_other_names_do_not_match(a: str, b: str) -> None:
    assert C.similarity(C.fold_name(a), C.fold_name(b)) is None


def _write(path, rows: list[tuple[str, str, str, str, str]], kb=None) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=C.FIELDS, restval="")
        w.writeheader()
        for bd, part, cand, ingredients, same in rows:
            names = {k: kb[i].name for k, i in (("bd_name", bd), ("candidate_name", cand))
                     if kb and i in kb}
            w.writerow({"bd_id": bd, "part": part, "candidate_id": cand, **names,
                        "ingredient_list": ingredients, "same": same})


def _record(i: str, name: str, ingredients: list[str] = (), hazards: list[str] = ()):
    return SimpleNamespace(
        id=i, name=name, hazard_ids=list(hazards), name_variants=[], names_bangla=[], dose=[],
        anupana=[], heavy_metal=False, type=SimpleNamespace(value="churna"),
        ingredients=[SimpleNamespace(plant_id=None, raw_name=n) for n in ingredients],
        sources=[SimpleNamespace(raw_text_ref=f"ref/{i}")])


def test_completeness_is_judged_from_the_kb_not_the_csv(tmp_path) -> None:
    path, staging = tmp_path / "links.csv", tmp_path / "staging"
    staging.mkdir()
    (staging / "S.jsonl").write_text(json.dumps(
        {"flags": ["ingredient list is partial"],
         "record": {"sources": [{"raw_text_ref": "ref/F12"}]}}) + "\n", encoding="utf-8")
    kb = {r.id: r for r in (
        _record("F1", "a ras"), _record("F2", "b louha/ras"), _record("F3", "c ras"),
        _record("F10", "A Rasa", ["x", "y"], ["parada"]), _record("F11", "B Lauha", ["x", "y"]),
        _record("F12", "C Rasa", ["x", "y"]))}
    # F2's second name has no row at all (deleted by hand or by a rerun): not complete;
    # the CSV claims F12 is complete and hazard free: the KB says partial
    _write(path, [("F1", "a ras", "F10", "", "Yes"), ("F2", "b louha", "F11", "complete", "yes"),
                  ("F3", "c ras", "F12", "complete", "yes"),
                  ("F4", "d ras", "F10", "complete", "no"), ("F5", "e ras", "F10", "complete", "")],
           kb)
    v = C.verified(kb, path, staging)
    assert v.complete == {"F1"} and v.linked == {"F1", "F2", "F3"}
    assert v.hazards["F1"] == {"parada"}  # from the KB, although the CSV cell is empty
    assert "F1" in v.mineral  # matched to a mercury preparation
    assert C.verified(kb, path, tmp_path / "no_staging").complete == frozenset()
    assert C.confirmed_pairs(path) == [("F1", "F10"), ("F2", "F11"), ("F3", "F12")]
    assert C.confirmed_pairs(tmp_path / "missing.csv") == []
    # the ids now name other records (renumbered by a rebuild): hazards stay, completeness goes
    renamed = {**kb, "F10": _record("F10", "Another Rasa", ["x", "y"], ["parada"])}
    stale = C.verified(renamed, path, staging)
    assert stale.complete == frozenset() and stale.hazards["F1"] == {"parada"}
    _write(path, [("F1", "a ras", "F10", "complete", "maybe")])
    with pytest.raises(ValueError, match="yes, no or empty"):
        C.read_links(path)


def test_a_single_herb_entry_is_recognised_however_it_is_spelled() -> None:
    herb = _record("F9", "Shatamuli (Asparagus racimosus)", ["Shatamuli", "Satamuli"])
    assert C.is_herb(herb)
    assert C.is_herb(_record("F8", "Eronda", ["Eronda"]))
    assert not C.is_herb(_record("F7", "Arogya bardhini"))
    assert not C.is_herb(_record("F6", "Triphala", ["a", "b", "c"]))


@pytest.mark.parametrize(
    ("a", "b"), [("Moha Yogoraj guggulu", "Yogaraja Guggulu"),
                 ("Brihat Agnikumar ras", "Agnikumara Rasa"),
                 ("Sutashekhara ras", "Laghu Sutashekhara Rasa")],
)
def test_a_qualified_preparation_is_not_the_plain_one(a: str, b: str) -> None:
    assert C.similarity(C.fold_name(a), C.fold_name(b)) is None
