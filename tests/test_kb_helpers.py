"""Tests for kb/config.py, kb/registry.py and kb/textnorm.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from kb.config import load_config
from kb.registry import IdRegistry
from kb.textnorm import species_key, strip_diacritics, translit_key

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Punarnavasava", "Punarnavashava"),
        ("Dashamoola Kwatha", "Dashamula Kvatha"),
        ("Dhatri louha", "Dhatri Lauha"),
        ("Abhayarishta", "Abhayarista"),
        ("Amlapittantak churna", "Amlapittantaka Churna"),
        ("Drākṣāsava", "Draksasava"),
        ("Kamadudha rasa", "Kamadudha Ras"),
        ("Triphala Guggulu", "Triphala-guggulu"),
        ("Mahasankha Bati", "Mahashankha Vati"),
        ("Sanjibani bati", "Sanjivani Vati"),
    ],
)
def test_translit_variants_share_a_key(a: str, b: str) -> None:
    assert translit_key(a) == translit_key(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [("Triphala Churna", "Trikatu Churna"), ("Chandraprabha Vati", "Chandrakanti Ras")],
)
def test_distinct_names_keep_distinct_keys(a: str, b: str) -> None:
    assert translit_key(a) != translit_key(b)


def test_strip_diacritics() -> None:
    assert strip_diacritics("Śrī Bāhuśāla Guḍa") == "Sri Bahusala Guda"


def test_species_key() -> None:
    assert species_key("Terminalia CHEBULA Retz.") == "terminalia chebula"
    assert species_key("Lagerstroemia speciosa(l.) Pers.") == "lagerstroemia speciosa"


def test_registry_is_stable_and_append_only(tmp_path: Path) -> None:
    path = tmp_path / "ids.csv"
    reg = IdRegistry(path)
    a = reg.get_or_create("plant", "centella asiatica")
    b = reg.get_or_create("plant", "azadirachta indica")
    d = reg.get_or_create("disease", "pandu")
    assert (a, b, d) == ("P0001", "P0002", "D0001")
    assert reg.get_or_create("plant", "centella asiatica") == a
    assert reg.save() == 3

    reg2 = IdRegistry(path)  # a rebuild in a different order keeps old ids
    assert reg2.get_or_create("plant", "azadirachta indica") == "P0002"
    assert reg2.get_or_create("plant", "moringa oleifera") == "P0003"
    reg2.save()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "id,kind,key" and len(lines) == 5


def test_registry_rejects_bad_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        IdRegistry(tmp_path / "ids.csv").get_or_create("herb", "x")


def test_config_paths_are_repo_relative() -> None:
    cfg = load_config(root=REPO)
    assert cfg.source("BD_TG").page_offset == 1
    assert cfg.source("MPBD").kind == "csv"
    for spec in cfg.sources.values():
        assert spec.path.is_relative_to(REPO)
