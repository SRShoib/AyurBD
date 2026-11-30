"""Tests for kb/extract/sources/afi.py."""

from __future__ import annotations

from kb.extract.sources.afi import CLASSES, item_type, parse_items
from kb.schema import FormulationType

TEXT = """ Sl.
 No  Class of the Formulation    Name of the Formulation
 1.                           1 : 1 Drākṣāsava
 2.    1. Āsava and Ariṣṭa        1 : 2 Punarnavādyariṣṭa
 10.                          3 : 5 Pūga Khaṇḍa (Aparaḥ)
44.  7. Cūrṇa                 7 : 1 Agnimukha Cūrṇa45.  7 : 2 Aśvagandhādi Cūrṇa
"""


def test_parse_items_including_two_per_line() -> None:
    assert parse_items(TEXT) == [
        (1, 1, "Drākṣāsava"),
        (1, 2, "Punarnavādyariṣṭa"),
        (3, 5, "Pūga Khaṇḍa (Aparaḥ)"),
        (7, 1, "Agnimukha Cūrṇa"),
        (7, 2, "Aśvagandhādi Cūrṇa"),
    ]


def test_item_type() -> None:
    assert item_type(1, "Drākṣāsava") is FormulationType.asava
    assert item_type(1, "Punarnavādyariṣṭa") is FormulationType.arishta
    assert item_type(7, "Agnimukha Cūrṇa") is FormulationType.churna
    assert len(CLASSES) == 17
