"""Tests for kb/extract/bijoy.py and kb/extract/sources/apb.py."""

from __future__ import annotations

import pytest

from kb.extract.bijoy import bijoy_to_unicode, convert
from kb.extract.sources.apb import parse_bangla, parse_parts, split_monographs


@pytest.mark.parametrize(
    ("bijoy", "unicode"),
    [
        ("fvs", "ভাং"),
        ("AvMi", "আগর"),
        ("‡LRyi", "খেজুর"),  # prefix e-kar moved after the consonant
        ("wbg©jx", "নির্মলী"),  # reph moved before the cluster, i-kar after
        ("gye©v", "মুর্বা"),
        ("‡R¨vwZlgwZ", "জ্যোতিষমতি"),  # e-kar + aa-kar -> o-kar around ya-phala
        ("†cu‡c", "পেঁপে"),
        ("i³P›`b", "রক্তচন্দন"),
        ("RxešÍx", "জীবন্তী"),
        ("ÿxiæB", "ক্ষীরুই"),
        ("BD‡KwjÞvm", "ইউকেলিপ্টাস"),
        ("A¤ø‡eZm", "অম্লবেতস"),
        ("cÙKvô", "পদ্মকাষ্ঠ"),
        ("DjU PÛvj", "উলট চণ্ডাল"),
        ("‰kevj", "শৈবাল"),
        ("K‡qZ‡ej", "কয়েতবেল"),  # vowel sign after a nukta consonant
        ("‡Nvovwbg", "ঘোড়ানিম"),
        ("wcÖqs½y", "প্রিয়ংঙ্গু"),  # copied as encoded (ং + ঙ্গ)
    ],
)
def test_bijoy_to_unicode(bijoy: str, unicode: str) -> None:
    assert bijoy_to_unicode(bijoy) == unicode


def test_convert_reports_problems() -> None:
    assert convert("fvs") == ("ভাং", [])
    _, problems = convert("‡KvwKjv&ÿ")
    assert "hasanta after vowel sign" in problems


def test_parse_bangla() -> None:
    assert parse_bangla("fvs (Bang), Ganja, Sidhi") == (["ভাং"], ["Bang", "Ganja", "Sidhi"], [])
    assert parse_bangla("MRwccyj (Gajapipul) Gajapeepal") == (
        ["গজপিপুল"], ["Gajapipul", "Gajapeepal"], [])
    assert parse_bangla("UMi/Pv‡gjx (Togor/Chameli)")[0] == ["টগর", "চামেলী"]


def test_parse_parts() -> None:
    assert parse_parts("Leaves and root bark.") == ["leaves", "root bark"]
    assert parse_parts("Fruit, Seeds") == ["fruit", "seeds"]


LINES = [
    (14, 2, "Preface text ends here"),
    (15, 3, "                         Bang"),
    (15, 3, "Botanical Name: Cannabis sativa Linn."),
    (15, 3, "Family: Cannabaceae"),
    (15, 3, "Synonyms:"),
    (15, 3, "   Bangla: fvs (Bang), Ganja, Sidhi"),
    (15, 3, "   Sanskrit: Vijaya, Bhang, Madani,"),
    (15, 3, "   Ganja"),
    (15, 3, "   English: Cannabis, Hemp"),
    (15, 3, " Plant Descriptions"),
    (15, 3, "  Macroscopic Description: Leaves palmately compound,"),
    (16, 4, "  leaflets linear, lanceolate."),
    (16, 4, "Precautions should be taken with this text line, which is not a heading."),
    (16, 4, "Part Used: Leaves and flowering tops"),
    (16, 4, "Posology: 1-3 gm per day."),
    (16, 4, "                         Kakrol"),
    (16, 4, "Botanical Name: Momordica dioica Roxb."),
    (16, 4, "Vernacular name:"),
    (16, 4, "   Bangla                     : KvKiæj (Kakrol)"),
    (17, 5, "Therapeutic Usages: Fever."),
]


def test_split_monographs_sections_pages_and_synonyms() -> None:
    monos = split_monographs(LINES)
    assert [m.title for m in monos] == ["Bang", "Kakrol"]
    bang = monos[0]
    assert bang.page == 3 and bang.sections["Family"].text == "Cannabaceae"
    assert bang.synonyms["Sanskrit"] == "Vijaya, Bhang, Madani, Ganja"  # wrapped line joined
    macro = bang.sections["Macroscopic Description"]
    assert macro.page == 3 and macro.text.endswith("lanceolate. Precautions should be taken "
                                                   "with this text line, which is not a heading.")
    assert "Precautions" not in bang.sections
    assert bang.sections["Part Used"].page == 4
    assert bang.sections["Posology"].text == "1-3 gm per day."
    assert "Kakrol" not in bang.sections["Posology"].text  # next title not swallowed
    kak = monos[1]
    assert kak.synonyms["Bangla"] == "KvKiæj (Kakrol)"  # 'Vernacular name' = Synonyms
    assert kak.sections["Therapeutic Usages"].page == 5


def test_parts_drop_captions_articles_and_clauses() -> None:
    from kb.extract.sources.apb import _FIGURE, parse_parts

    assert parse_parts("Fruit, Leaves, Root Fig. Momordica dioica Roxb. ex Willd") == \
        ["fruit", "leaves", "root"]
    assert parse_parts("The whole plant, roots, seeds, and ashes of the plant are "
                       "extensively used") == ["whole plant", "roots", "seeds", "ashes"]
    assert _FIGURE.match("    Fig. Momordica dioica Roxb. ex Willd.")
    assert _FIGURE.match("Fig. 3 Leaf")
    assert not _FIGURE.match("Figs are eaten")


def test_safety_sections_become_contraindications() -> None:
    from kb.extract.sources.apb import Monograph, Section, safety_sections

    m = Monograph("Jafran", 50, 62)
    m.sections["Precautions"] = Section("Precautions", "Do not use in a high dose.", 50, 62)
    m.sections["Pregnancy and lactation"] = Section("Pregnancy and lactation",
                                                    "Do not take in pregnancy.", 51, 63)
    out = safety_sections(m, "APB_BD_V4")
    assert [(s.text, s.page) for s in out] == [
        ("Precautions: Do not use in a high dose.", 50),
        ("Pregnancy and lactation: Do not take in pregnancy.", 51)]
