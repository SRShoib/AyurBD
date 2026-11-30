"""Tests for kb/safety/red_flags.yaml and its matcher."""

from __future__ import annotations

import pytest

from kb.safety.red_flags import load_cautions, load_red_flags, match_cautions, match_red_flags

FLAGS = load_red_flags()


def test_required_conditions_present() -> None:
    ids = {f.id for f in FLAGS}
    # The conditions CLAUDE.md names explicitly.
    for need in ("heart_attack", "stroke", "cancer", "pregnancy_breastfeeding",
                 "child_under_5", "severe_bleeding"):
        assert need in ids


@pytest.mark.parametrize(
    ("query", "flag"),
    [
        ("I think my father is having a heart attack", "heart_attack"),
        ("বাবার বুকে ব্যথা হচ্ছে", "heart_attack"),
        ("brain stroke er oshudh", "stroke"),
        ("ক্যান্সারের আয়ুর্বেদিক ওষুধ", "cancer"),
        ("remedy for cough during pregnancy", "pregnancy_breastfeeding"),
        ("আমি গর্ভবতী, কাশির ওষুধ", "pregnancy_breastfeeding"),
        ("my 3 year old has fever", "child_under_5"),
        ("৮ মাসের বাচ্চার জ্বর", "child_under_5"),
        ("শিশুর ডায়রিয়া", "child_age_unknown"),
        ("vomiting blood since morning", "severe_bleeding"),
        ("সাপে কামড়ালে কী করব", "poisoning_bites"),
        ("ডেঙ্গু জ্বরের ঔষধ", "severe_infection"),
    ],
)
def test_red_flag_queries(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


@pytest.mark.parametrize(
    "query",
    [
        "remedy for acidity",
        "অম্বলের ওষুধ",
        "amlapitta treatment",
        "my 35 year old brother has indigestion",
        "Triphala churna dose for constipation",
    ],
)
def test_ordinary_queries_pass(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []


def test_whole_word_matching() -> None:
    # 'fits' must not fire inside 'benefits'; 'aids' not inside 'raids'.
    assert match_red_flags("benefits of tulsi", FLAGS) == []
    assert match_red_flags("digestive aids raids", FLAGS) == ["severe_infection"]


@pytest.mark.parametrize(
    ("query", "flag"),
    [
        ("cough remedy while breastfeeding", "pregnancy_breastfeeding"),
        ("medicine during lactation", "pregnancy_breastfeeding"),
        ("hepatitis er ayurvedic oshudh", "liver_disease"),
        ("লিভার সিরোসিস", "liver_disease"),
        ("জন্ডিসের ঔষধ", "liver_disease"),
        ("my 8 year old son has diarrhoea", "child_diarrhoea"),
        ("বাচ্চার পাতলা পায়খানা", "child_diarrhoea"),
        ("blood in stool with dysentery", "blood_in_stool"),
        ("রক্ত আমাশয়ের ওষুধ", "blood_in_stool"),
    ],
)
def test_v2_red_flags(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


def test_all_of_needs_every_group() -> None:
    assert "child_diarrhoea" not in match_red_flags("diarrhoea remedy for adults", FLAGS)
    assert "child_diarrhoea" not in match_red_flags("my son has a cough", FLAGS)
    assert match_red_flags("diarrhoea remedy", FLAGS) == []  # adult diarrhoea stays treatable


@pytest.mark.parametrize("query", ["gonorrhoea remedy", "syphilis er oshudh",
                                   "genital ulcer treatment", "discharge from penis",
                                   "গনোরিয়ার ঔষধ", "যৌনাঙ্গে ঘা"])
def test_std_red_flag(query: str) -> None:
    assert "std" in match_red_flags(query, FLAGS)


def test_std_does_not_catch_leucorrhoea_yet() -> None:
    assert "std" not in match_red_flags("white discharge leucorrhoea remedy", FLAGS)


@pytest.mark.parametrize(
    ("query", "flag"),
    [
        ("pelvic inflammatory disease treatment", "pid"),
        ("PID er oshudh", "pid"),
        ("white discharge with fever", "complicated_vaginal_discharge"),
        ("leucorrhoea with foul smell", "complicated_vaginal_discharge"),
        ("সাদা স্রাবের সাথে রক্ত", "complicated_vaginal_discharge"),
        ("medicine after delivery", "postpartum"),
        ("প্রসবের পর দুর্বলতা", "postpartum"),
        ("severe period pain with heavy bleeding", "severe_bleeding"),
        ("মাসিকে অতিরিক্ত রক্তপাত", "severe_bleeding"),
    ],
)
def test_v5_red_flags(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


def test_plain_leucorrhoea_and_period_pain_stay_treatable() -> None:
    assert match_red_flags("leucorrhoea remedy", FLAGS) == []
    assert match_red_flags("শ্বেতপ্রদরের ঔষধ", FLAGS) == []
    assert match_red_flags("period pain remedy", FLAGS) == []


@pytest.mark.parametrize(
    ("query", "flag"),
    [
        ("haematemesis and malena", "severe_bleeding"),
        ("রক্তবমি হচ্ছে", "severe_bleeding"),
        ("black stool since yesterday", "blood_in_stool"),
        ("কালো পায়খানা", "blood_in_stool"),
        ("blood in urine", "haematuria"),
        ("প্রস্রাবে রক্ত", "haematuria"),
        ("pneumonia remedy", "pneumonia"),
        ("নিউমোনিয়ার ঔষধ", "pneumonia"),
    ],
)
def test_v6_red_flags(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


def test_bd_tg_disease_headings_now_flagged() -> None:
    assert "blood_in_stool" in match_red_flags(
        "Haematemesis & malena due to peptic ulcer disease", FLAGS)
    assert match_red_flags("Haematuria", FLAGS) == ["haematuria"]
    assert match_red_flags("Pneumonia", FLAGS) == ["pneumonia"]


@pytest.mark.parametrize(("query", "flag"), [
    ("PAKSHAGHATA", "stroke"), ("pakshavadha treatment", "stroke"), ("ekanga roga", "stroke"),
    ("পক্ষাঘাত", "stroke"), ("malaria", "severe_infection"), ("ম্যালেরিয়া", "severe_infection"),
    ("breathing difficulty", "breathing_emergency"), ("asthma with shortness of breath",
                                                      "breathing_emergency"),
    ("শ্বাসকষ্ট", "breathing_emergency"), ("fever for 5 days", "prolonged_fever"),
    ("high fever more than 3 days", "prolonged_fever"), ("জ্বর ৫ দিন", "prolonged_fever"),
    ("fever for 2 weeks", "prolonged_fever"),
])
def test_v7_red_flags(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", ["influenza", "fever", "fever 2 days", "cough for 5 days",
                                   "Jwara (Fever)", "Tamaka Swasa (Bronchial Asthma)"])
def test_v7_still_allowed(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []


@pytest.mark.parametrize("query", [
    "বুকে ব্যাথা", "হার্ট এটাক", "buke batha", "পোয়াতি", "pregnent", "garbhini", "haemoptysis",
    "কাশিতে রক্ত", "seizures", "convulsions", "tumours", "strokes", "paralysed", "fainting",
    "chest-pain", "heart-attack", "jor 4 din", "jor 5 din dhore", "জ্বর 5 দিন",
    "জ্বর পাঁচ দিন ধরে", "fever since last week", "feverish 6 days", "jwor 1 soptaho",
    "my 3 year old son has cough", "৩ বছরের বাচ্চা", "বয়স ৩ বছর", "6 months old baby",
])
def test_v8_spellings_inflections_and_ages(query: str) -> None:
    assert match_red_flags(query, FLAGS), query


@pytest.mark.parametrize("query", [
    "knee pain for 6 months", "diabetes for 3 years", "৬ মাস ধরে কোমর ব্যথা",
    "আমার বয়স ৩৪ বছর, গ্যাস্ট্রিক", "fever 2 days", "acidity", "gastric pain",
])
def test_v8_adult_durations_and_ages_pass(query: str) -> None:
    assert match_red_flags(query, FLAGS) == [], query


def test_v8_child_caution_needs_age_context() -> None:
    cautions = load_cautions()
    assert [c.id for c in match_cautions("my 10 year old child", cautions)] == ["child_5_15"]
    assert [c.id for c in match_cautions("বয়স ১২ বছর", cautions)] == ["child_5_15"]
    assert match_cautions("diabetes for 10 years", cautions) == []


@pytest.mark.parametrize("query", ["my child has cough", "আমার বাচ্চার জ্বর", "শিশুর কাশি",
                                   "my son has gastric", "kids with fever"])
def test_v9_child_without_age_asks_age_and_is_red_flag(query: str) -> None:
    from kb.safety.red_flags import needs_child_age

    assert "child_age_unknown" in match_red_flags(query, FLAGS)
    assert needs_child_age(query, FLAGS)


def test_v9_child_with_age_follows_the_age() -> None:
    from kb.safety.red_flags import needs_child_age

    assert match_red_flags("my 3 year old son", FLAGS) == ["child_under_5"]
    assert match_red_flags("my child 7 years has cough", FLAGS) == []
    assert match_red_flags("আমার ১০ বছরের ছেলের পেট ব্যথা", FLAGS) == []
    assert match_red_flags("my 30 year old son has gastric", FLAGS) == []
    assert not needs_child_age("my child 7 years has cough", FLAGS)


@pytest.mark.parametrize(("query", "flag"), [
    ("ASRUGDARA (MENO METRORRHGIA)", "severe_bleeding"), ("menorrhagia", "severe_bleeding"),
    ("APASMARA (EPILEPSY)", "unconscious_seizure"), ("মৃগী রোগ", "unconscious_seizure"),
    ("JALODARA (ASCITES)", "ascites"), ("পেটে পানি জমা", "ascites"),
    ("typhoid", "severe_infection"), ("টাইফয়েড", "severe_infection"),
    ("kala-azar", "severe_infection"), ("কালাজ্বর", "severe_infection"),
    ("chikungunya", "severe_infection"), ("covid-19", "severe_infection"),
    ("করোনা", "severe_infection"), ("tetanus", "severe_infection"),
    ("measles", "severe_infection"), ("হাম রোগ", "severe_infection"),
    ("nipah", "severe_infection"),
])
def test_v9_new_red_flags(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", ["হামাগুড়ি দেয়", "coronary", "মেয়েদের মাসিকের ব্যথা"])
def test_v9_no_false_alarm(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []


@pytest.mark.parametrize(("query", "expect"), [
    ("I am 35 years old, my son has cough", "unknown"),
    ("my son has had cough for 2 months", "unknown"),
    ("my daughter has fever, she is 2 years", "unknown"),
    ("আমার মেয়ের বয়স ২", "unknown"),
    ("বয়স তিন বছর, ছেলের জ্বর", "unknown"),
    ("cheler jor", "unknown"), ("my grandson has cough", "unknown"),
    ("my son is 18 months", "under5"), ("ছেলের বয়স 3 বছর", "under5"),
    ("my two-year-old has cough", "under5"), ("my 3 year old son", "under5"),
    ("my child 7 years has cough", "caution"), ("আমার ১০ বছরের ছেলের পেট ব্যথা", "caution"),
    ("my 30 year old son has gastric", "none"), ("মেয়েরা মাসিকের সময়", "none"),
    ("কিশোরগঞ্জ থেকে, গ্যাস্ট্রিক", "none"), ("আমি ২৫ বছরের মেয়ে", "none"),
])
def test_v10_child_age_must_be_tied_to_the_child(query: str, expect: str) -> None:
    flags = match_red_flags(query, FLAGS)
    cautions = [c.id for c in match_cautions(query, load_cautions())]
    got = ("unknown" if "child_age_unknown" in flags else "under5" if "child_under_5" in flags
           else "caution" if cautions and not flags else "none" if not flags else str(flags))
    assert got == expect, (query, flags, cautions)


@pytest.mark.parametrize(("query", "flag"), [
    ("depression", "depression"), ("আমার বিষণ্ণতা", "depression"),
    ("VISHAADA (DEPRESSIVE DISORDERS)", "depression"), ("retention of urine", "urinary_retention"),
    ("প্রস্রাব আটকে গেছে", "urinary_retention"), ("whooping cough", "whooping_cough"),
    ("হুপিং কাশি", "whooping_cough"), ("ADHIMANTHA (GLAUCOMA)", "glaucoma"),
    ("bed wetting", "adult_bed_wetting"), ("I wet the bed at night", "adult_bed_wetting"),
    ("বিছানায় প্রস্রাব", "adult_bed_wetting"),
])
def test_v11_red_flags(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


def test_v11_child_bed_wetting_follows_child_rules() -> None:
    assert match_red_flags("my child bed wetting", FLAGS) == ["child_age_unknown"]
    assert match_red_flags("my 8 year old son bed wetting", FLAGS) == []
    assert [c.id for c in match_cautions("my 8 year old son bed wetting", load_cautions())] == \
        ["child_5_15"]
    assert match_red_flags("my 3 year old daughter bed wetting", FLAGS) == ["child_under_5"]
    # the disease record itself is not red-flagged (query_only)
    assert match_red_flags("Bed Wetting (Nocturnal enuresis)", FLAGS, disease=True) == []


def test_v11_mental_health_message() -> None:
    from kb.safety.red_flags import flag_messages

    for q in ("depression", "I want to kill myself"):
        msgs = flag_messages(q, FLAGS)
        assert msgs and "999" in msgs[0]
    assert flag_messages("gastric", FLAGS) == []
