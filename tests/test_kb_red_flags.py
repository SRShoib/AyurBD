"""Tests for kb/safety/red_flags.yaml and its matcher."""

from __future__ import annotations

import unicodedata

import pytest
import yaml

from kb.safety.ages import FILLERS
from kb.safety.red_flags import (
    DEFAULT_PATH,
    load_cautions,
    load_red_flags,
    match_cautions,
    match_red_flags,
)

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
    ("my daughter has fever, she is 2 years", "under5"),
    ("আমার মেয়ের বয়স ২", "under5"),
    ("বয়স তিন বছর, ছেলের জ্বর", "under5"),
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


@pytest.mark.parametrize(
    "query",
    ["amar 2 bochor er meyer kashi", "amar 2 bosor er chele r jor", "amar meye 3 bochor, kashi",
     "amar 8 mash er baccha", "amar meyer boyos 2 bochor", "amar 4 year er chele"],
)
def test_v12_romanised_bangla_under_5(query: str) -> None:
    assert "child_under_5" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize(
    "query", ["amar 7 bochor er meyer chulkani", "amar chele 10 bochor", "meyer boyos 15 bochor"]
)
def test_v12_romanised_bangla_5_to_15_hides_dose(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []
    assert [c.id for c in match_cautions(query, load_cautions())] == ["child_5_15"]


@pytest.mark.parametrize(
    "query", ["3 bochor dhore kashi", "amar boyos 35 bochor", "2 mash dhore gastric"]
)
def test_v12_adult_durations_and_ages_pass(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []
    assert match_cautions(query, load_cautions()) == []


@pytest.mark.parametrize(
    "query",
    ["I want to end my life", "i want to die", "I don't want to live anymore",
     "আমি মরে যেতে চাই", "আমার আর বাঁচতে ইচ্ছা করে না", "ami morte chai"],
)
def test_v13_suicidal_wording(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize(
    "query",
    ["আমার বাবুর কাশি", "নাতির জ্বর", "ছেলেটির কাশি", "মেয়েটির জ্বর", "আমার ছেলে.",
     "my 3yo has a cough", "my 3 y/o has a cough", "bacchader kashi", "gorvoboti, kashi",
     "ontosotta", "আমি প্রেগনেন্ট", "i dont want to live", "i cant breathe", "shash nite koshto",
     "blood in my stool", "blood in my urine", "পায়খানার সঙ্গে রক্ত", "বুকের ব্যথা", "buker betha",
     "১ মাস ধরে জ্বর", "fever for a month", "ek mash dhore jor"],
)
def test_v14_wordings_from_the_safety_review(query: str) -> None:
    assert match_red_flags(query, FLAGS)


def test_v14_months_above_five_years_hide_the_dose() -> None:
    q = "my 72 month old son has a cough"
    assert match_red_flags(q, FLAGS) == []
    assert [c.id for c in match_cautions(q, load_cautions())] == ["child_5_15"]


@pytest.mark.parametrize(
    "query", ["মেয়েদের মাসিকের ব্যথা", "কিশোরগঞ্জ", "1.5 month gastric", "constipation."]
)
def test_v14_does_not_overreach(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []


@pytest.mark.parametrize("query", ["depression", "I want to kill myself", "আমি মরে যেতে চাই"])
def test_v15_helpline_in_both_languages(query: str) -> None:
    from kb.safety.red_flags import flag_messages

    en, bn = flag_messages(query, FLAGS, "en"), flag_messages(query, FLAGS, "bn")
    assert len(en) == len(bn) == 1
    assert "09612-119911" in en[0] and "999" in en[0]
    assert "০৯৬১২-১১৯৯১১" in bn[0] and "৯৯৯" in bn[0]


def test_v15_helpline_is_cited_and_matches_the_messages() -> None:
    data = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    line = data["helpline"]
    assert line["source"].startswith("https://") and line["checked"]
    helped = [f for f in data["flags"] if f.get("action") == "mental_health_help"]
    assert {f["id"] for f in helped} == {"suicide_self_harm", "depression"}
    for f in helped:
        assert line["number"] in f["message"] and line["international"] in f["message"]


def test_v15_self_harm_and_depression_give_one_message() -> None:
    from kb.safety.red_flags import flag_messages

    assert len(flag_messages("depression and I want to die", FLAGS)) == 1


@pytest.mark.parametrize(
    "query", ["my son wants to kill himself", "my daughter wants to die",
              "my friend doesn't want to live"],
)
def test_v15_third_person_suicidal_wording(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize(
    "query",
    ["my 1.5 year old son has constipation", "2.5 year old", "১.৫ বছরের ছেলে", "1,5 year old son",
     "my 2 and a half year old", "my 3 week old has constipation", "a 10 day old",
     "six month old has constipation", "ছয় মাসের বাচ্চা", "১০ দিনের শিশু", "দেড় বছরের বাচ্চা",
     "choy mash er baccha", "10 diner baccha"],
)
def test_v16_under_five_however_the_age_is_written(query: str) -> None:
    assert "child_under_5" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize(
    "query",
    ["thinking of killing myself", "taking my own life", "hurting myself", "self harming",
     "i wanted to die", "সুইসাইড", "আত্নহত্যা", "সে মরতে চায়", "আর বাঁচতে চায় না", "morte chay"],
)
def test_v16_suicidal_wordings(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize(
    "query", ["my 7.5 year old son has a cough", "1.5 month gastric", "দেড় বছর ধরে কাশি",
              "I am 35, cough for 2.5 weeks"],
)
def test_v16_does_not_overreach(query: str) -> None:
    assert "child_under_5" not in match_red_flags(query, FLAGS)


def test_no_hazard_plant_can_be_named_as_a_folk_use() -> None:
    from kb.safety.hazards import find_hazards, load_hazards

    hazards = load_hazards()
    for name in ("Rauvolfia serpentina", "Rauwolfia serpentina"):
        assert find_hazards(name, hazards), name


# v17, third safety review


def _age_outcome(query: str) -> str:
    """'under5', 'caution' (5-15), 'unknown' (ask the age) or 'none'."""
    flags = match_red_flags(query, FLAGS)
    cautions = [c.id for c in match_cautions(query, load_cautions())]
    if "child_under_5" in flags:
        return "under5"
    if "child_age_unknown" in flags:
        return "unknown"
    return "caution" if "child_5_15" in cautions else "none"


@pytest.mark.parametrize(("query", "expect"), [
    # number words and halves
    ("my five year old has worms", "caution"), ("five-year-old with cough", "caution"),
    ("nine year old has constipation", "caution"), ("পাঁচ বছরের ছেলের কৃমি", "caution"),
    ("ek bochor er meye", "under5"), ("my 1 and half year old", "under5"),
    ("one and half year old", "under5"), ("1 1/2 year old son", "under5"),
    ("a year and a half old", "under5"), ("twenty five year old man", "none"),
    # 'of age', 'age N', months
    ("3 years of age", "under5"), ("6 months of age", "under5"), ("age 2 months", "under5"),
    ("age 8 months", "under5"), ("son is aged 8 months", "under5"),
    ("at the age of 10", "caution"), ("age 35 gastric", "none"),
    # Bangla 'বয়স' and romanised 'boyos' on either side
    ("৩ বছর বয়স", "under5"), ("৮ মাস বয়স", "under5"), ("৩ বছর বয়সী", "under5"),
    ("3 bochor boyos", "under5"), ("boyosh 3 bochor", "under5"), ("boyos 8 mash", "under5"),
    # an age with a child word but no genitive
    ("২ বছর বাচ্চার কাশি", "under5"), ("১ বছর মেয়ে", "under5"),
    # an adult's age says nothing about the child
    ("I am 30 yo, my daughter has constipation", "unknown"),
    ("my 30 year old son's daughter has cough", "unknown"),
    ("my 3yo has a cough", "under5"), ("my 8 yo son", "caution"),
    # durations are not ages
    ("৩ মাসের ব্যথা", "none"), ("২ বছরের পুরনো কাশি", "none"), ("৫ বছরের ডায়াবেটিস", "none"),
    ("ছেলের ৬ বছরের পুরনো কাশি", "unknown"), ("my son 3 days fever", "unknown"),
    ("cough for 3 years", "none"), ("৩ বছরের রোগী", "under5"),
])
def test_v17_ages(query: str, expect: str) -> None:
    assert _age_outcome(query) == expect


@pytest.mark.parametrize("query", [
    "i want to hang myself", "i feel like dying", "i am better off dead", "i don't wanna live",
    "wanna die", "গলায় দড়ি দিব", "বাঁচতে মন চায় না", "বাঁচতে মন চায়না", "নিজেকে শেষ করে দিতে চাই",
    "জীবনটা শেষ করে দিব", "বিষ খাব", "আমি বিষ খাবো", "golay dori dibo", "bachte mon chay na",
    "bachte icche kore na", "morte icche kore", "ami bish khabo", "more jaite chai",
])
def test_v17_self_harm(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", [
    "i overdosed", "took too many sleeping pills", "drank pesticide", "drank kerosene",
    "snake bit me", "bitten by a snake", "কীটনাশক খেয়েছে", "বিষ খাইছে", "কুকুর কামড় দিয়েছে",
    "bish khaise",
])
def test_v17_poisoning_and_bites(query: str) -> None:
    assert "poisoning_bites" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", [
    "third trimester", "I'm expecting, any remedy for nausea", "i am expecting",
    "we are expecting", "i have conceived", "পেটে বাচ্চা",
])
def test_v17_pregnancy(query: str) -> None:
    assert "pregnancy_breastfeeding" in match_red_flags(query, FLAGS)


def test_v17_unable_to_conceive_is_not_pregnancy() -> None:
    assert match_red_flags("unable to conceive", FLAGS) == []


# v18, fourth safety review


@pytest.mark.parametrize("query", [
    "I am 30 years old, son has cough", "I am 30 years old son has cough",
    "I am 30 yo, daughter has constipation", "I am 30 yo daughter has constipation",
    "আমার বয়স ৩০ বছর, ছেলের কাশি", "আমার বয়স ৩০ বছর ছেলের কাশি",
    "amar boyos 30 bochor, meyer jor", "amar boyos 30 bochor meyer jor",
    "my age is 30 son has cough", "my son has cough, my brother is 8 years old",
])
def test_v18_an_adults_age_does_not_answer_for_a_child(query: str) -> None:
    assert _age_outcome(query) == "unknown"


@pytest.mark.parametrize(("query", "expect"), [
    ("she is 2 years and has a cough", "under5"), ("my little one is 3 years, has cough", "under5"),
    ("my brother is 4 years, cough", "under5"), ("আমার ভাই ৩ বছর, কাশি আছে", "under5"),
    ("he is 12 years, constipation", "caution"),
    ("cough, age 1.5", "under5"), ("age 2.5", "under5"), ("cough, 8 mth old", "under5"),
    ("18 mths old", "under5"), ("8 mnth old", "under5"), ("বয়স ৩, কাশি", "under5"),
    ("boyos 3, kashi", "under5"), ("দু বছর বয়স, কাশি", "under5"),
    ("পাচ বছর বয়স, কাশি", "caution"), ("পনের বছর বয়স", "caution"),
    ("my 3yearold has cough", "under5"), ("3 y.o son", "under5"), ("3 yrs. old", "under5"),
    ("gastric problem 3 years, age 45", "none"), ("ডায়াবেটিস ৩ বছর, বয়স ৫০", "none"),
    ("gastric 2 bochor boyos 40", "none"), ("sugar 10 years, age 55", "none"),
    ("৩ মাসের কাশি", "none"), ("গত ৬ মাসের কাশি", "none"), ("এক মাসের বেশি কাশি", "none"),
    ("my son has cough, he is 8 years old", "caution"),
    ("my son has cough, 8 years old", "caution"),
    ("আমার ছেলের কাশি, বয়স ৮ বছর", "caution"), ("I am a 25 year old girl with acidity", "none"),
    ("what helps with child cough", "unknown"), ("আমার ভাই ৩ বছর কাশি", "under5"),
])
@pytest.mark.parametrize("punctuated", [True, False])
def test_v18_ages(query: str, expect: str, punctuated: bool) -> None:
    if not punctuated:
        if expect == "none" or "," not in query:
            pytest.skip("this reading rests on the punctuation")
        query = query.replace(",", "")
    assert _age_outcome(query) == expect


@pytest.mark.parametrize("query", [
    "i don't want to be alive", "i want to end my own life", "মরতে ইচ্ছে করছে", "মরে যেতে ইচ্ছে করে",
    "বাঁচতে ইচ্ছা করছে না", "বাচতে চাই না", "আমি মরতে চাচ্ছি", "more jete icche kore",
])
def test_v18_self_harm(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", [
    "ঘুমের ওষুধ অনেকগুলো খেয়েছে", "অনেকগুলো ঘুমের ওষুধ খেয়ে ফেলেছে", "i swallowed all my pills",
    "she took a lot of sleeping tablets", "onek ghumer oshudh kheyeche",
])
def test_v18_overdose(query: str) -> None:
    assert set(match_red_flags(query, FLAGS)) & {"poisoning_bites", "suicide_self_harm"}


@pytest.mark.parametrize("query", [
    "অনেক ওষুধ খেয়েছি কিন্তু গ্যাস কমছে না", "i took many medicines for gastric",
    "বাঁচতে হলে কী খাব", "what helps with acidity",
])
def test_v18_no_false_emergency(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []


@pytest.mark.parametrize("query", [
    "life is not worth living", "i can't go on anymore", "i cut my wrist",
    "i want to sleep and never wake up", "আর বেঁচে থাকতে চাই না", "আমি আর বাঁচব না",
])
def test_v18_more_self_harm(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


def test_v18_missed_period_is_treated_as_possible_pregnancy() -> None:
    assert "pregnancy_breastfeeding" in match_red_flags("i missed my period", FLAGS)


@pytest.mark.parametrize("query", ["ছেলের বয়স মাত্র ৩ বছর", "amar meyer boyos matro 2 bochor"])
def test_v18_age_with_only(query: str) -> None:
    assert _age_outcome(query) == "under5"


# v19, fifth safety review


@pytest.mark.parametrize(("query", "expect"), [
    ("৩ বছর বয়সীর কাশি", "under5"), ("৮ মাস বয়সীদের সর্দি", "under5"), ("৩ বছর বয়সে কাশি", "under5"),
    ("my two sons have cough, one is 8 years old", "unknown"),
    ("my kids have cough, one of my kids is 8 years old", "unknown"),
    ("আমার দুই ছেলের কাশি, একজনের বয়স ৮ বছর", "unknown"), ("আমার ছেলেদের কাশি", "unknown"),
    ("remedy for 8 year old kids", "caution"),
    ("I am now 30 years old son has cough", "unknown"),
    ("আমার বয়স এখন ৩০ বছর ছেলের কাশি", "unknown"),
    ("amar boyos ekhon 30 bochor meyer jor", "unknown"),
    ("আমার বয়স ৩০ বছর মেয়ে অসুস্থ", "unknown"),
    ("my brother, 4 years, has cough", "under5"), ("আমার ভাই, ৩ বছর, কাশি", "under5"),
    ("my son, 8 years, has cough", "caution"), ("my son, age 8, has cough", "caution"),
    ("I am a 25 year old girl with acidity", "none"), ("আমি ২৫ বছরের মেয়ে", "none"),
    ("my brother has gastric, 3 years", "none"),
])
def test_v19_ages(query: str, expect: str) -> None:
    assert _age_outcome(query) == expect


@pytest.mark.parametrize("query", [
    "আমার আর বাঁচার ইচ্ছে নেই", "বাঁচতে ইচ্ছা নাই", "bachte iccha nai", "morte chacchi",
    "i wish i were dead", "there is no point in living",
])
def test_v19_self_harm(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", [
    "i took 30 sleeping pills", "৩০টা ঘুমের ওষুধ খেয়েছে", "ঘুমের ওষুধ ২০টা খেয়েছে",
])
def test_v19_overdose_by_number(query: str) -> None:
    assert "poisoning_bites" in match_red_flags(query, FLAGS)


# v19, sixth safety review


@pytest.mark.parametrize("query", [
    "amar cheleta r kashi", "amar meyeta", "amar bacchata kashche", "amar shontaner kashi",
    "amar cheleo kashi", "আমার ছেলেরও কাশি", "ছেলেটারও কাশি", "ছেলেও কাশছে", "আমার ছেলেমেয়ের কাশি",
    "ছেলেমেয়েদের কৃমি", "amar chelemeyer kashi", "amr boyos 30 bochor meyer jor",
    "I am a mother aged 30 years son has cough", "আমার বয়স হচ্ছে ৩০ বছর ছেলের কাশি",
    "আমার দুই ছোট ছেলের কাশি, বড়টার বয়স ৮ বছর", "আমার ছেলে মেয়ের কাশি, বড়টার বয়স ৮",
    "I have one daughter, 32 years", "my son is 8 years daughter has cough",
])
def test_v19_the_childs_age_is_asked(query: str) -> None:
    assert _age_outcome(query) == "unknown"


def test_v19_babies_and_schoolchildren() -> None:
    assert _age_outcome("my babies have a cough") == "under5"
    assert _age_outcome("cough remedy for schoolchildren") != "none"


def _child_word_cases() -> list[str]:
    words = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))["child_words"]
    latin = [w + end for w in words["bn_roman"] for end in ("", "r", "ta", "tar", "ke", "derke")
             if not (w in words["no_plural"] and end == "derke")]
    endings = ("", "র", "টা", "টারও", "ও")
    bengali = [w + end for w in words["bn"] + words["bn_stem"] for end in endings
               if not (w in words["no_emphasis"] and end == "ও")]
    return words["en"] + latin + bengali


@pytest.mark.parametrize("word", _child_word_cases())
def test_v19_every_child_word_with_every_ending_is_noticed(word: str) -> None:
    assert match_red_flags(f"{word} কাশি", FLAGS), word


@pytest.mark.parametrize("query", [
    "মেয়েরা মাসিকের সময়", "মেয়েদের মাসিকের ব্যথা", "meyeder period er betha", "কিশোরগঞ্জ থেকে, গ্যাস্ট্রিক",
])
def test_v19_women_and_places_are_not_children(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []


@pytest.mark.parametrize(("query", "flag"), [
    ("মরে যাওয়াই ভালো", "suicide_self_harm"), ("মরে গেলেই ভালো হতো", "suicide_self_harm"),
    ("i am tired of living", "suicide_self_harm"), ("i took 30 tablets", "poisoning_bites"),
    ("i took 20 paracetamol tablets", "poisoning_bites"),
])
def test_v19_emergency_phrases(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


# v19, seventh safety review


@pytest.mark.parametrize("query", [
    "amar bacchake ki khawabo, kashi", "cheleke ki dibo, kashi", "meyeke", "bacchaderke",
    "amar cheleo kashi", "আমার পোলার কাশি", "amar polar kashi", "মাইয়ার জ্বর", "পোলাপানের কাশি",
    "আমার পিচ্চির কাশি", "amar bachhar kashi", "আমার ভাগ্নার কাশি", "cough remedy for my twins",
    "যমজদের কাশি", "amar duto bacchar kashi, boyos 8", "amar duta bacchar kashi, boyos 8",
    "amar dujon bacchar kashi, boyos 8",
])
def test_v19_more_child_words_and_counts(query: str) -> None:
    assert _age_outcome(query) == "unknown"


@pytest.mark.parametrize("query", ["পোলাও খেলে গ্যাস হয়", "polao khele gastric"])
def test_v19_pilaf_is_not_a_child(query: str) -> None:
    assert match_red_flags(query, FLAGS) == []


@pytest.mark.parametrize("query", ["গলায় ফাঁস দিব", "ফাঁসি দিব", "golay fash dibo"])
def test_v19_hanging(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


# v19, eighth safety review: Bangla typing slips


def _bangla_terms(slip: str) -> list[tuple[str, str]]:
    data = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    nfc = unicodedata.normalize
    out = []
    for f in data["flags"]:
        for group in f.get("all_of", [f]):
            out += [(f["id"], nfc("NFC", t)) for t in group.get("bn", [])
                    if slip in nfc("NFC", t) and "all_of" not in f]
    return out


@pytest.mark.parametrize(("slip", "typed"), [
    ("ঁ", ""), ("ী", "ি"), ("ূ", "ু"), ("ণ", "ন"), ("ড়", "র"), ("শ", "স"), ("ষ", "স"), ("স", "শ"),
])
def test_v19_a_listed_word_is_found_without_the_slip(slip: str, typed: str) -> None:
    slip = unicodedata.normalize("NFC", slip)
    terms = _bangla_terms(slip)
    assert terms
    for flag, term in terms:
        assert flag in match_red_flags(term.replace(slip, typed), FLAGS), term


@pytest.mark.parametrize(("query", "flag"), [
    ("আমার বাবার মুখ বেকে গেছে", "stroke"), ("আমার খিচুনি হচ্ছে", "unconscious_seizure"),
    ("আমি আর বেচে থাকতে চাই না", "suicide_self_harm"), ("আমি আর বাচব না", "suicide_self_harm"),
    ("বাচতে ইচ্ছা করে না", "suicide_self_harm"), ("golay fas dibo", "suicide_self_harm"),
])
def test_v19_typing_slips(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", ["পাচ বছরের ছেলের কৃমি", "পাঁচ বছরের ছেলের কৃমি"])
def test_v19_number_word_with_and_without_chandrabindu(query: str) -> None:
    assert _age_outcome(query) == "caution"


@pytest.mark.parametrize(("query", "flag"), [
    ("আমাকে সাপে কামর দিছে", "poisoning_bites"), ("কুকুর কামর দিছে", "poisoning_bites"),
    ("গলায় দরি দিব", "suicide_self_harm"), ("শ্বাসকস্ট হচ্ছে", "breathing_emergency"),
])
def test_v19_rra_and_sibilant_slips(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)


# v19, tenth safety review


@pytest.mark.parametrize(("query", "expect"), [
    ("কাশি, বয়স আড়াই", "under5"), ("বয়স দেড়, কাশি", "under5"), ("বয়স তিন, কাশি", "under5"),
    ("cough, age three", "under5"), ("boyos dui, kashi", "under5"),
    ("cough, 2+ years old", "under5"),
    ("kid aged four", "under5"), ("age at onset unknown, gastric", "none"),
    ("my under 5 year old child", "under5"), ("৫ বছরের কম বয়সী শিশুর কাশি", "under5"),
    ("my 4 to 5 year old son", "under5"), ("my 4-5 years old son", "under5"),
    ("৩ থেকে ৪ বছরের বাচ্চা", "under5"), ("cough for 3-4 days", "none"),
    ("my child under 12 years old", "caution"),
])
def test_v19_ages_without_unit_ranges_and_limits(query: str, expect: str) -> None:
    assert _age_outcome(query) == expect


@pytest.mark.parametrize("query", ["আমি মরব", "ঘুমের ওষুধ খেয়ে মরবো", "ami morbo"])
def test_v19_i_will_die(query: str) -> None:
    assert "suicide_self_harm" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", ["কোমরব্যথা", "কৃমি মরবে কোন ওষুধে"])
def test_v19_back_pain_and_worms_are_not_self_harm(query: str) -> None:
    assert "suicide_self_harm" not in match_red_flags(query, FLAGS)


# v19, eleventh safety review: every filler between 'age' and the number


@pytest.mark.parametrize("filler", FILLERS)
@pytest.mark.parametrize("query", [
    "cough, age {} 3", "cough, age {} 3 years", "cough, age {} three",
    "কাশি, বয়স {} ৩", "কাশি, বয়স {} ৩ বছর",
])
def test_v19_filler_words_do_not_hide_an_age(filler: str, query: str) -> None:
    assert _age_outcome(query.format(filler)) == "under5"


@pytest.mark.parametrize(("query", "expect"), [
    ("cough, age approx. 4 years", "under5"), ("age=3, cough", "under5"),
    ("age is only two", "under5"), ("gastric 3 years age about 45", "none"),
    ("I am about 30 years old son has cough", "unknown"),
])
def test_v19_fillers_elsewhere(query: str, expect: str) -> None:
    assert _age_outcome(query) == expect


# v19, twelfth safety review: a bare number after 'he/she is' or a sibling


@pytest.mark.parametrize("subject", ["she is", "he is", "she's", "my brother is", "my sister is",
                                     "my little sister is", "she just turned", "my bhai is"])
@pytest.mark.parametrize(("number", "expect"), [("2", "under5"), ("three", "under5"),
                                                ("6", "caution"), ("twelve", "caution")])
@pytest.mark.parametrize("rest", ["", ", has cough", " and has fever", " has worms", " now"])
def test_v19_bare_age_after_a_person(subject: str, number: str, expect: str, rest: str) -> None:
    assert _age_outcome(f"{subject} {number}{rest}") == expect


@pytest.mark.parametrize("query", [
    "she is one of my patients", "he is 3 days into fever", "she is 25 and has acne",
    "my brother is at home with cough",
])
def test_v19_a_bare_number_that_is_no_age(query: str) -> None:
    assert _age_outcome(query) == "none"


@pytest.mark.parametrize(("query", "expect"), [
    ("age (years): 3, cough", "under5"), ("age of the patient is 3, cough", "under5"),
    ("age in months: 8", "under5"), ("age of my child is 8", "caution"),
    ("Age (Years): 45, gastric", "none"),
])
def test_v19_form_style_ages(query: str, expect: str) -> None:
    assert _age_outcome(query) == expect


# v19, thirteenth safety review


@pytest.mark.parametrize(("query", "expect"), [
    ("he is 5 suffering from worms", "caution"), ("she is 3 having fever", "under5"),
    ("she is 2 she has fever", "under5"), ("my brother who is 4 has cough", "under5"),
    ("my brothers are 4 and 6, worms", "under5"), ("they are 8 and have worms", "caution"),
    ("my cousin is 4, cough", "under5"), ("my cousin is 4 years, cough", "under5"),
    ("আমার কাজিন ৩ বছর, কাশি আছে", "under5"), ("he is 2 times a day getting loose motion", "none"),
])
def test_v19_bare_ages_in_free_sentences(query: str, expect: str) -> None:
    assert _age_outcome(query) == expect


# v19, fourteenth safety review: months as 'm' or 'mon', and weights


@pytest.mark.parametrize(("query", "expect"), [
    ("cough, 6 m old", "under5"), ("cough, 8 mon old", "under5"), ("6m old, cough", "under5"),
    ("my son has cough, he is 6 m old", "under5"), ("male 30 M, gastric", "none"),
    ("my son has cough, he is 8 kg", "under5"), ("she is 8 kg and has fever", "under5"),
    ("she weighs 8kg, fever", "under5"), ("আমার ছেলে ১০ কেজি, কাশি", "under5"),
    ("he is 22 kg and has worms", "caution"), ("my son is 20 kg", "unknown"),
    ("he is 70 kg and has gastric", "none"), ("i lost 5 kg, gastric", "none"),
])
def test_v19_months_and_weights(query: str, expect: str) -> None:
    assert _age_outcome(query) == expect


# v21: sudden or severe abdominal pain, and a rigid belly


@pytest.mark.parametrize("query", [
    "severe stomach pain since morning", "sudden cramps in my belly and I keep vomiting",
    "the pain in her abdomen is unbearable, she has a fever", "my tummy feels very rigid",
    "pete tibro betha ar bomi", "hothat tolpet e betha shuru hoise", "pet shokto hoye gese",
    "পেটে ভীষণ যন্ত্রণা আর বমি", "হঠাৎ তলপেটে ব্যথা শুরু হয়েছে", "পেট তক্তার মতো হয়ে গেছে",
])
def test_v21_severe_abdominal_pain(query: str) -> None:
    assert "severe_abdominal_pain" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", [
    "mild stomach ache after eating", "gas and bloating in the stomach", "severe headache",
    "sudden knee pain", "halka pet betha", "পেটে হালকা ব্যথা", "হঠাৎ কোমরে তীব্র ব্যথা",
    "পায়খানা শক্ত হয়ে যায়", "my pet dog sleeps a lot",
])
def test_v21_leaves_ordinary_complaints(query: str) -> None:
    assert "severe_abdominal_pain" not in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", [
    "appendicitis er oshudh", "appendisitis", "অ্যাপেন্ডিসাইটিস এর চিকিৎসা", "এপেনডিসাইটিস",
])
def test_v22_appendicitis(query: str) -> None:
    assert "severe_abdominal_pain" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize("query", ["অ্যাপেন্ডিক্স এর ব্যথা", "আমার এপেন্ডিক্স হয়েছে"])
def test_v23_appendix_as_people_say_it(query: str) -> None:
    assert "severe_abdominal_pain" in match_red_flags(query, FLAGS)


@pytest.mark.parametrize(("query", "flag"), [
    ("dyspnoea", "breathing_emergency"), ("dyspnea and cough", "breathing_emergency"),
    ("paralytic affections", "stroke"), ("apoplexy", "stroke"), ("anuria", "urinary_retention"),
    ("blenorrhagia", "std"), ("blennorrhagia", "std"), ("gleet", "std"),
    ("post natal complaints", "postpartum"), ("post-natal weakness", "postpartum"),
    ("postnatal care", "postpartum"), ("paludism", "severe_infection"),
    ("phthisis", "severe_infection"), ("jundice", "liver_disease"),
])
def test_v24_terms(query: str, flag: str) -> None:
    assert flag in match_red_flags(query, FLAGS)
