# ruff: noqa: E501  (long verbatim source quotes)
"""Generate kb/safety/hazards.yaml from source text; every quote is asserted verbatim.

The entries below are curated by hand (which statement counts, which aliases), but every
quote is checked against the staged APB/KOSHA text or the BD_TG transcript before writing.
Usage: python -m kb.safety.make_hazards  (run from the repo root after the staging files exist)
"""
import json
import sys

import yaml

sys.stdout.reconfigure(encoding="utf-8")
apb = {}
for v in ("APB_BD_V4", "APB_BD_V5"):
    for line in open(f"data/processed/kb/staging/{v}.jsonl", encoding="utf-8"):
        x = json.loads(line)
        apb[(v, x["record"]["scientific_name"])] = x
kosha = json.load(open("data/raw/kb/Bhaishajya-Kalpana-Kosha.json", encoding="utf-8"))
tg32 = json.load(open("data/processed/kb/raw/BD_TG/transcribed/p0032.json", encoding="utf-8"))


def apb_ev(v, sci, sec, quote):
    s = apb[(v, sci)]["aux"]["sections"][sec]
    assert quote in s["text"], (sci, sec, quote)
    return {"source_id": v, "page": s["page"], "raw_text_ref": f"{v}/p{s['pdf_page']:04d}",
            "section": sec, "quote": quote}


def kosha_ev(i, quote):
    assert quote in json.dumps(kosha[i], ensure_ascii=False), (i, quote)
    return {"source_id": "KOSHA", "page": None, "raw_text_ref": f"KOSHA#{i}",
            "section": kosha[i]["name"], "quote": quote}


def mpbd_ref(sci):
    """Where MPBD lists a plant (not evidence: MPBD is not an allowed source)."""
    for line in open("data/processed/kb/staging/MPBD.jsonl", encoding="utf-8"):
        r = json.loads(line)["record"]
        if r["scientific_name"] == sci:
            return r["sources"][0]["raw_text_ref"]
    raise KeyError(sci)


def names(v, sci, drop=()):
    r = apb[(v, sci)]["record"]
    out = [sci] + r["names_bangla"] + r["names_sanskrit"] + r["names_english"]
    return [n for n in dict.fromkeys(out) if n not in drop]


toxic = [
    {"id": "abrus_precatorius", "scientific_name": "Abrus precatorius", "part": "seed",
     "aliases": names("APB_BD_V4", "Abrus precatorius") + ["Kuch"],
     "evidence": [
         apb_ev("APB_BD_V4", "Abrus precatorius", "Macroscopic Description",
                "characteristic toxic red seeds"),
         apb_ev("APB_BD_V4", "Abrus precatorius", "Adverse Effects",
                "Abrus poisoning generally causes severe vomiting and abdominal pain, bloody "
                "diarrhea, convulsions")],
     "note": "Alias 'Kuch': BD_TG pdf 31 prints 'Kuch (Abrus precatorius)'."},
    {"id": "aconitum_ferox", "scientific_name": "Aconitum ferox", "part": "all parts",
     "aliases": names("APB_BD_V4", "Aconitum ferox", drop=("Amra",)),
     "evidence": [
         apb_ev("APB_BD_V4", "Aconitum ferox", "General Description",
                "All parts of the plants are poisonous"),
         apb_ev("APB_BD_V4", "Aconitum ferox", "Contraindications",
                "This is a very poisonous plant and should only be used with extreme caution and "
                "under the supervision of a qualified practitioner")],
     "note": "Printed Sanskrit synonym 'Amra' is not used for matching (it would match unrelated "
             "names)."},
    {"id": "gloriosa_superba", "scientific_name": "Gloriosa superba", "part": "plant",
     "aliases": names("APB_BD_V4", "Gloriosa superba"),
     "evidence": [apb_ev("APB_BD_V4", "Gloriosa superba", "General Description",
                         "It is one of the seven minor poisons")]},
    {"id": "citrullus_colocynthis", "scientific_name": "Citrullus colocynthis",
     "part": "fruit (internal use)", "aliases": names("APB_BD_V5", "Citrullus colocynthis"),
     "evidence": [
         apb_ev("APB_BD_V5", "Citrullus colocynthis", "Adverse Effects",
                "The drug is severely poisonous"),
         apb_ev("APB_BD_V5", "Citrullus colocynthis", "Contraindications",
                "Internally it is poisonous and need to purify before oral use")]},
    {"id": "colchicum_luteum", "scientific_name": "Colchicum luteum", "part": "all parts",
     "aliases": names("APB_BD_V5", "Colchicum luteum"),
     "evidence": [apb_ev("APB_BD_V5", "Colchicum luteum", "Precautions",
                         "Suranjan is included in list of poisonous plants")]},
    {"id": "strychnos_nux_vomica", "scientific_name": "Strychnos nux-vomica", "part": "seed (beej)",
     "aliases": ["Strychnos nux-vomica", "Kuchila"],
     "evidence": [{"source_id": "BD_TG", "page": 33, "raw_text_ref": "BD_TG/p0032",
                   "section": "Bronchitis, single drug 7", "quote": "Kuchila is poisonous"}]},
]
assert any("Kuchila is poisonous" in (r["contraindication"] or "").split(" ; ") for r in tg32["rows"])
tg48 = json.load(open("data/processed/kb/raw/BD_TG/transcribed/p0048.json", encoding="utf-8"))
HANDA = "Some ingredients of Handa Maruta drug are higly toxic"
assert any(HANDA in (r["contraindication"] or "").split(" ; ") for r in tg48["rows"])
toxic.append(
    {"id": "handa_maruta", "scientific_name": None, "part": "preparation (some ingredients)",
     "aliases": ["Handa maruta", "Handa Maruta"],
     "evidence": [{"source_id": "BD_TG", "page": 49, "raw_text_ref": "BD_TG/p0048",
                   "section": "Psoriasis, compound drug 6", "quote": HANDA}],
     "note": "The source names the preparation, not which ingredients are toxic."})

metals = [
    {"id": "makaradhwaja", "metal": "mercury",
     "aliases": ["Makaradhwaja", "Makaradhwaj", "Siddha Makaradhwaja", "Makardwaj"],
     "evidence": [kosha_ev(115, "Siddha Makaradhwaja (a sublimate of gold, mercury, and sulfur)")],
     "note": "Spelling 'Makardwaj' (BD_TG pdf 65: 'Makardwaj rasyan', 'Sidha Makardwaj') linked by "
             "user decision 2026-11-29 (batch 7 review), not by a source statement."},
    {"id": "naga_bhasma", "metal": "lead", "aliases": ["Naga Bhasma", "Naga Guti", "Malla Naga"],
     "evidence": [kosha_ev(157, "Ash of purified Lead"), kosha_ev(157, "Naga (Lead)")],
     "note": "'Naga Guti' / 'Malla Naga' (AYUSH_STG_2017 p. 20, pdf 84: 'Malla Naga Mishrana "
             "(Malla Sindoora 1 part , Naga Guti 1 part , ...') linked by user decision "
             "2026-11-30 because KOSHA #157 names Naga as lead ('Naga (Lead)')."},
    {"id": "haratala", "metal": "arsenic",
     "aliases": ["Haratala", "Harital", "Rasamanikya", "Rasa manikya", "Manitkya ros",
                 "Manikko ros", "Manikyo ras"],
     "evidence": [kosha_ev(128, "Haratala (Arsenic Trisulphide)"),
                  kosha_ev(128, "made from purified Haratala (Orpiment)")],
     "note": "Rasamanikya is included because KOSHA#128 says it is made from purified Haratala. "
             "Spelling variants linked by user decision (2026-11-29, batch 6 review), not by a "
             "source statement: 'Rasa manikya' (BD_TG pdf 46), 'Manitkya ros' and 'Manikko ros' "
             "(pdf 47), 'Manikyo ras' (pdf 51) -> Rasamanikya; 'Harital' (pdf 49, 'Purified "
             "Harital, Kuch & Raktachitamul') -> Haratala."},
]

USER = "user 2026-11-29 (batch 5 review)"

# Kupilu: KOSHA#53 prints "Kupilu (Nux-vomica)"; BD_TG pdf 32 prints "Kuchila (Strychnos nux-vomica)".
nux = next(t for t in toxic if t["id"] == "strychnos_nux_vomica")
nux["aliases"] += ["Kupilu", "Shuddha Kupilu"]
nux["evidence"].append(kosha_ev(53, "Kupilu (Nux-vomica)"))
nux["note"] = ("Alias 'Kupilu' added (user decision): KOSHA#53 names it 'Kupilu (Nux-vomica)', the same "
               "epithet BD_TG prints for Kuchila ('Strychnos nux-vomica'). Caution for linking: MPBD also "
               "lists 'Kuchila' as a local name of Coccinia grandis (id=685); aliases are matched only "
               "against formulation/ingredient names in BD_TG, KOSHA and AFI, never against MPBD names.")
abrus = next(t for t in toxic if t["id"] == "abrus_precatorius")
abrus["note"] += (" Caution: MPBD lists 'Kalo Kunch' for Coix lachryma (id=682); MPBD names are not "
                  "matched against hazards.")


def tg_quote(pdf_page, drug, quote):
    t = json.load(open(f"data/processed/kb/raw/BD_TG/transcribed/p{pdf_page:04d}.json",
                       encoding="utf-8"))
    row = next(r for r in t["rows"] if r["drug"] == drug)
    assert quote in (row["contraindication"] or ""), (pdf_page, drug, quote)
    return {"source_id": "BD_TG", "page": t["printed_page"], "raw_text_ref": f"BD_TG/p{pdf_page:04d}",
            "section": f"{row['disease']}: {drug}", "quote": quote}


# BD_TG pdf 59 prints 'Kucila (Strychnos nuxvomica)' (same scientific name as pdf 32's Kuchila).
nux["aliases"] += ["Kucila", "Strychnos nuxvomica"]
nux["evidence"].append(tg_quote(59, "Kucila (Strychnos nuxvomica)", "Datura, kuchila has little poisonous"))
POI64 = "Kuch & kuchila are poisonous"
nux["evidence"].append(tg_quote(64, "Kuchila (strychnos nuxvomica)", POI64))
abrus["evidence"].append(tg_quote(64, "Kuch (Abrus precatorius)", POI64))
nux["note"] += (" Aliases 'Kucila' and 'Strychnos nuxvomica' added: BD_TG pdf 59 (printed 60) prints "
                "'Kucila (Strychnos nuxvomica)', the same scientific name as Kuchila.")

DHUTURA_NOTE = "Dhutura & bach must be purified before use"
USER6 = "user 2026-11-29 (batch 6 review)"
USER10 = "user 2026-11-30 (Phase 2 close, safety review)"


def stg_ref(page, pdf_page, text):
    """Where a name was found in an AYUSH STG table (not evidence: STGs are not an allowed
    source for toxic/heavy_metal statements)."""
    return {"source_id": "AYUSH_STG_2017", "page": page,
            "raw_text_ref": f"AYUSH_STG_2017/p{pdf_page:04d}", "quote": text}


def tg_dose_quote(pdf_page, drug, quote):
    t = json.load(open(f"data/processed/kb/raw/BD_TG/transcribed/p{pdf_page:04d}.json",
                       encoding="utf-8"))
    row = next(r for r in t["rows"] if r["drug"] == drug)
    assert quote in (row["dose"] or ""), (pdf_page, drug, quote)
    return {"source_id": "BD_TG", "page": t["printed_page"], "raw_text_ref": f"BD_TG/p{pdf_page:04d}",
            "section": f"{row['disease']}: {drug} (dose)", "quote": quote}


# Datura -> toxic (user decision, batch 6): BD_TG pdf 59 'Datura, kuchila has little poisonous'.
toxic.append(
    {"id": "datura", "scientific_name": "Datura (species as printed: alba, indica, stramoniun)",
     "part": "leaves, seed, flower as printed",
     "aliases": ["Datura", "Dhutura", "Dhatura", "Dhattura", "dhutra", "Datura alba", "Datura indica",
                 "Datura stramonium", "Datura stramoniun", "Datura metel", "Dhatra"],
     "evidence": [tg_quote(59, "Dhatura (Datura stramoniun) - Purified beej + Hingo (Ferula foetida) Latex.",
                           "Datura, kuchila has little poisonous"),
                  tg_quote(62, "Dhatura (Datura metel/ alba)", "Dhatra is poisonous")],
     "note": "Moved from practitioner_only to toxic by user decision (batch 6) after this BD_TG statement. "
             "Spellings linked by the user: Dhutura (Datura alba) pdf 32/45, Dhatura (Datura indica) pdf 54, "
             "Dhatura (Datura stramoniun) pdf 59, Dhattura (KOSHA #46, #153)."})

# Aristolochia: added 2026-12-19 after the Phase 4 safety review (the app recommended it for gout
# with a dose); awaiting the researcher's review.
toxic.append(
    {"id": "aristolochia_indica", "scientific_name": "Aristolochia indica", "part": "crude drug",
     "aliases": names("APB_BD_V5", "Aristolochia indica",
                      drop=("Snake root", "Nakuli", "Sunanda")) + ["Aswarmul", "Ishwarmul", "Isharmul"],
     "evidence": [apb_ev("APB_BD_V5", "Aristolochia indica", "Adverse Effects",
                         "In high doses, aristolochic acid causes severe necrosis of renal tubules")],
     "note": "'Aswarmul' is the spelling BD_TG prints beside '(Aristolochia indica)'. 'Snake root' is "
             "not used (also a name of Sarpagandha)."})

# Oleanders: added 2026-12-20 on the researcher's instruction. APB_BD prints adverse effects and a
# precaution for Nerium, so it is source-backed; no allowed source mentions Cascabela (only MPBD
# lists it), so it is practitioner_only below. Awaiting the researcher's review.
toxic.append(
    {"id": "nerium_oleander", "scientific_name": "Nerium indicum", "part": "root (and plant)",
     "aliases": names("APB_BD_V4", "Nerium indicum")
     + ["Nerium", "Nerium oleander", "Oleander", "Karavira", "Karaveera", "Karabi", "Karobi",
        "করবি"],
     "evidence": [
         apb_ev("APB_BD_V4", "Nerium indicum", "Adverse Effects",
                "The cardiac glycosides of this plant may affecting the sinus or AV nodes"),
         apb_ev("APB_BD_V4", "Nerium indicum", "Precautions",
                "Do not use in a high dose or for longer periods of time.")],
     "note": "'Nerium oleander' (the MPBD name) and the spellings Karaveera, Karabi, Karobi and "
             "করবি linked by researcher decision (2026-12-20), not by a source statement. APB "
             "lists Manikya Ras, Brihat Marichadi Taila and Brihat Kasisadya Taila as containing "
             "it; they are flagged only through an ingredient list, not by name."})

# Researcher decisions (NOT source statements): hide the dose, practitioner only, not labelled toxic.
practitioner_only = [
    {"id": "cascabela_thevetia",
     "aliases": ["Cascabela", "Cascabela thevetia", "Thevetia", "Thevetia peruviana",
                 "Thevetia neriifolia", "Yellow Oleander", "Halde Korobi"],
     "decided_by": "researcher", "decision_ref": "user 2026-12-20",
     "reason": "Researcher instruction to add the oleanders; no allowed source (APB_BD, KOSHA, "
               "BD_TG) mentions this plant, so it is not labelled toxic.",
     "where_found": [{"source_id": "MPBD", "page": None,
                      "raw_text_ref": mpbd_ref("Cascabela thevetia"),
                      "quote": "Cascabela thevetia"}]},
    {"id": "bach", "aliases": ["Bach", "Bacha", "Acorus calamus", "Acours calamus"],
     "decided_by": "researcher", "decision_ref": USER,
     "reason": "Same BD_TG purification note as Dhutura; no poison statement.",
     "where_found": [tg_quote(32, "Bach (acorus calamus)", DHUTURA_NOTE)]},
    {"id": "bhallataka",
     "aliases": names("APB_BD_V4", "Semecarpus anacardium") + ["Semecrpus anacardiun"],
     "decided_by": "researcher", "decision_ref": USER,
     "reason": "APB describes serious effects of large doses; BD_TG's 'a little poisons' note sits "
               "beside it. Not labelled toxic.",
     "where_found": [
         apb_ev("APB_BD_V4", "Semecarpus anacardium", "Adverse Effects",
                "Large doses it produces blister on throat and severe gastro-intestinal irritation"),
         tg_quote(48, "Bhallataka (Semecrpus anacardiun)",
                  "It has a little poisons & adverse effects")]},
    {"id": "parada", "aliases": ["Parada", "Shuddha Parada"], "decided_by": "researcher",
     "decision_ref": USER,
     "reason": "Mineral ingredient; no allowed source states its metal content; AFI does not list "
               "it in a rasa/metal class.",
     "where_found": [kosha_ev(6, "Shuddha Parada")]},
    {"id": "hingula", "aliases": ["Hingula", "Shuddha Hingula"], "decided_by": "researcher",
     "decision_ref": USER,
     "reason": "Mineral ingredient; no allowed source states its metal content; AFI lists only "
               "'Hiṅguleśvara Rasa' (class 16 Rasa Yoga, p4), not Hingula itself.",
     "where_found": [kosha_ev(46, "Shuddha Hingula")]},
    {"id": "manashila", "aliases": ["Manashila", "manshila"], "decided_by": "researcher",
     "decision_ref": USER,
     "reason": "Mineral ingredient; no allowed source states its metal content; not in AFI.",
     "where_found": [kosha_ev(76, "Manashila")]},
    {"id": "rasa_sindura", "aliases": ["Rasa Sindura", "Rasa sindur"], "decided_by": "researcher",
     "decision_ref": USER,
     "reason": "No allowed source states its metal content; not in AFI.",
     "where_found": [kosha_ev(151, "Rasa Sindura")]},
    {"id": "swarna_sindur", "aliases": ["Swarna sindur"], "decided_by": "researcher",
     "decision_ref": USER,
     "reason": "No allowed source states its metal content; not in AFI.",
     "where_found": [{"source_id": "BD_TG", "page": 39, "raw_text_ref": "BD_TG/p0038",
                      "section": "Bed Wetting, compound drug 5", "quote": "Swarna sindur"}]},
    {"id": "sarpagandha",
     "aliases": ["Sarpagandha", "sapeagandha", "Rauwolfia serpentina",
                 "Rauvolfia serpentina"],
     "decided_by": "researcher", "decision_ref": USER6,
     "reason": "BD_TG pdf 60: 'Large dose of sapeagandha causes deep sleep, paralysis of respiratory "
               "organ & even death'.",
     "where_found": [tg_quote(60, "Sarpagandha(Rauwolfia serpentina)",
                              "Large dose of sapeagandha causes deep sleep, paralysis of respiratory "
                              "organ & even death")]},
    {"id": "opium", "aliases": ["opium", "afim", "aphim", "Ahiphena", "Papaver somniferum"],
     "decided_by": "researcher", "decision_ref": USER6,
     "reason": "controlled narcotic in Bangladesh",
     "where_found": [tg_dose_quote(51, "Apamarga (Achyranthes aspera)", "a little opium")],
     "note": "Appears inside a printed dose (adjuvant), not as the drug name: hazard matching must "
             "also scan dose and anupana text."},
    {"id": "vishatinduka", "aliases": ["Vishatinduka", "Vishtinduka", "Visha tinduka"],
     "decided_by": "researcher", "decision_ref": USER10,
     "reason": "User asked to treat it like Kuchila (toxic) only with a source quote naming the same "
               "plant; no allowed source (BD_TG, KOSHA, APB) mentions Vishatinduka, so it is "
               "practitioner_only, not toxic.",
     "where_found": [stg_ref(215, 279, "Shuddha Vishtinduka"), stg_ref(45, 109, "Vishatinduka Vati")]},
    {"id": "vacha", "aliases": ["Vacha"],
     "decided_by": "researcher", "decision_ref": USER10,
     "reason": "User asked to link it to Bach only with a source quote naming the same plant; BD_TG "
               "and MPBD print only 'Bach'/'Bacha (Acorus calamus)', never 'Vacha', so it is a "
               "separate practitioner_only entry.",
     "where_found": [stg_ref(127, 191, "Vacha Churna"), stg_ref(132, 196, "Vacha"),
                     kosha_ev(5, "Vacha")]},
    {"id": "malla_sindura", "aliases": ["Malla Sindura", "Malla Sindoora", "Malla Sindur"],
     "decided_by": "researcher", "decision_ref": USER10,
     "reason": "User asked for heavy_metal only with a source quote naming its metal; no allowed "
               "source names the metal of Malla, so it is practitioner_only.",
     "where_found": [stg_ref(10, 74, "Malla Sindura"),
                     stg_ref(20, 84, "Malla Naga Mishrana (Malla Sindoora 1 part")]},
    {"id": "eranda_seed", "aliases": ["Eranda Bija", "Eranda Beeja", "Eranda Bij", "Eranda seed",
                                      "Eranda seeds", "Erand beej"],
     "decided_by": "researcher", "decision_ref": USER10,
     "reason": "User decision: the castor-oil dose limit does not apply to the seeds; dose shown "
               "only by a registered practitioner.",
     "where_found": [stg_ref(183, 247, "Eranda Bija Kshira Paka"),
                     stg_ref(190, 254, "Eranda Beeja Ksheerapaka")]},
]

# Dose-dependent: show the printed dose plus "do not exceed this dose" and the source quote.
dose_dependent = [
    {"id": "manasasij", "aliases": names("APB_BD_V4", "Euphorbia neriifolia"),
     "decided_by": "researcher", "decision_ref": USER,
     "evidence": [apb_ev("APB_BD_V4", "Euphorbia neriifolia", "General Description",
                         "white milky latex that exudes when broken and which is more or less toxic")]},
    {"id": "nagdhona",
     "aliases": [a for a in names("APB_BD_V5", "Artemisia maritima") if a != "Old women"],
     "decided_by": "researcher", "decision_ref": USER,
     "evidence": [apb_ev("APB_BD_V5", "Artemisia maritima", "Adverse Effects",
                         "Large dose of the herb Nagdhona can be toxic to human")],
     "note": "Printed English synonym 'Old women' is not used for matching."},
    {"id": "erando_oil",
     "aliases": ["Erando", "Erondo", "Eronda", "Ricimus commumis", "castor oil", "Eranda Taila"],
     "decided_by": "researcher", "decision_ref": USER,
     "evidence": [tg_quote(25, "Erando (Ricimus commumis)",
                           "Large dose of erando oil causes vomiting, colic toxic & severe pergation"),
                  kosha_ev(28, "Eranda Taila (Castor Oil)")],
     "note": "Erondo, Eronda linked by user decision (batch 7). 'castor oil' and 'Eranda Taila' linked "
             "because KOSHA#28 states 'Eranda Taila (Castor Oil)' (user rule: link castor oil only with a "
             "source statement). BD_TG pdf 61 prints 'Eronda (Ricinus communis)- tel'."},
]

no_flag = [
    {"name": "Nirmali (Strychnos potatorum)", "decision": f"no flag ({USER})",
     "note": "APB_BD_V4 p138: fruits 'used as Fish poison'; p140: no toxicity up to 2000 mg/kg in "
             "mice."},
]
not_applied = [
    {"name": "Rasayan / 'ras' preparations (class rule)",
     "decision": f"do not apply by name ({USER})",
     "found": "APB_BD_V4 p193 and APB_BD_V5 p204 (appendix): 'Every Rasayan contains mercury and "
              "sulphur in combination called Kajjali'; the same text says 'a few are exceptions, as "
              "they contain no mercury'. 'Rasayan' is also used for herbal tonics."},
    {"name": "Copper sulphate (BD_TG pdf 45 'Coper sulphet', pdf 51 'cuso4 bhasma')",
     "decision": "outside the heavy-metal rule (mercury, lead, arsenic)",
     "found": "Listed for completeness."},
    {"name": "'Gunj Oil' (BD_TG pdf 49, Leucoderma)", "decision": f"leave unlinked ({USER6})",
     "found": "No source gives a scientific name for 'Gunj'; APB lists Abrus as 'Ratti, Ghungchi, "
              "Raktika, Kakananti' and the formulation 'Gunjabhadra Ras', never 'Gunj'."},
    {"name": "'Be careful to use parod preparation drugs' (BD_TG pdf 51, Syphilis compound)",
     "decision": f"note on its block only, no hazard entry ({USER6})",
     "found": "Stored as a contraindication with note_scope 'block' on the Syphilis compound rows."},
]
unsure = []
doc = {"version": 6, "reviewed": True,
       "rules": "toxic and heavy_metal: ONLY statements in APB_BD, KOSHA and BD_TG text, each quoted "
                "verbatim with source_id and page (KOSHA: raw_text_ref KOSHA#<entry>); spelling "
                "variants may be linked by user decision (noted per entry). practitioner_only and "
                "dose_dependent: researcher decisions (decided_by: researcher), kept separate from "
                "source-backed entries. Aliases match formulation/ingredient names AND dose/anupana "
                "text (BD_TG, KOSHA, AFI) as whole words, case-insensitive; MPBD local names are never "
                "matched. `unsure` lists candidates awaiting the user.",
       "toxic": toxic, "heavy_metal": metals, "practitioner_only": practitioner_only,
       "dose_dependent": dose_dependent, "no_flag": no_flag, "not_applied": not_applied,
       "unsure": unsure}
with open("kb/safety/hazards.yaml", "w", encoding="utf-8") as f:
    f.write("# Toxic plants, heavy-metal preparations and researcher cautions with verbatim source text.\n"
            "# Generated by kb/safety/make_hazards.py; reviewed by the researcher (2026-12-20).\n")
    f.write(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=100))
print("toxic", len(toxic), "metals", len(metals), "practitioner_only", len(practitioner_only),
      "dose_dependent", len(dose_dependent), "unsure", len(unsure))
