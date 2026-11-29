# Knowledge-base schema

This is the contract for `kb/schema.py`. Ask before changing it.

All records carry `sources`: a list of `{source_id, page, raw_text_ref}`. `source_id` is one of:

| source_id | source | origin |
|---|---|---|
| `BD_TG` | Treatment Guideline for Ayurvedic Medicine, DGHS Bangladesh, 1st ed. 2006 (official; main disease → formulation source) | bangladesh |
| `BD_EDL` | Essential Drug List of Ayurvedic Medicine for Hospital, DGHS Bangladesh (official) | bangladesh |
| `APB_BD_V4` | Ayurvedic Pharmacopeia of Bangladesh, Part I, Vol. IV (official) | bangladesh |
| `APB_BD_V5` | Ayurvedic Pharmacopeia of Bangladesh, Part I, Vol. V, 2021 (official) | bangladesh |
| `MPBD` | Medicinal plants of Bangladesh database (730 plants, collected as CSV) | bangladesh |
| `KOSHA` | Bhaishajya Kalpana Kosha | india |
| `GRAYU` | GRAYU, supplementary tables S1 and S2 only | india |
| `AYUSH_STG_2017` | Ayurvedic Standard Treatment Guidelines, Ministry of AYUSH, 2017 (38 diseases) | india |
| `AYUSH_STG_metabolic` | Ayush Standard Treatment Guidelines, metabolic disorders | india |
| `AYUSH_STG_<topic>` | other Ayush topic STGs | india |
| `AFI` | Ayurvedic Formulary of India | india |

`origin` is derived from the source: `bangladesh` or `india`.
Bangladeshi official sources are `BD_TG`, `BD_EDL` and `APB_BD` (`APB_BD` means either Vol. IV or Vol. V).

## Plant

| field | type | notes |
|---|---|---|
| id | str | `P` + zero-padded number, e.g. `P0012` |
| scientific_name | str | canonical, the key used by the image model's classes |
| family | str \| null | |
| names_bangla | list[str] | e.g. ["থানকুনি"] |
| names_sanskrit | list[str] | |
| names_english | list[str] | |
| parts_used | list[str] | leaf, root, bark, fruit, seed, whole plant |
| leaf_description | str \| null | macroscopic text, used for text prototypes |
| found_in_bangladesh | bool \| null | true if listed in MPBD or APB_BD |
| traditional_uses_bd | list[TraditionalUse] | folk uses from MPBD, each with ailment + source |
| in_image_model | bool | true if the plant is a class in AyurLeaf-ProtoNet |
| sources | list[SourceRef] | |

## Disease

| field | type | notes |
|---|---|---|
| id | str | `D0007` |
| name_ayurvedic | str | e.g. Pandu |
| name_english | str | e.g. anemia |
| names_bangla | list[str] | e.g. ["রক্তস্বল্পতা", "রক্তশূন্যতা"] |
| synonyms | list[str] | spellings, transliterations ("rokto shollota"), lay terms |
| mesh_id | str \| null | from GRAYU mapping where available |
| red_flag | bool | true → no remedy, refer to a doctor |
| sources | list[SourceRef] | |

## Formulation

| field | type | notes |
|---|---|---|
| id | str | `F0045` |
| name | str | canonical transliteration |
| name_variants | list[str] | other spellings |
| names_bangla | list[str] | |
| type | enum | churna, vati, kvatha, asava, arishta, taila, ghrita, avaleha, bhasma, other |
| ingredients | list[Ingredient] | `{plant_id \| null, raw_name, part, quantity}` |
| indications | list[str] | disease ids |
| dose | list[SourcedText] | `{text, source_id, page}`; one entry per source, never merged |
| anupana | list[SourcedText] | same rule as dose |
| contraindications | list[SourcedText] | |
| in_bd_official | bool | true if listed in `BD_TG`, `BD_EDL` or `APB_BD` |
| plants_found_in_bd | float | fraction of ingredients with `found_in_bangladesh = true` |
| sources | list[SourceRef] | |

## Bangladesh suitability score (computed, not stored by hand)

| rule | points |
|---|---|
| listed in `BD_TG` or `BD_EDL`, or its main plants are in `APB_BD` | +3 |
| `plants_found_in_bd ≥ 0.8` | +2 |
| has a Bangla name | +1 |
| only Indian sources | shown as "for information", never recommended |

Every score is returned with the list of rules that fired, so the UI and the thesis can explain it.
