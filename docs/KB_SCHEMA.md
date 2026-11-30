# Knowledge-base schema

This is the contract for `kb/schema.py`. Ask before changing it.

All records carry `sources`: a list of `{source_id, page, raw_text_ref}` (at least one).

- `page` is the **printed** page number a reader would look up (int ≥ 1), or `null` for sources without pages (KOSHA, MPBD, GRAYU).
- `raw_text_ref` locates the raw text kept for verification: the PDF page index for PDFs (e.g. `BD_TG/p0021`, 1-based file index, which can differ from the printed page), `KOSHA#<entry index>`, the MPBD `source_url`, or `GRAYU/S2#<row>`.

`source_id` is one of:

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
| therapeutic_uses | list[SourcedText] | verbatim "Therapeutic Usages" from APB_BD monographs, per source, never merged |
| posology | list[SourcedText] | verbatim APB_BD "Posology" (dose of the crude drug), per source |
| contraindications | list[SourcedText] | verbatim APB_BD "Contraindications", per source |
| sources | list[SourceRef] | |

## Disease

| field | type | notes |
|---|---|---|
| id | str | `D0007` |
| name_ayurvedic | str \| null | e.g. Pandu; null when the source names the disease only in English (BD_TG) |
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
| ingredients | list[Ingredient] | `{plant_id \| null, raw_name, part, quantity, toxic, heavy_metal, practitioner_only, dose_dependent, hazard_ids}`; any hazard flag only with `hazard_ids` from `kb/safety/hazards.yaml` |
| indications | list[str] | disease ids |
| dose | list[SourcedText] | `{text, source_id, page, disease_id, alignment, suspect}`; one entry per source (and per indication when the source gives different doses per disease), never merged. `source_id` must be in `sources`; `disease_id` (nullable) must be in `indications` |
| anupana | list[SourcedText] | same rule as dose |

`SourcedText.route` (str or null) is the printed route for that entry and `SourcedText.route_conflict` (bool) marks a printed route that contradicts the entry's own text (route then null). `SourcedText.route_basis` (`source` | `rule` | null, set exactly when `route` is set) says whether the route is printed (`source`) or derived by the researcher rule in `kb/config/route_rules.yaml` (`rule`, decided_by: researcher). `SourcedText.ref` (str or null) is the entry locator for sources without pages, e.g. `KOSHA#53`; the app cites it as "KOSHA #53". `Formulation.external_type` (bool, computed at build) marks oil, lepa, malahara, vapour, ointment/cream and inhaler preparations by any source's name, type or printed form; with an unknown or mixed oral/external route their dose is not shown. `SourcedText.care_level` (1-4 or null) is the care level of the source table (AYUSH STG "Medicines at level N").

`SourcedText.alignment` is `as_printed` (default), `inferred`, or `ambiguous` (legible text copied from the drug's line band, row uncertain; always `suspect`) (value printed out of line with its drug, matched by reading order). `SourcedText.suspect` (default false) marks printed text that looks like a misprint (e.g. "500 ml" for a tablet): kept verbatim, never shown to users as a dose; the app shows "dose unclear in source, consult a registered practitioner" instead.

| contraindications | list[SourcedText] | |
| in_bd_official | bool | true if listed in `BD_TG`, `BD_EDL` or `APB_BD`; validated against `sources` |
| plants_found_in_bd | float | fraction of ingredients with `found_in_bangladesh = true` |
| has_bangla_name | bool | **computed** from `names_bangla`, never set by hand |
| toxic | bool | true if the source-based hazard list marks it or any ingredient as poisonous; needs `hazard_ids` |
| heavy_metal | bool | same for preparations the sources say contain mercury, lead or arsenic |
| practitioner_only | bool | researcher decision (not a source statement): dose hidden, "use only under a registered practitioner"; never labelled toxic |
| dose_dependent | bool | researcher decision backed by a source quote: printed dose shown with "do not exceed this dose" and the quote |
| hazard_ids | list[str] | ids from `kb/safety/hazards.yaml` (each entry quotes APB_BD, KOSHA or BD_TG with page) |
| sources | list[SourceRef] | |

## Bangladesh suitability score (computed, not stored by hand)

| rule | points |
|---|---|
| listed in `BD_TG` or `BD_EDL`, or its main plants are in `APB_BD` | +3 |
| `plants_found_in_bd ≥ 0.8` | +2 |
| has a Bangla name | +1 |
| only Indian sources | shown as "for information", never recommended |

Every score is returned with the list of rules that fired, so the UI and the thesis can explain it.

## Change log

- 2026-11-29 (approved by user, Phase 2): `page` nullable and defined as the printed page, PDF index moved into `raw_text_ref`; `SourcedText.disease_id` added; `Disease.name_ayurvedic` nullable; `Formulation.has_bangla_name` added as a computed field.
- 2026-11-29 (approved by user, Phase 2): Plant gains `therapeutic_uses`, `posology`, `contraindications` (list[SourcedText], each citing a source listed in `sources`), filled from APB_BD monographs.
- 2026-11-29 (user decision on BD_TG review): `SourcedText.alignment` (`as_printed` | `inferred`) and `SourcedText.suspect` (bool) added; suspect doses are never displayed.
- 2026-11-29 (user decision after BD_TG batch 4 review): `Ingredient` and `Formulation` gain `toxic`, `heavy_metal`, `hazard_ids`; the hazard list `kb/safety/hazards.yaml` is built only from APB_BD, KOSHA and BD_TG statements. Toxic and heavy-metal doses are never shown (practitioner-only); heavy-metal preparations always carry a warning and are blocked for pregnancy, lactation and children.
- 2026-11-29 (user decision after BD_TG batch 5 review): `Ingredient` and `Formulation` gain `practitioner_only` and `dose_dependent` (researcher decisions in `kb/safety/hazards.yaml`, `decided_by: researcher`, separate from source-backed `toxic`/`heavy_metal`).
- 2026-11-29 (user decision after BD_TG verification): `SourcedText.route`, `SourcedText.route_conflict`, `SourcedText.care_level` added; `alignment` gains `ambiguous`. App: external routes show "For external use only. Do not swallow.", empty route shows "route unclear in source, consult a registered practitioner", care level 2-3 shows "hospital level, only under a doctor".
- 2026-11-29 (user decision after STG 2017): `SourcedText.route_basis` added (`source` = printed route, `rule` = researcher route rule for AYUSH STG rows without a printed route: oral only if the form is churna/vati/kwatha/asava/arishta/avaleha/ghrita/swarasa, an anupana is printed, no external heading, and no taila/lepa/malahara in the name).
- 2026-11-30 (user decisions at Phase 2 close): `SourcedText.ref` (entry locator, set on every KOSHA dose/anupana: `KOSHA#<i>`) and `Formulation.external_type` (computed at build) added. APB Plant `contraindications` also hold the Precautions, Adverse Effects and Pregnancy and lactation sections (verbatim, heading kept in front, with their page). The validator already required `alignment: ambiguous` to be `suspect`.
