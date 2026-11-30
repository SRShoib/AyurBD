# Build plan

Work one phase at a time. Tick boxes as tasks finish, and add a one-line note per finished task under "Notes".

---

## Phase 0: Repository and environment

- [x] Create `requirements.txt` (torch, torchvision, timm, transformers, scikit-learn, pandas, pydantic, chromadb, fastapi, uvicorn, imagehash, pymupdf, pdfplumber, pytest, ruff) with version floors
- [x] Make `ml/ayurleaf` importable (package layout or `pip install -e .` with a minimal `pyproject.toml`)
- [x] Add `pyproject.toml` config for ruff and pytest
- [x] Create empty folders with `.gitkeep`: `data/raw`, `data/processed`, `kb/`, `backend/`, `frontend/`, `artifacts/`
- [x] Smoke test: `python -c "import torch; print(torch.cuda.is_available())"` prints True on the training machine

**Done when:** `pytest -q` runs (even with zero tests) and the CUDA check passes.

Notes:
- requirements.txt: root file also has pyyaml (for Phase 1 `datasets.yaml`). torch must be installed first from the cu128 index; PyPI wheels on Windows are CPU-only. `ml/requirements.txt` is unchanged.
- Importable: `pyproject.toml` maps `ayurleaf` from `ml/` (setuptools, `pip install -e .`); installed versions are torch 2.11.0+cu128, timm 1.0.31, transformers 5.22.2, chromadb 1.5.9.
- Config: ruff (py311, line 100, E/F/I/UP/B) and pytest (`testpaths=tests`, `gpu` marker) live in `pyproject.toml`. `ruff check .` flags 12 issues in existing `ml/ayurleaf` (8 E501, 2 I001, 1 UP037, 1 B905); left unfixed pending a decision.
- Folders: all six already existed with `.gitkeep`; no change needed.
- Smoke: CUDA check prints True on the RTX 4060 Ti; `pytest -q` gives 9 passed (7 import tests, config round trip, GPU matmul). Python is 3.12.5, not 3.11.

---

## Phase 1: Plant image data (Feature 2)

Datasets (all Bangladeshi, already in `data/raw/<name>/`; citations, DOIs and licences in `data/raw/SOURCES.txt`):
MedicinalLeafBD (16 classes, Mendeley Data 2025), BDMedicinalPlant (10 species, Data in Brief 2023), Mymensingh (6 species, Mendeley Data 2025), BD7Species (7 species, Mendeley Data 2026).

- [x] Remove the pre-augmented copies shipped with the datasets (done by hand)
- [x] `ml/configs/datasets.yaml`: one entry per dataset with root path and folder-to-label rule
- [x] `data/label_map.csv`: `source, raw_label, scientific_name, bd_name, bangla_name, bangla_name_bn, bangla_synonyms_bn, common_name, role, notes` (`scientific_name` = POWO accepted name, checked in `data/powo_check.csv`; `bd_name` = name used in Bangladeshi sources, for KB linking; `bangla_name` from MPBD (romanised), `bangla_name_bn` in Bengali script; `role` = `class` or `unknown_test`, the latter never used for training). Unmapped labels are listed and confirmed by me before continuing
- [x] `ml/tools/build_manifest.py`: scan datasets → `data/processed/manifest.csv` (`path, species, source, group, role, raw_label`)
- [x] Group rules: one group per file; then perceptual-hash near-duplicate detection (`imagehash.phash`, Hamming distance ≤ 6) merges duplicates into one group, within and across datasets, **only between images with the same species label** (decided after the first run; cross-species pairs are listed in `duplicates.csv` for review, not merged)
- [x] Corrupt-image check (PIL open + verify), with a list of skipped files
- [x] `ml/tools/dataset_report.py`: per-species and per-source counts, duplicate stats, class-imbalance chart → `data/processed/report/`
- [x] Decide the final class list (minimum images per class, for example 40 originals) and document it
- [x] Tests: manifest columns, no augmented files included, label map complete, group assignment deterministic

**Done when:** the manifest and report exist and I have approved the class list.

Open items:
- BDMedicinalPlant ships `Train/`, `Validation/` and `Test/` folders. Preference: pool them and re-split with our grouped split.

Notes:
- Pre-augmented copies: removed by hand before Phase 1 started, so `data/raw/` holds original images only. The "no augmented files" test still runs as a check.
- datasets.yaml: 4 datasets, label = parent folder (BDMedicinalPlant Train/Validation/Test pooled), expected counts 6827/5000/1094/6700 match disk; phash hash_size 8, max distance 6; repo-relative output paths.
- label_map.csv: 39 folders → 30 training species + Heaven_Lotus (`Gustavia sp.`, role `unknown_test`); Zenora = Gynura procumbens, Basil = O. basilicum (separate from Tulsi), Cordia = C. dichotoma, Debdaru = Monoon longifolium, Mastwood + Punnag merged as Calophyllum inophyllum (all confirmed by user). All names POWO-accepted (`data/powo_check.csv`; POWO blocks automated fetch, so checked through POWO-restricted web search). Bengali names drafted, then corrected by user.
- build_manifest: 19,621 images (all 4 sources match expected counts), 31 species, refuses incomplete label-map rows; `make_splits` now sends `role == unknown_test` to the unknown split (approved by user, tested in `tests/test_splits.py`); `Config.manifest` default moved to `data/processed/manifest.csv`.
- Group rule: phash ≤ 6 merged across species gave 4,771 cross-species pairs and one chained group of 2,399 images (~20 species); montage `report/phash_threshold_check.jpg` showed they are different leaves with similar outlines. User chose same-species-only merging (`merge_across_species: false`): 14,954 groups, largest 126 (Centella, MedicinalLeafBD).
- Corrupt check: verify + full decode (JPEG draft mode for speed); 0 files skipped on the real data; tested with a truncated JPEG and a non-image file.
- dataset_report: counts per species/source (images and groups), duplicate summary, `class_imbalance.png`, `duplicate_samples.jpg`, `report.md`; matplotlib added to requirements.txt.
- Class list: min 40 groups per class; all 30 `class` species pass (smallest Mikania micrantha, 52 groups); `ml/configs/classes.yaml` approved by user; rationale in `docs/DATASET.md`.
- Tests: synthetic tree (`tests/conftest.py`) for builder and report (columns, broken files, within/cross-source and cross-species duplicates, unmapped folder, label-map refusals, byte-identical reruns with 1 and 2 workers); `tests/test_real_manifest.py` checks the real manifest (paths, counts, no augmented names, label map, no group overlap over 3 seeds); 46 tests pass.
- ml-reviewer: 2 blocking issues in pre-existing LODO code, fixed with user approval: (1) `make_splits` LODO now drops pool images sharing a group with the held-out source (181 for BD7Species, 219 for MedicinalLeafBD, 1 for Mymensingh), returned as split `dropped`; (2) `closed_set` macro-F1 averages over classes present in the test labels (`macro_f1_all_classes` kept). Also: `LeafDataset` applies EXIF orientation (set on ~half of BDMedicinalPlant), numpy floor raised to 2.0. 56 tests pass. Non-blocking items moved to Phase 3 open items.

---

## Phase 2: Knowledge base

Schema: `docs/KB_SCHEMA.md`. All files are in `data/raw/kb/`, with full citations in `data/raw/SOURCES.txt`; `source_id`s as in the schema. Bangladeshi official sources take priority over Indian sources.
- Bangladesh, official:
  - `BD_TG`: Treatment Guideline for Ayurvedic Medicine, DGHS Bangladesh, 1st ed. 2006 (`treatment-guideline-for-ayurvedic-medicine_compress.pdf`). **Primary disease → formulation source.**
  - `BD_EDL`: Essential Drug List of Ayurvedic Medicine for Hospital, DGHS Bangladesh (`essential-drug-list-of-ayurvedic-medicine-for-hospital_compress.pdf`)
  - `APB_BD_V4`, `APB_BD_V5`: Ayurvedic Pharmacopeia of Bangladesh, Part I, Vol. IV and Vol. V 2021 (`apb_bd_vol4.pdf`, `apb_bd_vol5.pdf`)
- Bangladesh, other:
  - `MPBD`: already collected, 730 plants (`mpbd/mpbd_plants.csv`); no scraping needed
- India:
  - `AYUSH_STG_2017`: Ayurvedic Standard Treatment Guidelines, Ministry of AYUSH, 2017, 38 diseases (`ayush_stg_2017.pdf`)
  - `AYUSH_STG_metabolic`: metabolic disorders STG (`STG_Metabolic_Disorders_Ayurveda.pdf`)
  - `AYUSH_STG_<topic>`: other topic STGs (`STG_Dermatological_Disorders_Ayurveda.pdf`)
  - `KOSHA`: Bhaishajya Kalpana Kosha (JSON, CC BY 4.0)
  - `GRAYU`: supplementary tables S1 and S2 only (`grayu/grayu_supplementary.docx`); the website is unreachable
  - `AFI`: AFI formulation lists (`afi_part2_list.pdf`)

- [x] `kb/schema.py`: pydantic models for Formulation, Disease, Plant, and the links between them
- [x] `kb/ingest/mpbd.py`: `mpbd_plants.csv` → Plant records (names, family, parts used, traditional uses in Bangladesh)
- [x] `kb/ingest/kosha.py`: Kosha JSON → records
- [x] `kb/ingest/grayu.py`: GRAYU supplementary tables S1 (Ayurvedic term → English) and S2 (disease term → DOID/MeSH/SYMP) (docx) → disease vocabulary and `mesh_id` (the tables hold no formulation–disease links; decided 2026-11-29)
- [x] `kb/extract/pdf_text.py`: PDF → per-page text (pdfplumber/PyMuPDF; OCR fallback flagged)
- [x] `kb/extract/llm_structurer.py`: page text → schema JSON, copy-only prompt, raw text kept alongside
- [x] Extract `BD_TG` first (primary source: disease → formulations with dose, anupana, page)
- ~~Extract `BD_EDL` (formulation list)~~ — **EXCLUDED** (user decision 2026-11-30): the provided PDF is Nepal's EDL (Department of Ayurveda + WHO, "Published in Nepal", p. 9; see `data/raw/SOURCES.txt` section D). Not a Phase 2 task; the `BD_EDL` id stays reserved. AFI name list extracted instead (see Notes)
- [x] Extract the Bangladesh Pharmacopeia Vol. IV and Vol. V (plants: names incl. Bangla, parts used, important formulations, therapeutic uses)
- [x] Extract Ayush STGs: `AYUSH_STG_2017`, `AYUSH_STG_metabolic`, other topics (disease → formulations with dose, anupana, page)
- [x] `kb/normalize.py`: transliteration variants merged (Punarnavasava / Punarnavashava), plant names linked to scientific names, diseases linked to English and Bangla names and synonyms
- [x] Bangladesh fields: `in_bd_official`, `plants_found_in_bd`, `has_bangla_name`
- [x] Export leaf descriptions for the image-model species (final class list from Phase 1) from `APB_BD_V4`, `APB_BD_V5` and `MPBD` to `data/processed/descriptions.json`, each with source and page (for MPBD, the record's `source_url` in place of a page); list species with no description
- [x] `kb/safety/red_flags.yaml`
- [x] Verification samples and reports per source (`kb-verifier`), with the error rate recorded
- [x] `kb/build.py`: writes `data/processed/kb/*.jsonl` and a summary report

**Done when:** all records validate, verification reports exist, and the extraction error rate is recorded.

Notes:
- Schema: `kb/schema.py` (strict pydantic v2, extra fields forbidden); approved changes in `docs/KB_SCHEMA.md` change log (nullable printed `page`, `SourcedText.disease_id`, nullable `name_ayurvedic`, computed `has_bangla_name`). Validators enforce: dose/anupana cite a listed source, no duplicate entries, `in_bd_official` matches the cited sources. 19 tests in `tests/test_kb_schema.py`.
- Helpers: `kb/config.py` (+ `kb/config/sources.yaml`), append-only ID registry `kb/registry/ids.csv`, `kb/textnorm.translit_key` (conservative: per-word final-a drop, so spaced vs joined names such as Kama dudha / Kamadudha go to human review, not auto-merge), `kb/staging.py` (record + raw text + aux + flags per line).
- MPBD: 730 rows → 699 plants (31 duplicate rows merged per species); `disease` column items used verbatim as ailments (29 lists cut at 255 chars, last item dropped and flagged), prose `traditional_uses` kept as raw text; 662 tribal-language names kept in `aux` (no schema field); `parts_used` is empty in the CSV. 22/30 image species linked via label map; absent from MPBD: Azadirachta, Centella, Catharanthus, Senna siamea, Calophyllum, Couroupita, Gynura, Mikania micrantha.
- KOSHA: 176 entries → 175 formulations (1 identical duplicate dropped); dose/anupana as `SourcedText` with `page=null`, `raw_text_ref=KOSHA#<i>`; ingredients: 31 clean lists, 117 partial lists (trailing "and other herbs"/"processed with ..." kept in `aux`, flagged), 27 prose entries fall back to `main_ingredients` (flagged); indications kept as raw items in `aux` for linking in normalize.
- GRAYU: docx read with stdlib (zipfile + ElementTree), tables found by header row; S1 941 term → English rows, S2 535 disease terms (473 with MeSH) → `staging/GRAYU_terms.jsonl` with raw cells and `GRAYU/S1#<row>` refs; used only as disease vocabulary.
- pdf_text: PyMuPDF per-page text + `pages.csv` under `data/processed/kb/raw/<SOURCE>/`; printed page from config offset (BD_TG +1) or detected from header/footer numbers with a ±10-page offset vote (page's own number wins at section boundaries); pages <30 chars rendered at 300 dpi for OCR (pytesseract optional). Needs OCR: BD_TG 71/71; the 43 STG-2017 text-less pages are covers/section dividers. Front matter of the metabolic STG has its own arabic footers, so `raw_text_ref` (PDF page) disambiguates.
- LLM layer: `backend/app/llm.py` (`LLMClient` protocol, OpenAI Responses API with pydantic structured output, `from_env()` reads `LLM_PROVIDER`/`LLM_MODEL`/`OPENAI_API_KEY`). `kb/extract/llm_structurer.py`: copy-only prompt (`medtable-v1`), strict `PageRows` schema, every field checked against the page text (exact / all words+numbers; OCR reference allows fuzzy words, never numbers), rows with any unverifiable field rejected; disk cache per (model, prompt, input). openai 3.60 and pytesseract 0.3.13 installed (approved). 11 tests, all with fake clients.
- BD_EDL: excluded (user decision): `essential-drug-list-...pdf` is Nepal's list, not DGHS Bangladesh; removed from `kb/config/sources.yaml`, id kept reserved. **`data/raw/SOURCES.txt` [B2] needs correcting by hand** (read-only for me). BD_TG verified as DGHS Bangladesh (title/imprint pages).
- AFI: rule-based parser, 191/191 items (17 classes, item numbers checked consecutive), IAST names with ASCII variants, `page` = PDF page (list has no printed numbers); name-only Indian records used for spelling variants; 8 share a key with KOSHA.
- APB Vol. IV/V: rule-based monograph parser (split at `Botanical Name:`, fixed headings, `Vernacular name` = Synonyms, heading needs a colon unless alone on its line), 50 + 50 monographs, each with its printed start page per section. Bangla names converted from Bijoy (SutonnyMJ) to Unicode by `kb/extract/bijoy.py` (own converter, 18 test cases), romanised names kept; 1 source glitch flagged (Kulekhara). Review list: `kb/reports/apb_bangla_names_review.csv`. Only Lagerstroemia speciosa is an image class. Therapeutic usages, posology and formulations have no Plant field and are kept verbatim in staging `aux.sections`; after the approved schema change, Therapeutic Usages, Posology and Contraindications are also Plant fields (`therapeutic_uses`, `posology`, `contraindications` as SourcedText with page).
- Red flags: 13 conditions (CLAUDE.md list + emergency signs: breathing, unconscious/seizure, suicide, poisoning/bites, injury, dengue/cholera/TB/HIV, organ failure), each with English, Bengali-script and romanised terms, plus age regexes for under-5; matcher `kb/safety/red_flags.py` (whole-word Latin, substring Bengali); 21 tests. Common treatable conditions (asthma, piles, burns, diarrhoea, epilepsy) are deliberately *not* blanket-flagged, only their emergency forms. `reviewed: false` until the user checks the Bangla terms.
- Descriptions: `kb/export_descriptions.py` → `data/processed/descriptions.json` (per species, one entry per source: verbatim leaf sentences in `text`, whole description in `full_text`, `source_id`, `page` or MPBD `url`; APB first). 22/30 classes covered (30 entries; Lagerstroemia also from APB Vol. IV pp. 50–51). No description in MPBD or APB IV/V: Azadirachta indica, Centella asiatica, Calophyllum inophyllum, Catharanthus roseus, Gynura procumbens, Senna siamea, Couroupita guianensis, Mikania micrantha (listed in `species_without_description.txt`; to complete in Phase 3). `ayurleaf.text_prototypes` now reads this format (`description_texts`).
- Bangladesh fields: `kb/bd_fields.py` computes `in_bd_official` (BD_TG/BD_EDL/APB_BD cited), `plants_found_in_bd` (denominator = all ingredients, so unlinked minerals lower it; documented), and `suitability()` returning score + fired rules (+3 listed in BD_TG/BD_EDL, else listed in APB_BD, else >50% of linked plants have an APB monograph; +2 found ≥ 0.8; +1 Bangla name); only official listings are `recommendable`, Indian-only ones are labelled "for information". `has_bangla_name` is a schema computed field. 5 tests.
- ml-reviewer (descriptions + text_prototypes): no blocking issues, no test leakage (prototypes come from KB text only, built per class from train-split names). Fixed: sentence splitter no longer cuts at abbreviations ("c. 10-20 cm"), leaf filter keeps only sentences whose subject is the leaf (flower sentences mentioning leaves dropped), prototype file now stores descriptions sha256, prompt template, texts per species and skipped species, empty-input guard, docstrings, UTF-8 reads. MPBD id=354 is O. basilicum var. purpurascens (same species, kept). Translit key now also maps v→b (Bati = Vati); ID registry regenerated (it was created this session, nothing referenced it).
- Method change (user, 2026-11-29): no OpenAI API in Phase 2. BD_TG is transcribed by Claude from the 300-dpi renders in 10-page batches (user check after each batch), copy-only, `UNCLEAR` for unreadable cells, one JSON per page in `data/processed/kb/raw/BD_TG/transcribed/` (`kb/extract/sources/bd_tg.py`, structurer row format); Tesseract cross-check of dose/duration numbers per page → `kb/reports/bd_tg_ocr_disagreements.csv`. AYUSH STGs by rules. The OpenAI structurer is kept for Phase 4. BD_TG batch 1 (pdf 1–10): front matter, no medicine tables; Index transcribed (guideline tables on printed pp. 21–68).
- BD_TG batch 2 (pdf 11–20): prose chapters recorded as short page notes (per user); the "Dosage according to age" table (pdf 19, printed 20) transcribed in full with its three notes as a page note for the safety layer; pdf 20 is the Gastro-enterology chapter divider.
- BD_TG batch 3 (pdf 21–30, printed 22–31): 178 rows from 9 table pages (Gastro-enterology 13 diseases + start of Respiratory: common cold, influenza; pdf 29 is a divider). 3 UNCLEAR cells (misaligned dosage forms, p23). Conventions recorded per page: list numbers dropped, spelling copied as printed (zoom-checked where unsure), contraindication text attached to the drug it names or the rows it visibly spans, centred merged cells to the whole block, doses printed a line off assigned in reading order only when counts and units agree (flagged). Tesseract 5.4.0 installed (TESSERACT_CMD in .env); OCR cross-check now compares numbers only (bug fixed: list markers like '2. 15-20' were read as 2.15): 1 disagreement, p26 Lebu '1.5-2.5 ml' (OCR '.5'; image confirms 1.5). Review page: `python -m kb.extract.sources.bd_tg review --pages 23,26`.
- User decisions after batch 3 review: transcript rows get `dose_alignment` (`inferred` on the 13 order-matched rows, pdf 25 Constipation and pdf 28 Hepatitis compound) and `dose_suspect` (pdf 22 Satamulayadi "500 ml", pdf 28 Mohapippanpak "250-500ml"); KB `SourcedText` gains `alignment`/`suspect` (schema change log); `kb/safety/dose_display.py` never shows a suspect dose ("dose unclear in source, consult a registered practitioner"). Red flags v2 (`reviewed: false`): lactation terms, liver_disease (hepatitis, cirrhosis, jaundice), child_diarrhoea (`all_of` child term + diarrhoea/dehydration term), blood_in_stool. Consequence: BD_TG hepatitis/cirrhosis remedies stay in the KB but are never offered; normalize must set `Disease.red_flag` from these rules.
- BD_TG batch 4 (pdf 31–40, printed 32–41): 139 rows from 8 table pages (Respiratory: whooping cough, pneumonia, bronchitis, bronchial asthma, rhinitis; Urinary: dysuria, retention, stone, haematuria, bed wetting, frequency, UTI); pdf 34 and 40 are chapter dividers (Urinary, Endocrine). 9 UNCLEAR cells (all pdf 39 UTI forms), 18 rows `dose_alignment=inferred` (pdf 32, 33, 39), 7 rows `dose_suspect`. Contraindication rule made explicit on pdf 31 (named drug > only note level with the block's merged route cell = whole block > beside rows) and re-applied to pdf 24 Diarrhoea. OCR check: 1 disagreement (pdf 39 Br. somneth ros '125', OCR '{25'; image confirms 125). Review page: pdf 32, 39.
- User decisions after batch 4 review: (1) `child_5_15` caution in `red_flags.yaml` v3 `cautions:` (not a red flag; remedy may be named, dose hidden: "child dose must be set by a registered practitioner"); under-5 stays a red flag. (2)+(3) `kb/safety/hazards.yaml` built only from APB_BD/KOSHA/BD_TG statements, every quote checked verbatim by the generator: toxic = Abrus precatorius (Kunch/Kuch), Aconitum ferox (Mithabish/Vatsanabha), Gloriosa superba, Citrullus colocynthis, Colchicum luteum (APB), Kuchila (BD_TG); heavy_metal = Makaradhwaja (mercury), Naga Bhasma (lead), Haratala/Rasamanikya (arsenic) (KOSHA); 13 unsure candidates for the user (Dhutura, Bach, Kupilu, Bhallataka, Parada, Hingula, Swarna sindur, the APB 'every Rasayan contains mercury' class rule, ...). Schema: `toxic`/`heavy_metal`/`hazard_ids` on Ingredient and Formulation. `kb/safety/dose_display.view_dose` applies all rules (red flag > heavy metal + child > suspect > toxic/heavy metal > child). (4) unknown frequency codes stay suspect. (5) `note_scope` on transcript rows: 103 rows in 19 blocks marked `block` (purple on the review page). Correction: the pdf 38 page note had called Swarna sindur a mercury-gold preparation; that was model knowledge, not printed, and is removed.
- BD_TG batch 5 (pdf 41–50, printed 42–51): 152 rows from 9 table pages (Endocrine: diabetes insipidus/mellitus; Skin & STD: scabies, ringworm, eczema, acne, psoriasis, leucoderma, urticaria, gonorrhoea); pdf 42 is the Skin & STD divider. 11 UNCLEAR cells (pdf 47 acne compound forms/routes, pdf 50 gonorrhoea forms), 7 rows inferred (pdf 48, 50), 6 rows dose_suspect (bd/tbs, '2-3m wks', 250-500 ml for a churna, 10-20 mg for a syrup, '2-2 3wks', '1.5mg+1.25mg powder'), 23 rows note_scope=block (pdf 41 diabetes). hazards.yaml: + Handa maruta (BD_TG pdf 48 'Some ingredients of Handa Maruta drug are higly toxic'), 'Rasa manikya' alias for Haratala/Rasamanikya; unsure list now 16 (+ Manitkya/Manikko ros, Harital, Gunj, Bhallataka note). Generator moved to `kb/safety/make_hazards.py`. OCR check: 1 disagreement (pdf 47 Trifola churna '7-14days', OCR '7-{4'; image confirms 14). Review page: pdf 47, 50.
- User decisions after batch 5 review: hazards.yaml v2 adds two researcher levels kept apart from source-backed entries (`decided_by: researcher`): `practitioner_only` (dose hidden, not labelled toxic) = Dhutura, Bach, Bhallataka, Parada, Hingula, Manashila, Rasa sindura, Swarna sindur (AFI checked: none of the five minerals is listed; only Pāradādi Lepa p2, Hiṅguleśvara Rasa / Māṇikya Rasa / Makaradhvaja in class 16 Rasa Yoga p4); `dose_dependent` (printed dose + "do not exceed this dose" + source quote) = Manasasij, Nagdhona, Erando oil. Kupilu added as alias of Kuchila (KOSHA#53 'Kupilu (Nux-vomica)' = BD_TG 'Strychnos nux-vomica'); Gunj not linked (no source gives its scientific name). Nirmali: no flag. Rasayan class rule not applied. Still unsure: Manitkya/Manikko ros, Harital, Gunj. Linking caution: MPBD lists 'Kuchila' for Coccinia grandis and 'Kalo Kunch' for Coix lachryma; hazard aliases are never matched against MPBD names. Schema: `practitioner_only`, `dose_dependent` on Ingredient/Formulation. Transcript rows get `route_conflict` (8 rows: pdf 46 Gandhok malam 'O.A' for an ointment, and the earlier inhaler/nasal/enema/smoked rows). red_flags.yaml v4: `std` (gonorrhoea, syphilis, genital ulcer/discharge, HIV; vaginal/white discharge left out pending the Female chapter).
- BD_TG batch 6 (pdf 51–60, printed 52–61): 128 rows from 8 table pages (end of Skin & STD: gonorrhoea, syphilis; Female: leucorrhoea/PID, dysmenorrhoea, puerperal disease, oligomenorrhoea; Nervous system: loss of memory, paralysis, insomnia); pdf 52 and 57 are dividers. 25 UNCLEAR cells (pdf 51 syphilis singles 6-9, pdf 60 insomnia compound forms/routes), 6 rows inferred, 0 suspect, 1 route_conflict (pdf 58 Jatamangshi 'TA' for an oral churna). OCR check: 0 disagreements. New source statements: 'Datura, kuchila has little poisonous' (pdf 59) and 'Large dose of sapeagandha causes deep sleep, paralysis of respiratory organ & even death' (pdf 60) -> proposals in hazards.yaml unsure. Kucila/Strychnos nuxvomica added as Kuchila aliases. Review page: pdf 51, 60.
- User decisions after batch 6: Datura -> toxic (BD_TG pdf 59 'Datura, kuchila has little poisonous'; pdf 62 'Dhatra is poisonous'; all spellings); Sarpagandha and opium -> practitioner_only (researcher); parod note -> note_scope block on the Syphilis compound block; Manitkya/Manikko/Manikyo ras -> Rasamanikya and Harital -> Haratala (heavy_metal, linked by user decision); Gunj unlinked; red_flags v5: pid, complicated_vaginal_discharge (all_of), postpartum, severe period bleeding terms in severe_bleeding. Purification pages get `display: false` + `reference_text` (no rows; `iter_kb_rows` skips them; tested).
- BD_TG batch 7 (pdf 61–71): 105 rows (rheumatoid arthritis, sciatica, nervous debility, rheumatism, gout); pdf 68–70 (purification + 'Notes on Some Excellent Drugs', which include emesis/purgation methods and an infant nutmeg dose) stored as reference text, display=false; pdf 67 general notes (adult doses, metal preparations max 2 weeks without break, abbreviations O.A/T.A/QDS/B.D./T.D.S/O.D.) kept in its page note; references -> `docs/bd_tg_references.md`. OCR: 1 miss (pdf 65 line dropped by OCR). Review page: pdf 62, 66.
- BD_TG transcription complete: 71/71 pages, 702 rows, 50 diseases, 41 table pages; 60 UNCLEAR cells (40 rows), 44 inferred, 21 suspect, 13 route_conflict, 135 block-scope notes, 4 OCR disagreements (all resolved on the image); 118 rows (7 diseases) blocked by red flags; 36 rows match hazards (toxic 15, heavy_metal 5, practitioner_only 16, dose_dependent 1). Summary: `kb/reports/bd_tg_summary.json` (`python -m kb.extract.sources.bd_tg summary`). Remaining for the BD_TG task: convert transcripts to KB records (staging), verification sample + kb-verifier.
- User decisions after batch 7: red_flags v6 (haematemesis/malena/black stool terms; new haematuria, pneumonia); hazards: Makardwaj -> Makaradhwaja (heavy_metal), Erondo/Eronda -> Erando oil, castor oil linked because KOSHA#28 states 'Eranda Taila (Castor Oil)'; notes section stays display=false; heavy-metal display adds the BD_TG p. 68 two-week note (tested); reference 13 marked possible duplicate.
- BD_TG records: `kb/extract/sources/bd_tg_records.py` -> `staging/BD_TG.jsonl`: 50 diseases (10 red-flagged), 585 formulations (one per drug name; doses per disease never merged, 698 doses + 4 UNCLEAR not stored, 299 contraindications), route kept in `aux.routes` (no schema field), hazard flags from hazards.yaml; 13 formulations share an id with KOSHA and 2 with AFI via translit_key. Verification (`kb/verify.py`, 15% = 105 rows, 4 kb-verifier runs against page crops): field accuracy 931/945 = 98.5%, record accuracy 91/105 = 86.7%, 0 added; main pattern: block-level 'Not yet known.' applied inconsistently (13 of 14 errors). Report: `kb/reports/BD_TG_verification.md`. Open: rule decision and one re-application pass.
- BD_TG final consistency pass (user decisions after verification): one layout-independent note rule re-applied to all 41 table pages (230 cells, 459 rows block-scope); legible but ambiguous cells copied with `form_alignment`/`route_alignment`/`dose_alignment=ambiguous` (0 UNCLEAR left, was 60); 26 more inferred doses set suspect where the drug's own line disagrees (29/44); `SourcedText` gains `route`/`route_conflict`/`care_level` and alignment `ambiguous` (schema change log); `dose_display` adds the external-use and route-unclear messages and the hospital-level rule (tested). Staged: 701 doses, 511 contraindications, 19 route conflicts. Hand check of the 44 inferred doses: `python -m kb.extract.sources.bd_tg inferred` -> `data/processed/kb/review/bd_tg_inferred_doses.html`.
- AYUSH STG 2017 (rule-based, `kb/extract/sources/ayush_stg.py`): PyMuPDF `find_tables` for cell boxes, cell text rebuilt from characters (superscript footnote digits kept in `aux.footnotes`), caption -> care level (`at level N`), headerless tables continue the previous medicine table when their columns line up (shift-tolerant; two-column pages excluded), wrapped lines split off by find_tables merged into the row above (same table only), sub-heading rows kept as `group`. Routes only where printed (header 'Orally', sub-headings 'Drugs for external/local/internal ...', caption 'Medicines used for Yoni ...', cells 'For External Application'): 67/793 rows. Every cell verified twice: 4,680/4,680 on the page text (4,678 exact, 2 all-tokens) and identical in characters to find_tables' own text; 2 rows rejected (no drug name, pdf 193/242). Result: 793 rows -> 44 diseases (38 chapters + 6 red-flagged caption/sub-heading diseases: Dengue fever, heavy-bleeding Kashtaartava, 4 acute/early stroke groups), 559 formulations, 793 doses (levels 1: 377, 2: 335, 3: 37, none: 44), 613 anupana; 21 share an id with BD_TG, 76 with KOSHA. Parse report: `kb/reports/ayush_stg_2017_parse.json`. Display: 369 doses hidden as hospital level, 726 carry 'route unclear' (no route column; decision pending). kb-verifier sample still to run.
- User decisions after STG 2017 (2026-11-29): `SourcedText.route_basis` (`source`/`rule`; schema change log) and the researcher oral rule `kb/config/route_rules.yaml` + `kb/extract/route_rule.py` (oral only if form churna/vati/kwatha/asava/arishta/avaleha/ghrita/swarasa incl. their printed English names, a real anupana printed, no external heading or route word, no taila/lepa/malahara in the name). red_flags.yaml v7 (`reviewed: false`): stroke + pakshaghata/pakshavadha/ekanga roga, malaria, breathing difficulty terms, `prolonged_fever` (fever AND >3 days); influenza stays allowed.
- BD_TG re-check (kb-verifier, 39 of the 342 changed rows, stratified): 312/312 fields correct (before fixes, whole-source sample: 98.5%); 4 flag fixes applied (pdf 33 Karpur/Menthol/Kaph ketu ambiguous, pdf 50 Gulancha suspect); note rule compares notes ignoring final punctuation (pdf 27, 7 cells). Open rule questions R1/R3/R4 and Dhatura mixed route in `kb/reports/BD_TG_verification.md`.
- AYUSH STGs (all three, same rule-based parser): STG 2017 795 rows / 559 formulations / 46 diseases; metabolic 117 / 98 / 5; dermatological 127 / 117 / 4. kb-verifier: STG 2017 947/952 fields (99.5%), metabolic 144/144, dermatological 141/152 strict (92.8%); all flagged errors fixed except one route_basis-only row (reports `kb/reports/AYUSH_STG_*_verification.md`). Parser additions from verification: merged cells to the first column they cover, vertically merged cells fill down, chapter from title page / table of contents, care level from 'At Level N' headings (metabolic, dermatological; `level_basis`), sub-headings and short headings above tables as group/route, printed route words in any cell, external caption route vs meal timing -> route_conflict, 'Nil'/timing-only anupana not an anupana, misprinted or empty dose -> suspect, 'Dose (per day)' header kept in the dose text, fake-bold overprint read once. Not extracted: dermatological pdf 70-72 (Dadru Kushtha table prints no column header). Review lists for the researcher: `kb/reports/ayush_stg_review_lists.md`.
- safety-reviewer (dose display, route rule, STG staging, red flags): fixed: `view_dose` now takes a required `DoseContext` (no defaults; `display_dose` removed), blocks doses whose `disease_id` is a red-flagged Disease, treats `ambiguous` as suspect (schema validator enforces the KB_SCHEMA rule; BD_TG re-staged), reports every reason a dose is hidden, labels Indian-source doses 'for information only'; one shared external-route word list (+ test over every staged printed route); red_flags v8 (`reviewed: false`): punctuation/hyphen normalisation, English plurals, ব্যাথা/এটাক/পোয়াতি/গর্ভ/garbhini/haemoptysis/paralysed/fainting, prolonged_fever number words, ages only with age context ('pain for 6 months', 'বয়স ৩৪ বছর' no longer flag a child); oral rule also checks the duration cell and more external words. Carried to normalize/build and Phase 4: hazard flags must be OR'd across every per-source record of a formulation id and taken from KOSHA/AFI ingredient lists (e.g. Sanjivani Vati F0008: KOSHA lists Vatsanabha + Bhallataka, STG record has none); name variants (Arogyavardhini Rasa / Vati / Arogyvardhini; Chandramrut / Chandrmrut) need a linking decision; KOSHA doses have no page (cite `raw_text_ref`); rank by `BD_OFFICIAL_SOURCES`, not origin; the answer layer must also drop doses for indications other than the queried disease.
- User decisions 2026-11-30, BD_TG: note rules in code (`kb/extract/sources/bd_tg_notes.py`, tested): BD_TG draws no rule between groups, so every general note applies to every row of its disease on the page (exceptions list `kb/config/bd_tg_note_scope.yaml`, empty); two general notes -> both; 'Not yet known' dropped next to any other note; 208 cells changed. pdf 62 Dhatura -> route_conflict.
- Display rules (`kb/safety/dose_display.py`, tested): mixed routes -> 'Source lists both oral and external use; ask a registered practitioner which applies.'; unknown route hides the dose for external-type preparations (taila/oil, lepa, malahara, vapour, ointment/cream, inhaler); toxic + child 5-15 -> no remedy. red_flags v9 (`reviewed: false`): `child_age_unknown` (a child named without an age -> ask the age, treated as under 5 until given; `needs_child_age`), Asrugdara, Apasmara/epilepsy, Jalodara/ascites (new `ascites` flag), typhoid, kala-azar, chikungunya, COVID, tetanus, measles, nipah; their STG chapters are red-flagged.
- STG: per-day dose header with a per-dose frequency -> dose_suspect (17 metabolic doses); Gout 'internal/external' captions keep blocking the oral rule; Khanda/Paka and Sattwa added to the oral rule forms. Dermatological Dadru Kushtha table (pdf 70-72, no printed header) hand-transcribed (`kb/extract/sources/stg_manual.py`, 33 rows, every cell found on the page text layer; review page `data/processed/kb/review/ayush_stg_dermatological_manual.html`).
- Normalize (`kb/normalize.py`, tested): pure spelling variants auto-linked (same suffix class; only vowel-for-vowel or an added/dropped 'a' may differ: 112 ids, `kb/reports/name_variants_auto.csv`); suffix variants listed for the researcher (187 pairs, `kb/reports/name_variants_suffix.csv`; decisions go to `kb/config/aliases.yaml`); hazard flags spread across sources by formulation id, most cautious wins (34 records gained a flag, e.g. Sanjivani Vati STG records from KOSHA Vatsanabha + Bhallataka; `kb/reports/hazard_propagation.csv`); diseases: red flags recomputed, GRAYU MeSH only when a label equals the English name, Bangla search names from `kb/config/disease_names_bn.yaml` (drafted by Claude, `reviewed: false`, search vocabulary only); ingredients linked to plants only via a printed scientific name or an unambiguous plant name (302 of 1,267; the rest in `kb/reports/unresolved_plants.csv`).
- Build (`kb/build.py`, tested): 1,429 formulations (554 in a Bangladeshi official source), 100 diseases (19 red-flagged), 756 plants; 1,947 dose entries never merged across sources; every record validates. Output `data/processed/kb/{plants,diseases,formulations}.jsonl`, summary `kb/reports/summary.md`.
- Verification of the remaining sources (kb-verifier; reports `kb/reports/<SOURCE>_verification.md`): MPBD 481/490 (98.2%), KOSHA 312/325 (96.0%), AFI 116/116, APB Vol. IV+V 194/200 (97.0%), GRAYU 617/618 (99.8%). Fixed after verification: KOSHA hazard check at ingest (29 formulations flagged) and ingredient parsing; MPBD 100-character cell cuts, English names in the Bangla cell, synonyms; APB figure captions and prose in Part Used, malformed Bangla name kept out until reviewed; GRAYU '/' alternatives and line breaks.
- Final safety-reviewer pass (2026-11-30), fixed: hazard aliases of 6+ letters also match as the start of a compound name and after a fused maha/laghu/brihat (Ahiphenasob -> opium, Mahabhallataka, Paradadi, Sarpagandhaghana); hazards also found through the linked plant's scientific name (Chandraprabha 'Vacha' -> Acorus -> bach) and spread across suffix-variant groups incl. bare names (all Arogyavardhini Rasa/Vati/gutika/bardhini records -> parada); 65 records gained a hazard. red_flags v10: the child's age counts only when tied to the child word ('I am 35 years old, my son ...' now asks the age), more child words, word-bounded Bangla forms (no hit on মেয়েরা, কিশোরগঞ্জ), ASCII digits with Bangla units. `bd_fields.suitability(..., disease_id=)`: 'Bangladesh recommendation' only if a BD official source lists the formulation for the queried disease. Display: route read from the dose text when none is printed; more external-type words (tel, malam, malham, prolep); `view_anupana` gate. BD_TG type ignores ambiguous form cells; merged type = majority of sources (Triphala Churna back to churna). Open decisions in the Phase 2 summary to the user.
- User decisions at Phase 2 close (2026-11-30): hazards.yaml (`reviewed: false`) + Malla Naga / Naga Guti -> heavy_metal (lead) via KOSHA #157 'Naga (Lead)'; no allowed source quote for Vishatinduka (Kuchila), Vacha (Bach) or Malla Sindura -> practitioner_only, decided_by researcher; Eranda seeds -> practitioner_only (castor-oil limit not used). Schema: `SourcedText.ref` (KOSHA entries cited 'KOSHA #53') and `Formulation.external_type` (computed at build; 157 formulations). Mixed OA/TA route on an external-type preparation hides the dose. red_flags v11 (`reviewed: false`): depression (with a mental-health help message, also on suicide/self-harm), retention of urine, whooping cough, glaucoma, adult bed wetting (`query_only`, `unless_flags`: a child's bed wetting follows the child rules). APB Precautions / Adverse Effects / Pregnancy and lactation -> Plant contraindications with page (V4 136, V5 146 entries). Build: 1,429 formulations, 100 diseases (23 red-flagged), 756 plants.

---

## Phase 3: Plant model experiments (Feature 2)

- [ ] Check and complete `data/processed/descriptions.json` produced in Phase 2
- [ ] Build text prototypes
- [ ] Baselines in `ml/tools/baselines.py`: ResNet50, EfficientNetV2-S, ConvNeXt-T, ViT-B/16, Swin-T (standard linear head), with the same splits and training budget
- [ ] BioCLIP zero-shot and linear-probe baseline (open_clip, `hf-hub:imageomics/bioclip`)
- [ ] Main model, grouped split, 3 seeds
- [ ] Leave-one-dataset-out (`scripts/run_lodo.sh`), 3 seeds per held-out source
- [ ] Open-set: choose 3–5 held-out species; report AUROC and FPR@95TPR (max-cosine and energy)
- [ ] Few-shot: 5/10/20 images per class for a subset of classes
- [ ] Ablation: base → +text prototypes → +source invariance → full
- [ ] Grad-CAM figures: our model vs best baseline on the same images, including LODO failure cases
- [ ] `ml/tools/make_tables.py`: aggregate `runs/**/results.json` into mean ± std CSV and LaTeX tables, plus a significance test (paired t-test or Wilcoxon across seeds) against the best baseline
- [ ] Log every run in `docs/EXPERIMENTS.md`

**Done when:** all tables are generated from `results.json` files and `ml-reviewer` reports no protocol problems.

Open items:
- Leave-one-dataset-out: the four datasets share few species, so a held-out dataset would be mostly unseen classes. Decide the LODO design after the Phase 1 dataset report. Phase 1 result: only 5 species occur in more than one source (Neem and Centella in 3; Justicia, Lagerstroemia, Coccinia in 2), so LODO test sets have 2–5 species.
- From the Phase 1 ml-reviewer (not blocking, decide before training):
  - Embedding-based train→test near-copy audit (e.g. DINOv2/CLIP cosine + SSIM) per split and per LODO fold; phash groups are a lower bound on this data.
  - Review all 77 cross-species pairs at phash distance ≤ 2 (`data/processed/duplicates.csv`) for label errors; handle any via config/exclude list, never `data/raw`.
  - Open-set: Gustavia comes only from MedicinalLeafBD, so open-set inside LODO mixes domain shift; report open-set for the random split (and the MedicinalLeafBD-held-out fold), plus K-held-out-species rotations.
  - Source and species are confounded for 25 of 30 species: report per-source accuracy; the domain-adversarial loss may fight classification.
  - Enforce `ml/configs/classes.yaml` in training (filter manifest, assert the class set).
  - Actual split is ~71.4/14.3/14.3 (`round(1/frac)` folds), not 70/15/15; report real counts. Consider a separate `split_seed`.
  - Pin Pillow/imagehash/scipy/numpy/scikit-learn versions; store the manifest sha256 in each run's `config.json`.
  - cudnn determinism / DataLoader generator not set: state "not bit-reproducible" or set them.
  - Augmented copies were removed from `data/raw` by hand, so the pipeline cannot be rebuilt from the public downloads; consider keeping the originals and expressing the exclusion as a versioned exclude list.
- From the Phase 2 ml-reviewer (decide before training with text prototypes):
  - 8 of 30 classes have no description (`data/processed/species_without_description.txt`); `train.py:84-86` will refuse to train with text prototypes. Options: add descriptions from another citable flora (cleanest), learnable prototypes for the 8 (muddies the ablation), or drop classes (not acceptable: breaks comparison and LODO).
  - Freeze the prompt template, leaf-sentence filter and encoder before looking at any test number.
  - `train.py` should copy `descriptions_sha256` from the prototype file into `config.json`/`results.json`; add a CPU test that `load_text_prototypes` fails on a missing class.

Notes:

---

## Phase 4: RAG pipeline (Feature 1)

- [ ] Embedding benchmark: bge-m3 vs multilingual-e5 on a 50-query disease-name test (Bangla, English, Sanskrit, misspellings); pick by Recall@5
- [ ] `kb/index.py`: build the Chroma collections (diseases with synonyms, formulations)
- [ ] `backend/app/rag/resolve.py`: user text → canonical disease (synonym exact match first, then vector search, with a confidence threshold and "did you mean" fallback)
- [ ] `backend/app/rag/retrieve.py`: disease → formulations from Bangladeshi and Indian sources separately
- [ ] `backend/app/rag/suitability.py`: rule-based Bangladesh score, each rule explainable in the output
- [ ] `backend/app/rag/safety.py`: red flags, dose-source checks, disclaimer
- [ ] `backend/app/rag/prompt.py` + `backend/app/llm.py`: grounded prompt, JSON-structured answer, provider from `.env`
- [ ] Post-check: every dose and formulation name in the LLM output must appear in the retrieved records, otherwise reject and fall back to a template answer
- [ ] Eval set `kb/eval/queries.jsonl`: 150 queries (Bangla/English/misspelled/red-flag/out-of-scope)
- [ ] Metrics: resolver Recall@1/@5 and MRR; answer faithfulness (claims supported by retrieved records); red-flag recall; comparison of RAG vs the same LLM without retrieval
- [ ] `safety-reviewer` pass

Requirements carried over from Phase 2:
- Never show a dose with `suspect=true`; use `kb.safety.dose_display.display_dose` (shows "dose unclear in source, consult a registered practitioner").
- `kb/safety/red_flags.yaml` (v3, with `cautions`) and `kb/safety/hazards.yaml` must be reviewed by the user (`reviewed: true`) before Phase 4 ships; diseases matching a red flag (e.g. hepatitis, cirrhosis) get no remedy even though their BD_TG rows are in the KB.
- All dose display goes through `kb.safety.dose_display.view_dose` (red flags, child caution, suspect, toxic, heavy metal).
- A null contraindication means "nothing printed beside this row", not "no contraindication": never present it as "none" (BD_TG verification).
- Heavy-metal formulations always show the BD_TG p. 68 note (`METAL_DURATION_WARNING`).
- The OpenAI structurer (`kb/extract/llm_structurer.py`) is kept for this phase only (user decision 2026-11-29).

**Done when:** the eval script produces a results table and safety review passes.

Notes:

---

## Phase 5: Backend (FastAPI)

- [ ] `backend/app/main.py`: app, CORS for the frontend, startup loading of the plant model, Chroma, and the KB
- [ ] `POST /api/remedy` `{query, lang}` → structured answer (recommended for BD, other options, warnings, sources, disclaimer)
- [ ] `POST /api/identify` (image upload) → species or unknown, top-3, similarity, plant record, formulations containing it
- [ ] `GET /api/plants/{id}`, `GET /api/diseases/search?q=`
- [ ] `GET /health`
- [ ] Input limits (image size/type, query length) and clear error messages
- [ ] Tests with FastAPI TestClient (model and LLM mocked)

**Done when:** all endpoints are tested and documented in the auto-generated `/docs`.

Notes:

---

## Phase 6: Frontend (Next.js)

- [ ] App Router + TypeScript + Tailwind; Bangla/English toggle (Bangla font: Hind Siliguri or Noto Sans Bengali)
- [ ] Home: the two features, plus a clear disclaimer
- [ ] Remedy search: input with examples, result cards (recommended for Bangladesh / other sources / traditional use), source citations, red-flag banner
- [ ] Plant identification: upload or camera capture, preview, result with confidence, "unknown plant" state, link to plant detail
- [ ] Plant detail page: names (scientific, Bangla, Sanskrit), uses, related formulations, sources
- [ ] About page: method, data sources with licenses, limitations, team
- [ ] Loading, error, and empty states; mobile-first layout
- [ ] API base URL from env

**Done when:** both flows work end-to-end against the local backend on mobile and desktop widths.

Notes:

---

## Phase 7: Thesis and paper artifacts

- [ ] Figures: system architecture, model architecture, LODO bar chart, open-set ROC, Grad-CAM grid, confusion matrix
- [ ] All tables regenerated from `runs/` with one command
- [ ] Expert validation sheet for an Ayurvedic practitioner (50–100 answers, agree/disagree + comments) and an agreement summary script
- [ ] Limitations section notes: National Formulary (BNAF) not available online; folk-use data; dataset sizes
- [ ] Dataset and KB release notes (licenses, citations, permissions obtained)

Notes:

---

## Future work

- MPDB 2.0 (medicinalplantbd.com) could be added later as another Bangladeshi plant source.
