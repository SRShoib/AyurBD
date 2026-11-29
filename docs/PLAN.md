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

- [ ] `kb/schema.py`: pydantic models for Formulation, Disease, Plant, and the links between them
- [ ] `kb/ingest/mpbd.py`: `mpbd_plants.csv` → Plant records (names, family, parts used, traditional uses in Bangladesh)
- [ ] `kb/ingest/kosha.py`: Kosha JSON → records
- [ ] `kb/ingest/grayu.py`: GRAYU supplementary tables S1, S2 (docx) → formulation–disease links
- [ ] `kb/extract/pdf_text.py`: PDF → per-page text (pdfplumber/PyMuPDF; OCR fallback flagged)
- [ ] `kb/extract/llm_structurer.py`: page text → schema JSON, copy-only prompt, raw text kept alongside
- [ ] Extract `BD_TG` first (primary source: disease → formulations with dose, anupana, page)
- [ ] Extract `BD_EDL` (formulation list)
- [ ] Extract the Bangladesh Pharmacopeia Vol. IV and Vol. V (plants: names incl. Bangla, parts used, important formulations, therapeutic uses)
- [ ] Extract Ayush STGs: `AYUSH_STG_2017`, `AYUSH_STG_metabolic`, other topics (disease → formulations with dose, anupana, page)
- [ ] `kb/normalize.py`: transliteration variants merged (Punarnavasava / Punarnavashava), plant names linked to scientific names, diseases linked to English and Bangla names and synonyms
- [ ] Bangladesh fields: `in_bd_official`, `plants_found_in_bd`, `has_bangla_name`
- [ ] Export leaf descriptions for the image-model species (final class list from Phase 1) from `APB_BD_V4`, `APB_BD_V5` and `MPBD` to `data/processed/descriptions.json`, each with source and page (for MPBD, the record's `source_url` in place of a page); list species with no description
- [ ] `kb/safety/red_flags.yaml`
- [ ] Verification samples and reports per source (`kb-verifier`), with the error rate recorded
- [ ] `kb/build.py`: writes `data/processed/kb/*.jsonl` and a summary report

**Done when:** all records validate, verification reports exist, and the extraction error rate is recorded.

Notes:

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
