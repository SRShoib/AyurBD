# APB_BD_V4 and APB_BD_V5 verification report

Source: Ayurvedic Pharmacopeia of Bangladesh, Part I, Vol. IV and Vol. V (2021, text layer;
Bangla names in Bijoy encoding). Extraction: `kb/extract/sources/apb.py` (rule-based) → 50 +
50 Plant records. (This report covers both volumes; `APB_BD_V5_verification.md` points here.)

## Sample and results (sample drawn before the fixes below)

- Sample: 10 records per volume (20%), seeded (`python -m kb.verify APB_BD_V4 --fraction
  0.2`, same for V5).
- Files: `kb/reports/APB_BD_V4_sample.jsonl`, `kb/reports/APB_BD_V5_sample.jsonl`.
- Checked by one `kb-verifier` run against the page text, including the following pages
  where a monograph continues.
- 10 fields per record: scientific_name, family, names_sanskrit, names_english,
  names_bangla (plausibility of the converted Bijoy text), parts_used, therapeutic_uses,
  posology, contraindications, printed pages.

| Volume | Records | Fields | Correct | Missing | Wrong | Added | Records without error |
|---|---|---|---|---|---|---|---|
| Vol. IV | 10 | 100 | 96 | 0 | 4 | 0 | 6 |
| Vol. V | 10 | 100 | 98 | 0 | 2 | 0 | 9 |
| **Total** | **20** | **200** | **194** | **0** | **6** | **0** | **15** |

- **Field-level accuracy: 194 / 200 = 97.0%. Record-level accuracy: 15 / 20.**
- Therapeutic uses, posology and contraindications matched the page word for word in all 54
  texts.
- All printed page numbers were correct, and nothing was invented.

## Errors and what was changed (re-checked on every flagged record)

1. **Picture captions appended to "Part Used"** (4 errors). Examples: "Fig. Momordica dioica
   Roxb. ex Willd." at the top of the next page. The caption filter only knew numbered
   figures; it now also drops "Fig. <botanical name>" lines, and `parse_parts` cuts at
   "Fig.".
2. **Prose in "Part Used"** (1 error). Example: "The whole plant, ... and ashes of the plant
   are extensively used". Articles and trailing clauses are now cut:
   ["whole plant", "roots", "seeds", "ashes"].
3. **A malformed Bijoy→Unicode name** (1 error). Asteracantha longifolia "কোকিলা্ক্ষ" was
   flagged by the converter but still stored. A converted name with a reported problem is
   now kept out of `names_bangla` until reviewed, and the printed romanised names stay.
   Review list: `kb/reports/apb_bangla_names_review.csv`.

## Points for the human check (not counted)

- **Safety text under other headings does not reach `contraindications`.** Examples: Adverse
  Effects / Precautions / "Pregnancy and lactation" (Crocus: contraindicated in pregnancy;
  Macrotyloma: not for small children or pregnant/lactating women; Colchicum: poisonous).
  Storing them needs a schema decision.
- **Source values that look wrong are copied as printed.** Examples: Achyranthes posology
  "500-700 gm" (probably mg); Curcuma amada "Decoction 1-3 ml"; Scindapsus officinalis
  English name "Sweet flag" (usually Acorus calamus).
- **`leaf_description` is not set from the Macroscopic Description.** The leaf text for the
  image model comes from `kb/export_descriptions.py`.
