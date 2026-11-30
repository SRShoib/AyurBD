# AFI verification report

Source: Ayurvedic Formulary of India, Part II, formulation list (`afi_part2_list.pdf`, 5 pages,
text layer). Extraction: `kb/extract/sources/afi.py` (rule-based) → 191 name-only Formulation
records (IAST names with ASCII variants; page = PDF page, the list has no printed numbers).

## Sample and results

- Sample: 29 of 191 records (15%), seeded (`python -m kb.verify AFI`).
- File: `kb/reports/AFI_sample.jsonl`.
- Checked by one `kb-verifier` run against the page text.
- 4 fields per record: name as printed (with diacritics), name_variants (derived only from
  the name), page, class.

| Records | Fields | Correct | Missing | Wrong | Added | Records without error |
|---|---|---|---|---|---|---|
| 29 | 116 | 116 | 0 | 0 | 0 | 29 |

- **Field-level accuracy: 116 / 116 = 100%. Record-level accuracy: 29 / 29.**
- Every variant is the exact diacritic-stripped form of the name.
- The class label is correctly carried over a page break.
- The sampled names match no hazard alias. Rasa Yoga names are deliberately not flagged by
  name (`hazards.yaml` not_applied rule).
