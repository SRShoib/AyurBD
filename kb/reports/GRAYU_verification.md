# GRAYU verification report

Source: GRAYU supplementary tables S1 (Ayurvedic term → English description, 941 rows) and S2
(disease term → DOID / MeSH / SYMP, 535 rows), `data/raw/kb/grayu/grayu_supplementary.docx`.
Ingest: `kb/ingest/grayu.py` (stdlib zipfile + XML). Used only as disease vocabulary.

## Sample and results

- Sample: 148 of 1,476 entries (10%: 90 S1, 58 S2), seeded (`python -m kb.verify GRAYU_terms
  --fraction 0.10`).
- File: `kb/reports/GRAYU_terms_sample.jsonl`.
- Checked by one `kb-verifier` run. Each parsed field was compared with the raw table cells
  kept in the record.
- Whole-file checks: row numbering is continuous, and every S2 identifier column holds only
  ids of its own type.

| Entries | Fields | Correct | Missing | Wrong | Added | Entries without error |
|---|---|---|---|---|---|---|
| 148 | 618 | 617 | 0 | 1 | 0 | 147 |

- **Field-level accuracy: 617 / 618 = 99.8%.**
- **Caveat:** the raw cells come from the same reader. A reader fault common to both would not
  show up here.

## Errors and what was changed

1. **"/" alternatives in S1 terms were not split** (1 error: "Mootra /Mutra"; 4 rows in the
   file). S1 terms are now split on ";" and "/".
2. **Cell reader hardening.** Line breaks and tabs in a cell now become spaces (the docx has
   5 line breaks and 1 tab), and non-breaking hyphens become "-".
   - Checked on this docx: it has no merged cells (gridSpan / vMerge), content controls or
     nested-table structures, so the reader's other weak points do not apply.
3. Re-ingested: 941 S1 + 535 S2 rows, unchanged counts.

## How normalize uses it (guards against source errors)

- S2 MeSH ids are used only when a label equals the disease's English name. This avoids the
  source's mis-mappings, e.g. "Ajirna" → "Dysplastic Nevus Syndrome; Pyrosis" and "Chardi" →
  "Intellectual Disability".
- S1 descriptions become synonyms only for an exact Ayurvedic name match, and only if they
  are 6 words or fewer.
- S2 DOIDs are copied as written (`DOID_10041`, underscore).
