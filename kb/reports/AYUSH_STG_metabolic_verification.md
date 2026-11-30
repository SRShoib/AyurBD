# AYUSH_STG_metabolic verification report

Source: *Standard Treatment Guidelines in Ayurveda on Metabolic Disorders* (text layer).
Chapters: Diabetes Mellitus, Dyslipidemia, Gout, Non-Alcoholic Fatty Liver Disease, Obesity.

Extraction: the same rule-based parser as STG 2017 (`kb/extract/sources/ayush_stg.py`), with
three differences for this book:

- **Chapter:** there is no running header, so the chapter comes from the chapter title page
  or from the table of contents.
- **Captions:** some print only "Table 7:".
- **Care level:** taken from the caption when it names one, otherwise from the last "At
  Level N" section heading of the chapter. `level_basis` records which.

In-extraction checks: 824/824 cells are on the page text and match find_tables. 0 rows were
rejected.

## Sample and results

- Sample: 18 of 117 rows (15%), seeded (`python -m kb.verify AYUSH_STG_metabolic`).
- File: `kb/reports/AYUSH_STG_metabolic_sample.jsonl`.
- Checked by one `kb-verifier` run against page text and renders, 8 fields per row.

| Rows | Fields | Correct | Missing | Wrong | Added | Rows without error |
|---|---|---|---|---|---|---|
| 18 | 144 | 144 | 0 | 0 | 0 | 18 |

- **Field-level accuracy: 144 / 144 = 100%. Record-level accuracy: 18 / 18.**
- Every care level is the "At Level N" section the table is printed in.

## Changes after verification

1. **Dose header qualifier kept.** The headers "Dose (per day)" / "Dose/ day" now open the
   stored dose text, e.g. "Dose (per day): 250-500mg; Before meal; 30 days". This affects 27
   rows; the header is also stored in raw (`dose_header`).
2. **Caption footnotes removed.** Superscript reference numbers are no longer run into
   caption text ("Late advocacy18,25").
3. **Route printed in the anupana column.** When the cell says e.g. "External application",
   it is used as the route and not stored as an anupana.

## Points for the human check

- **The source contradicts itself.** These are kept verbatim; decide whether to mark them
  suspect.
  - A "per day" header next to "twice a day" / "thrice a day" / "BD" in the cells (pp. 41,
    44, 62).
  - "60-80 ml in two divided doses" next to "Thrice a day for 2-3 months" (pdf 78 Triphala
    kwatha; similar on pdf 79 and 81).
- **Gout captions say "for internal/external medication".** "external" is an external-heading
  word in the oral rule, so every Gout row gets no rule route ("route unclear"). Should a
  caption naming both internal and external count as an external heading?
