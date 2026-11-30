# AYUSH_STG_dermatological verification report

Source: *Standard Treatment Guidelines in Ayurveda on Dermatological Disorders*, Ayush
Vertical, DGHS, 2026 (text layer). Chapters: Dermatitis, Dermatophytosis, Psoriasis,
Urticaria, Vitiligo.

Extraction: the same rule-based parser (`kb/extract/sources/ayush_stg.py`), with the
metabolic-book additions (chapter from the title page or contents, levels from "At Level N"
headings). This book also needs:
- captions "Table No: 10" / "Table no. 11:";
- one fake-bold header printed twice is read once.

In-extraction checks: 840 cells; 839 are exact on the page text, 1 has every word present,
and all 840 match find_tables. 0 rows were rejected.

**Not extracted:** pdf 70–72, "Table 9: Ayurvedic Formulations for Management of Dadru
Kushtha" (Dermatophytosis). The table prints no column header, so its columns cannot be
assigned by rule, and the Dermatophytosis chapter has no extracted rows. See
`kb/reports/ayush_stg_review_lists.md`.

## Sample and results (sample drawn before the fixes below)

- Sample: 19 of 127 rows (15%), seeded (`python -m kb.verify AYUSH_STG_dermatological`).
- File: `kb/reports/AYUSH_STG_dermatological_sample.jsonl`.
- Checked by one `kb-verifier` run against page text and renders, 8 fields per row.

| Count | Rows | Fields | Correct | Missing | Wrong | Added | Rows without error |
|---|---|---|---|---|---|---|---|
| strict | 19 | 152 | 141 | 7 | 4 | 0 | 10 |
| route_basis-only errors counted correct | 19 | 152 | 144 | 7 | 1 | 0 | 13 |

- **Field-level accuracy: 141 / 152 = 92.8% (strict); 144 / 152 = 94.7% (lenient).**
- No invented content. Drug, dose, time, duration and anupana were all correct.
- The errors are 6 missing routes, 1 missing merged dosage form, 1 wrong caption grouping and
  3 route_basis values ("rule" where the source prints an "INTERNAL MEDICATIONS" heading).
- All 19 care levels were correct.

## Changes after verification

Each flagged row was re-checked by script against the expected value: 18 of 19 now pass.

1. **Route headings inside tables are kept across pages.** "INTERNAL MEDICATIONS:" /
   "EXTERNAL MEDICATIONS:" are now kept as group and route. Before, they were read into the
   S.No. column and lost, and a header repeated on the next page reset the group.
2. **Short headings directly above a table become its group and route.** Examples:
   "External Applications", "b. Bahir Parimarjana Chikitsa". Running headers and footers are
   excluded.
3. **More route words are recognised:** "Ext application", "E/A", "apply on affected area".
4. **Vertically merged cells fill down.** A form cell spanning several rows (e.g. "Gutika"
   for three drugs) now fills the rows it covers. Empty cells are never filled.
5. **Remaining (basis only):** pdf 130 Sutasekhara rasa. "Internal Medications" is printed
   above the caption, so the route "oral" comes from the rule, not the source. The route
   value is correct.

## Points for the human check

- **The rule's form list** now also accepts "Khanda"/"Paka" and "Sattwa", with the same
  anupana condition (user decision 2026-11-30).
- **Doses whose meaning depends on their qualifier** must be shown whole. Example: Trivrut
  churna "2-3 g or 15-20 g for shodhana", where 15–20 g is a purgation dose.
- **A frequency printed in the Duration column**, e.g. Laghu Sutashekhara Rasa "Two times a
  day". It is copied as printed; do not label it "Duration" in the UI.

## Hand transcript of the Dadru Kushtha table (user decision 2026-11-30)

- pdf 70–72, "Table 9: Ayurvedic Formulations for Management of Dadru Kushtha": 33 rows (21
  internal, 12 external).
- Transcribed by hand from 200-dpi renders into
  `data/processed/kb/raw/AYUSH_STG_dermatological/manual/dadru_table9.json`
  (`kb/extract/sources/stg_manual.py`).
- The table prints no column header. The columns were assigned from the cell contents, and
  the transcript records this.
  - The 6th column holds "*", "8–12 weeks", "4–6 weeks" or "Regular", so it is Duration.
  - "*" points to the NOTE under the table ("Physician should decide the dosage (per dose)
    and duration"). It is kept in the raw cell and not shown as a duration.
- **Check:** every cell of all 33 rows is found on its page's text layer (0 failures).
- **Review page:** `data/processed/kb/review/ayush_stg_dermatological_manual.html` (page
  image beside the rows).
- **Staged:** the Dermatophytosis chapter now has 33 rows.
  - The "INTERNAL / EXTERNAL MEDICATIONS" headings give printed routes.
  - Care level is empty: the table comes before the chapter's first "At Level 1" heading.
  - Rasamanikya is flagged heavy_metal and Mahabhallataka Avaleha practitioner_only.
