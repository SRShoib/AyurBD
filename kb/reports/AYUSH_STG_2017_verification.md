# AYUSH_STG_2017 verification report

Source: *Ayurvedic Standard Treatment Guidelines*, Ministry of AYUSH, 2017 (text layer).

Extraction: rule-based, `kb/extract/sources/ayush_stg.py`. No LLM is used.
- PyMuPDF `find_tables()` gives the cell boxes.
- Cell text is rebuilt from the characters in each box. Superscript footnote digits are
  dropped from the text and kept separately.
- Captions give the care level ("at level N").

Every cell is checked twice during extraction:
- its text must be on the page;
- its characters must equal PyMuPDF's own cell text.

Result of these checks: 4,680/4,680 cells pass (4,678 exact matches, 2 where every word is
present). No row was rejected after the fixes below.

## Sample

- Unit: one parsed medicine-table row.
- Population: 793 rows at sampling time; 795 after the fixes (2 rows recovered from merged
  drug cells).
- Sample: 119 rows (15%), seeded draw (`python -m kb.verify AYUSH_STG_2017`, seed
  20261129), from 69 pages.
- Files: `kb/reports/AYUSH_STG_2017_sample_g1..g3.jsonl`.
- Checked by 3 independent `kb-verifier` runs. Each compared the rows with the page text and
  half-page renders (`data/processed/kb/verify/AYUSH_STG_2017/`).
- 8 fields per row: drug, dosage_form, dose, time, duration, anupana, caption + care_level,
  route + route_basis.

## Results (sample drawn before the fixes below)

| Run (PDF pages) | Rows | Fields | Correct | Missing | Wrong | Added | Rows without error |
|---|---|---|---|---|---|---|---|
| g1 (71–144) | 40 | 320 | 320 | 0 | 0 | 0 | 40 |
| g2 (144–249) | 40 | 320 | 320 | 0 | 0 | 0 | 40 |
| g3 (249–336) | 39 | 312 | 307 | 2 | 2 | 1 | 34 |
| **Total** | **119** | **952** | **947** | **2** | **2** | **1** | **114** |

- **Field-level accuracy: 947 / 952 = 99.5%.**
- **Record-level accuracy: 114 / 119 = 95.8%.**
- No invented drug, dose or number. The one "added" field is a route: the oral rule fired on
  an anupana printed as "Nil".
- Outside the 8 fields, g3 found 3 more errors: 1 group and 2 chapters.

## Errors found and what was changed

All of the following are fixed in the current staging. Each flagged row was re-checked by
script against the expected value.

1. **Merged cell stored in the wrong column (g3, 2 wrong).** On pdf 273, "For Head and
   External application" spans Dose to Anupana and was stored as `time`. A cell that spans
   the next columns (the next cell is empty in find_tables) now goes to the first column it
   covers.
2. **Oral rule accepted "Nil" as an anupana (g3, 1 added).** "Nil", "None" and "NA", and
   anupana cells that are only timing ("After food", "In empty stomach"), no longer count as
   a printed anupana.
3. **Route words in the drug, dose or time cell (g3, 2 missing).** These are now printed
   routes (route_basis "source"):
   - "Shadabindu Taila Nasya / 3 drops in each nostril"
   - "Dashamoola Taila for Abhyanga on scalp"
   - "10 min retention in mouth"
   - "Pratisarana"
   - "for oral administration"
4. **Chapter lag on a chapter's first page (g3, outside the tally).** These pages have no
   running header, so the 19-pt chapter title is now read instead (pdf 284 Vatarakta, pdf
   315 Dantaveshta).
5. **Group missed between table segments (g3, outside the tally).** On pdf 266, "Patients
   with prophylactic treatment after a history of TIA or RIND" is printed between two parts
   of a table. The text block directly above a continuation now becomes its group; the note
   paragraph above it is not used.
6. **Printed external route contradicted by the row's own timing (g2 warning).** pdf 235
   Pushyanuga Churna sits in "Table 26.2: Medicines used for Yoni Prakshalana" but prints
   "After meal/ thrice daily". It now gets `route_conflict` with no route, the same rule as
   BD_TG.
7. **Misprinted doses.** These are kept verbatim and set `suspect` (dose hidden):
   - "5-2 gm" (10 rows)
   - "l0-15 ml" (3 rows)
   - rows whose dose cell is empty (e.g. "Pippali roasted with Tila Taila": only "Twice a
     day" is printed)
8. **Dropped footnotes are recorded per cell**, not only for the drug name (g1 note).

## Points for the human check (not field errors)

- The anupana can depend on dosha, e.g. "Ajadugdha in Vata, Gojihvadi Kwatha in Kapha,
  Draksharishta in Pitta". It must be shown whole.
- Some rows are restricted by extra columns ("Dosha Specification", "Specific indication").
  These are kept in `aux.extra_columns`, and the answer layer must show them.
- pdf 227, Eranda Bhrishta Haritaki: the drug cell carries its own dose, "(4 gm with
  Shunthi-1- 2gm)*". Show the whole drug cell next to the dose.
- pdf 176, Nimbadi Churna: the dose "250-500 mg 1-2 tablet" has no "/". Show it verbatim.
- "Remarks / Anupana" (20 rows) and the 21 rows with no care level are listed in
  `kb/reports/ayush_stg_review_lists.md`.
