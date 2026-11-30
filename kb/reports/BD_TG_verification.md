# BD_TG verification report

Source: *Treatment Guideline for Ayurvedic Medicine*, DGHS Bangladesh, 2006 (scanned; 71 pages).
Extraction: manual transcription by Claude from 300-dpi page images (copy-only, `UNCLEAR` for
unreadable or unassignable cells), Tesseract 5.4 OCR cross-check of all dose numbers.

## Sample

- Unit: one transcribed table row (one drug in one disease block); population 702 rows from 41
  table pages (purification pages 68–70 are reference-only and excluded).
- Sample: 105 rows (15%), seeded random draw (`python -m kb.verify BD_TG`, seed 20261129), covering
  40 of the 41 table pages. File: `kb/reports/BD_TG_sample.jsonl`.
- Checked by 4 independent `kb-verifier` runs (pages 21–31, 32–44, 45–55, 58–67) against half-page
  crops of each page image (`data/processed/kb/verify/BD_TG/`). Fields per row: disease, group,
  drug, part_used, dosage_form, dose, route, contraindication, printed page (9 fields).

## Results (before fixes)

| Group (PDF pages) | Rows | Fields | Correct | Missing | Wrong | Added | Rows without error |
|---|---|---|---|---|---|---|---|
| g1 (21–31) | 28 | 252 | 249 | 2 | 1 | 0 | 25 |
| g2 (32–44) | 28 | 252 | 241 | 11 | 0 | 0 | 17 |
| g3 (45–55) | 21 | 189 | 189 | 0 | 0 | 0 | 21 |
| g4 (58–67) | 28 | 252 | 252 | 0 | 0 | 0 | 28 |
| **Total** | **105** | **945** | **931** | **13** | **1** | **0** | **91** |

- **Field-level accuracy: 931 / 945 = 98.5%** (error rate 1.5%).
- **Record-level accuracy: 91 / 105 = 86.7%.**
- **Added (invented) content: 0.** No drug, dose, number, part, route or note was found that is not
  printed on the page.
- Names, doses, parts and page numbers: no errors. All misspellings were kept as printed.
- All 8 `inferred` and 3 `suspect` rows in the sample were checked: every inferred dose exists in
  its block and the reading-order match is plausible.

## Error patterns

1. **Contraindication "Not yet known." left off rows of a block (13 of 14 errors).** A disease
   block with exactly one note that names no drug was applied to every row on some pages
   (Dysuria, Stone, Frequency, UTI, Diabetes, Diarrhoea, Hyper acidity) but only to the rows it
   sits beside on others (Rhinitis, Retention of urine, Haematuria, Scabies, Ringworm, and the
   batch-3 pages Dyspepsia compound p27 and Cirrhosis singles p28).
   - Cause: the rule agreed after batch 4 ("only note of the block AND level with a merged route
     cell -> whole block; otherwise beside rows") depends on the route layout, and batch-3 pages
     (pdf 21–30) were transcribed before the rule existed. Scabies (pdf 43) follows a later user
     decision ("keep on Kamomegh only").
   - Proposed fix (needs a decision): one layout-independent rule, "a block's single note that
     names no drug applies to every row of that block on that page", re-applied to all pages.
2. **UNCLEAR used where the text is legible but its row is ambiguous (1 error, g1 sample 16,
   pdf 23 kutajabaleha form).** The cell band holds "churna/cap abaleha".
   - Proposed fix (needs a decision): copy the text in the row's band verbatim and add a flag
     such as `form_alignment: "ambiguous"`; keep UNCLEAR for text that cannot be read.
3. **`note_scope` label wrong where a block spans a page break (not a field error).** Computed
   across pages; fixed: labels are now computed per page block (19 rows relabelled, no content
   changed).

## Borderline points (counted correct; for the human check)

- Inferred doses can disagree with the line printed beside the drug (g1 sample 22, pdf 28
  Arogya bardhini: reading order gives "250-500mg bd for 2-4 wks", the line beside it reads
  "500 mg bd for 2-3 wks."). Every inferred row is already flagged; consider checking all 44 by
  hand rather than by sample.
- A general note on page N is not carried to rows of the same disease on page N+1 (g2 samples 29,
  32, 33). No rule exists yet.
- "As directed by physician" printed at the foot of a block is kept in the last row's dose text.
- `part_used` is split from the name also when there is no dash ("Katanote(Amaranthus spinosus)
  root"), but not for "Cotton plant root bark".
- Safety: a null contraindication means "nothing printed beside this row", not "no
  contraindication". The answer layer must not present null as "none".

## Fixes applied after verification (user decisions, 2026-11-29)

1. **Note rule (pattern 1).** A block's single note that names no drug applies to every row of
   that block on that page, whatever the route layout; a note that names a drug stays on that
   drug (joined with " ; " where a row has both). Re-applied to all 41 table pages: 230
   contraindication cells changed on 29 pages (Scabies included); 459 rows now `note_scope=block`.
2. **Legible but ambiguous cells (pattern 2).** Copied verbatim from the drug's line band with
   `form_alignment` / `route_alignment` / `dose_alignment = "ambiguous"`; UNCLEAR is kept only
   for unreadable text. After a zoomed re-read of pages 23, 39, 47, 50, 51, 60 and 62 no cell was
   unreadable, so **0 UNCLEAR cells remain** (was 60). Of the former UNCLEAR cells: forms 26 to
   text and 11 to null (no line in the drug's band), doses 3 to text and 1 to null, routes 7 to
   text and 12 to null. pdf 23 kutajabaleha: "churna/cap abaleha" (ambiguous). Ambiguous: 38
   forms, 18 routes, 4 doses (the 4 doses are also suspect).
3. **Inferred doses.** All 44 rows are on `data/processed/kb/review/bd_tg_inferred_doses.html`
   (page image + block) for the hand check. Where the drug's own first line shows a different
   dose from the reading-order match, `dose_suspect=true` was set: 26 more rows (pdf 25, 28, 32,
   33, 39, 48, 50, 51, 60), so 29 of the 44 inferred doses are suspect and hidden in the app.
4. **Route.** Each staged dose now carries `SourcedText.route` (and `route_conflict`) instead of
   `aux.routes`. 6 new route conflicts (pdf 47 Saribadyrist, pdf 60 Br. Dasamul and Triphala
   churna, pdf 62 Guggulu, Nishinda, Ada + Long pepper), so 19 in total.

Staged result: 701 doses (0 skipped), 511 contraindications (was 299), routes: 570 oral,
74 external, 23 mixed, 34 unclear (15 not printed or not assignable, 19 conflicts). App display
(`view_dose`, no query context): 615 doses shown, 86 hidden (50 suspect, 36 hazard), 97 with the
external-use warning, 34 with the route-unclear message.

The sampled accuracy above was measured before these fixes and is not re-measured.

## Re-check after fixes (2026-11-30)

- Population: the 342 rows changed by the final consistency pass
  (`kb/reports/BD_TG_changed_rows.csv`, diffed against the pre-pass transcripts).
- Sample: 39 rows (11%), stratified, seeded (`python -m kb.verify BD_TG --changed
  kb/reports/BD_TG_changed_rows.csv`): 10% of each stratum, at least 8 per stratum.
  - cell_text: 8 of 40 rows (form, dose or route text changed)
  - note_text: 22 of 216 (contraindication changed)
  - flags_only: 9 of 86
  - File: `kb/reports/BD_TG_recheck_sample.jsonl`.
- Checked by one `kb-verifier` run against the half-page crops, same 8 fields per row, plus a
  judgement of every flag (alignment, dose_suspect, route_conflict, note_scope).

| Stratum | Rows | Fields | Correct | Missing | Wrong | Added | Rows without field error |
|---|---|---|---|---|---|---|---|
| cell_text | 8 | 64 | 64 | 0 | 0 | 0 | 8 |
| note_text | 22 | 176 | 176 | 0 | 0 | 0 | 22 |
| flags_only | 9 | 72 | 72 | 0 | 0 | 0 | 9 |
| **Total** | **39** | **312** | **312** | **0** | **0** | **0** | **39** |

- **Field-level accuracy after fixes: 312 / 312 = 100%** on the changed rows (before fixes,
  whole-source sample: 98.5%, see above). These two numbers come from different samples
  and are not a before/after comparison of the same rows.
- **Flags:** 6 problems out of 39 rows, plus 2 rule-wording cases.
  - dose_suspect=true was justified on all 6 rows that carry it.
  - Fixed after the re-check (transcripts edited, page notes record it):
    - pdf 33 Karpur: form and route are now `ambiguous`; they were copied from outside its
      line band.
    - pdf 33 Menthol/eucalyptus vapour and Tab Kaph ketu: route is now `ambiguous` (a lone
      "Oral" printed between the blocks).
    - pdf 50 Gulancha: now `dose_suspect`, because its dose and form sit on different
      printed lines.
- **Note rule refinement:** notes are compared ignoring final punctuation and case
  ("Not yet known." = "Not yet known").
  - Result: pdf 27 Hepatitis block, 7 cells (6 empty rows got the block note, 1 row's
    "Not yet known" became "Not yet known.").
  - Hepatitis is red-flagged, so these remedies are never shown.

### Open rule questions from the re-check (for the researcher)

1. **R1: route and note cells centred over a whole disease.** pdf 39 UTI and pdf 23
   Dysentery are inconsistent, because "block" is defined as disease + group. Decide whether
   such cells apply to both groups or to neither.
2. **R3: a named note plus the general note can contradict each other.**
   - Examples: "Josti modhu Not to be taken in case of pleurisy ... ; Not yet known" (pdf 21)
     and "alum should be purified before use ; Not yet known" (pdf 53).
   - Option: do not append "Not yet known" to a row that already has a named note.
3. **R4: blocks with two or more different general notes.** Here the rule applies no note
   to the rows without one. 10 such blocks, for the hand check:
   - pdf 22 Indigestion (single)
   - pdf 23 Dysentery (single)
   - pdf 25 Constipation (compound)
   - pdf 25 Piles (single and compound)
   - pdf 26 Helminthiasis (single)
   - pdf 31 Pneumonia (single)
   - pdf 48 Leucoderma (single)
   - pdf 54 Dysmenorrhoea (single)
   - pdf 61 Rheumatoid Arthritis (single)
   - Example: pdf 25 Haritoki Khanda, a purgative, has no contraindication, while
     "avoid in pregnancy" is printed in its block.
4. **Mixed route against the row's own dose.** pdf 62 Dhatura has route "OA; TA" but the dose
   says "as a poultic with bandage".
   - Rule 4 does not cover mixed routes.
   - Currently the app shows the external warning, and the dose is hidden because Datura is
     toxic.

## User decisions of 2026-11-30 (applied after the re-check)

- **Note rules** are now code (`kb/extract/sources/bd_tg_notes.py`, tested); change list in
  `kb/reports/bd_tg_note_changes.json`.
  - A note printed across a whole disease applies to both groups. On all table pages the
    contraindication cell spans the whole disease, because no rule divides the Single and
    Compound groups. Every general note therefore applies to every row of its disease on that
    page. Exceptions can be listed in `kb/config/bd_tg_note_scope.yaml` (none yet).
  - "named note ; Not yet known" drops "Not yet known". The same is done when a row gets
    another general note, since "Not yet known" would contradict it.
  - Two different general notes in one block: every row gets both. Example: Haritoki Khanda
    now has "avoid in pregnancy".
  - Result: 208 cells changed. 114 rows without a note got their disease's note, 58 rows
    lost a contradicting "Not yet known", and 36 rows got a second general note.
- **pdf 62 Dhatura:** "OA; TA" contradicts its own poultice dose, so it now has
  `route_conflict` (route empty).
- **Display:** mixed routes ("OA/TA") now show "Source lists both oral and external use; ask
  a registered practitioner which applies."
