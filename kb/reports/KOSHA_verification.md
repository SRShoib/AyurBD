# KOSHA verification report

Source: Bhaishajya Kalpana Kosha (`data/raw/kb/Bhaishajya-Kalpana-Kosha.json`, 176 entries,
CC BY 4.0). Ingest: `kb/ingest/kosha.py` → 175 Formulation records (1 identical duplicate
dropped).

## Sample and results (sample drawn before the fixes below)

- Sample: 26 of 175 records (15%), seeded (`python -m kb.verify KOSHA`).
- File: `kb/reports/KOSHA_sample.jsonl`.
- Checked by one `kb-verifier` run against the JSON entries. All 26 `KOSHA#i` locators point
  to the right entry, and the copied `raw_text` matches word for word.
- Fields checked: name, type, dose, anupana, indications, source ref, every ingredient, and
  the hazard flags. That is 325 checks.

| Records | Checks | Correct | Missing | Wrong | Added | Records without error |
|---|---|---|---|---|---|---|
| 26 | 325 | 312 | 8 | 5 | 0 | 19 |

- **Field-level accuracy: 312 / 325 = 96.0%. Record-level accuracy: 19 / 26.**
- Name, type, dose, anupana, indications and source ref were correct in all 26 records.
- All errors were in the ingredient lists and in missing hazard flags. No invented content.

## Errors and what was changed (re-checked on every flagged record)

1. **No hazard check at ingest** (3 records, 4 hazardous ingredients missed).
   - Missed: Arogyavardhini Vati "Shuddha Parada"; Pradarantak Lauh "Shuddha Haratala";
     Vettumaran Gulika "Vatsanabha" (toxic) and "Hingula".
   - The ingest now matches `kb/safety/hazards.yaml` against each ingredient, the raw
     ingredient text, the name, the dose and the anupana.
   - 29 KOSHA formulations now carry hazard flags. Normalize also spreads them to the other
     sources of the same formulation (e.g. Sanjivani Vati).
2. **Prose taken as an ingredient** (5 wrong). Examples: "A highly nourishing oil combining
   Bala"; "tremors", "hemiplegia"; the parent formulation "Guggulutiktakam Ghritam".
   - Prose words are now checked case-insensitively, with more descriptor words.
   - A tail name is taken after the last of / with / including / like / containing.
   - "form of <formulation>" is rejected.
   - When no parsed name matches the source's `main_ingredients`, that list is used instead.
3. **Ingredients missed** (5 missing: Jivanti, Guggulu, and the 3 main ingredients of
   Dhanadanayanadi). Names in the source's own `main_ingredients` field that the text parse
   missed are now added.
4. **"N/A" placeholders** in dose and anupana are no longer stored as text (5 records).

## Points for the human check

- `hazards.yaml` lists "Eranda Taila" and "castor oil", not the plain "Eranda" (root) that
  Rasnairandadi Kwath contains, so that formulation is not flagged.
- The prose fallback still drops some names the text lists (e.g. Pippali in Vettumaran
  Gulika); these records are flagged.
