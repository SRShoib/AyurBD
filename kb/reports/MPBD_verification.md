# MPBD verification report

Source: Medicinal Plants of Bangladesh database (`data/raw/kb/mpbd/mpbd_plants.csv`, 730 rows,
collected earlier). Ingest: `kb/ingest/mpbd.py` → 699 Plant records (duplicate rows of one
species merged).

## Sample and results (sample drawn before the fixes below)

- Sample: 70 of 699 records (10%), seeded (`python -m kb.verify MPBD --fraction 0.10`).
- File: `kb/reports/MPBD_sample.jsonl`.
- Checked by one `kb-verifier` run against the CSV rows (located by source_url). Every staged
  `raw_text` matched its CSV row byte for byte.
- 7 fields per record: scientific_name, family, names_bangla, names_english,
  names_sanskrit, traditional_uses_bd, source_url citation.

| Records | Fields | Correct | Missing | Wrong | Added | Records without error |
|---|---|---|---|---|---|---|
| 70 | 490 | 481 | 1 | 8 | 0 | 63 |

- **Field-level accuracy: 481 / 490 = 98.2%. Record-level accuracy: 63 / 70 = 90.0%.**
- No added (invented) content.

## Errors and what was changed (all re-checked on the flagged records)

1. **Cell cuts at 100 characters were not detected** (5 errors). The CSV cuts some cells at
   100 characters, not only at 255.
   - Names with an unclosed bracket ("Khet paw(Muro") are cut tribal names. They are now
     kept out of `names_bangla` and flagged.
   - An ailment list whose last item is a strict prefix of a word in the row's prose
     ("antenata car" / "antenata care", "aperie" / "aperient") is now treated as cut: the
     last item is dropped and flagged.
   - Cut lists detected: 59 (was 29).
2. **English names inside the Bangla cell** (2 errors): the text after "English name:" now
   goes to `names_english`.
3. **"(E)" language marker kept in an English name** (1 error): now removed.
4. **Synonyms:** "nan" and cut fragments shorter than genus + species are dropped.
5. **Family:** when rows disagree, the majority spelling is used. On a tie the first row is
   kept and the record is flagged, as for Diospyros malabarica "Ebenaceaea" / "Ebenaceae".

## Points for the human check (not counted)

- **Probable tribal names without a bracket stay in `names_bangla`.** Examples: "Chai-chi",
  "Kajo-ba", "Tidi", "Sain Khuing Trang", "Kha Muchye", "Bol-mimang", "Si Sa Calaai".
- **Some ailment items are properties, not ailments.** Examples: "Fruits are cooling",
  "stimulates". They are copied verbatim.
- **Source spelling errors are copied as printed.** Families "Solanceae", "Fabeceae";
  species "Litsea glutionsa", "Ipomoea batatus"; Nelumbium speciosum is listed under
  Rubiaceae.
- **`leaf_description` is not filled from MPBD's whole-plant `description`.** The leaf text
  for the image model comes from `kb/export_descriptions.py`.
