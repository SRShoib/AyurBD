# AYUSH STG rows for the researcher's decision

Generated from `data/processed/kb/staging/*.jsonl` (copied text; nothing added).

## 1. 'Remarks / Anupana' column (STG 2017 Table 30.2, Pakshaghata)

20 rows. The column is kept raw (not stored as anupana) until you decide how to split it.

| PDF p. | Printed p. | Drug | Form | Dose | Time | Duration | Remarks / Anupana |
|---|---|---|---|---|---|---|---|
| 265 | 201 | Ashtavargam Kashaya | Decoction | 12-24 ml | Empty stomach / 6 am & 6 pm | 3-4 months | – |
| 265 | 201 | Aswagandha Churna | Churna | 3-5 gm | Twice daily | 3-4 months | Warm water/ honey/ milk |
| 265 | 201 | Bala Churna | Churna | 3-5 gm | Twice daily | 3-4 months | Warm water/ honey/ milk |
| 265 | 201 | Brahmi Churna | Churna | 5-2 gm | Twice daily | 3-4 months | Warm water/ honey/ milk |
| 265 | 201 | Chopchini | Churna | 5-2 gm | Twice daily | 3-4 months | Warm water/ honey/ milk |
| 265 | 201 | Dhanadanayanadi Kashaya | Decoction | 12-24 ml | Empty stomach / 6 am & 6 pm | 3-4 months | – |
| 265 | 201 | Dhanwantaram Gutika | Vati | 2-4 Vati | Twice or thrice | Few hours | Along with Jeera water |
| 265 | 201 | Drakshadi Kwatha | Decoction | 12-24 ml | Twice or thrice | Few hours | Preferably as Phanta |
| 265 | 201 | Gandharvahastadi Kashaya | Decoction | 12-24 ml | Empty stomach / 6 am & 6 pm | 3-4 months | Saindhava and Guda |
| 265 | 201 | Guggulu | Churna | 5-2 gm | Twice daily | 3-4 months | Warm water |
| 265 | 201 | Haritaki | Churna | 5-10 gm | Bed time | 3-4 months | Hot water |
| 265 | 201 | Rasna (Alpinia galangal) Churna | Churna | 3-5 gm | Twice daily | 3-4 months | Warm water/ honey/ milk |
| 265 | 201 | Shankhapushpi Churna | Churna | 5-2 gm | Twice daily | 3-4 months | Warm water/ honey/ milk |
| 265 | 201 | Suvarnamuktadi Gutika | Vati | 1-2 Vati | Twice or thrice | Few hours | With Drakshadi Kwatha |
| 266 | 202 | Dashmula Kwatha | Decoction | 12-24 ml | Empty stomach / 6 am & 6 pm | 3-4 months | – |
| 266 | 202 | Eranda Taila | Oil | 15-30 ml | Once at bed time or empty stomach early morning | During constipation | Luke warm water / warm milk/ Shatapushpa Siddha water |
| 266 | 202 | Guggulu | Churna | 5-2 gm | Twice daily | 3-4 months | Warm Water |
| 266 | 202 | Maharasnadi Kashaya | Decoction | 12-24 ml | Empty stomach / 6 am & 6 pm | 3-4 months | – |
| 266 | 202 | Rasona Pinda | Liquid | 5-20 ml | Once or twice | 3-4 months | As plane / sesame oil |
| 266 | 202 | Yogaraja Guggulu | Vati | 1-2 Vati | Twice daily | 3-4 months | With warm water |

## 2. STG 2017 rows with no care level (besides Malaria / Influenza)

21 rows. Their captions name no level, so `care_level` is null and the hospital-level rule does not hide the dose. Dengue fever is a red flag (never shown).

| PDF p. | Table | Drug | Form | Dose | Time | Route stored |
|---|---|---|---|---|---|---|
| 117 | Table 6.8: Medicines for Dengue fever | AkikaPishti | Churna | 250-500 mg | Twice a day | rule |
| 117 | Table 6.8: Medicines for Dengue fever | Bhoonimbadi Kwatha | Kwatha | 12–24 ml | Twice a day | rule |
| 117 | Table 6.8: Medicines for Dengue fever | Kalingadi Kashaya | Kwatha | 20-40 ml | Before meals / twice a day |  |
| 117 | Table 6.8: Medicines for Dengue fever | Patoladi Kwath | Kwatha | 10-20 ml | Before meals / twice a day | rule |
| 117 | Table 6.8: Medicines for Dengue fever | Praval Pisthi | Churna | 250mg | Twice a day | rule |
| 117 | Table 6.8: Medicines for Dengue fever | Truna Panchamoola Kashaya | Kwatha | 40 ml | 2 to 3 time |  |
| 235 | Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara | Chandana Kwatha/ Lodhra Kwatha | Decoction | 400 to 500 ml | Twice daily morning & evening | Yoni Prakshalana |
| 235 | Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara | Guduchi, Triphala and Danti Kwatha | Decoction | 400 to 500 ml | Twice daily morning & evening | Yoni Prakshalana |
| 235 | Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara | Nimba Patra Kwatha | Decoction | 500 ml | Twice daily morning & evening | Yoni Prakshalana |
| 235 | Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara | Nyagrodhadi Kwatha | Decoction | 400 to 500 ml (48 gm) | Twice daily morning & evening | Yoni Prakshalana |
| 235 | Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara | Panchavalkala Kwatha | Decoction | 400 to 500 ml | Twice daily morning & evening | Yoni Prakshalana |
| 235 | Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara | Pushyanuga Churna | Churna | 3-5 gm | After meal/ thrice daily |  |
| 235 | Table 26.2: Medicines used for Yoni Prakshalana in Shweta Pradara | Triphala Kwatha with Takra or cow’s urine, Sphatika Churna | Decoction | 400 to 500 ml | Twice daily morning & evening | Yoni Prakshalana |
| 235 | Table 26.3: Medicines used as Yoni Varti in Shweta Pradara | Varti of fine powder of Lodhra, Yashtimadhu and Madhu | Varti | 5 gm | At night | Yoni Varti |
| 235 | Table 26.3: Medicines used as Yoni Varti in Shweta Pradara | Varti of fine powder of Nimba, Triphala, Sphatika and Madhu | Varti | 5 gm | At night | Yoni Varti |
| 236 | Table 26.4: Medicines used as Yoni Pichu in Shweta Pradara | Dhatakyadi Taila | Oil | 5 ml | Twice daily | Yoni Pichu |
| 236 | Table 26.4: Medicines used as Yoni Pichu in Shweta Pradara | Jatyadi Taila | Oil | 5 ml | Twice daily | Yoni Pichu |
| 236 | Table 26.4: Medicines used as Yoni Pichu in Shweta Pradara | Karanja Taila | Oil | 5 ml | Twice daily | Yoni Pichu |
| 236 | Table 26.4: Medicines used as Yoni Pichu in Shweta Pradara | Nyagrodha Kashaya Pichu | Decoction | 5 ml | Twice daily | Yoni Pichu |
| 236 | Table 26.5: Medicines used for Yoni Dhupan in Shweta Pradara | Dhupana of Sarala, Guggulu and Yava with Ghruta |  | 5 gm | Twice daily | Yoni Dhupan |
| 236 | Table 26.5: Medicines used for Yoni Dhupan in Shweta Pradara | Haridra and Daruharidra |  | 5 gm | Twice daily | Yoni Dhupan |

## 3. Dermatological STG table not extracted

PDF pp. 70-72, 'Table 9: Ayurvedic Formulations for Management of Dadru Kushtha' (chapter Dermatophytosis): the table prints no column header (it starts with the sub-heading 'INTERNAL MEDICATIONS' and numbered rows), so the columns cannot be assigned by rule. Not staged; the Dermatophytosis chapter has no extracted rows.

