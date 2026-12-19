# Sources for the 8 missing leaf descriptions

Species with no description in APB_BD Vol. IV/V or MPBD (`data/processed/species_without_description.txt`).
Put the files in `data/raw/descriptions/`. Rule: copy-only, every sentence keeps its source and page (or URL).

## Sources actually used (2026-12-15)

The researcher supplied the text of all 8 species. It is staged in `data/descriptions_to_copy/` and copied
by the researcher to `data/raw/descriptions/`. Text files, citation on the first line. This table replaces the
suggestions further down.

| Species | File | Citation (first line of the file) | Where the text came from |
|---|---|---|---|
| Azadirachta indica | `Azadirachta_indica__NParks.txt` | National Parks Board, Singapore, Flora & Fauna Web, Azadirachta indica (species record 2738, updated 6 Dec 2024), accessed 2026-12-15. | Two "Foliage" sentences from the saved page `data/interim/description_pages/neem_nparks_2738.html` |
| Andrographis paniculata (extra, next to MPBD) | `Andrographis_paniculata__NParks.txt` | National Parks Board, Singapore, Flora & Fauna Web (species record 1665, updated 27 Dec 2023), accessed 2026-12-15. | "Foliage" field of the saved page |
| Coccinia grandis (extra, next to MPBD) | `Coccinia_grandis__NParks.txt` | same database (species record 1377, updated 9 Feb 2022), accessed 2026-12-15. | "Foliage" field of the saved page |
| Monoon longifolium (extra, next to MPBD) | `Monoon_longifolium__NParks.txt` | same database (species record 3079, updated 18 Feb 2022), accessed 2026-12-15. | "Foliage" field of the saved page |
| Terminalia arjuna (extra, next to MPBD) | `Terminalia_arjuna__ICRAF.txt` | Orwa C, Mutua A, Kindt R, Jamnadass R, Anthony S. 2009. Agroforestree Database 4.0, World Agroforestry, Terminalia arjuna, p. 1. Accessed 2026-12-15. | "Leaves" sentence of the saved PDF |
| Calophyllum inophyllum | `Calophyllum_inophyllum__FOC.txt` | Flora of China Vol. 13, pp. 1, 39 (eFloras taxon 200014165); genus line: p. 38 | Supplied by the researcher |
| Catharanthus roseus | `Catharanthus_roseus__FOC.txt` | Flora of China Vol. 16, p. 157 (eFloras taxon 200018366) | Supplied by the researcher |
| Centella asiatica | `Centella_asiatica__FOC.txt` | Flora of China Vol. 14, p. 18 (eFloras taxon 200015478) | Supplied by the researcher |
| Couroupita guianensis | `Couroupita_guianensis__NYBG.txt` | Mori, S. A. & Prance, G. T., Lecythidaceae Pages, NYBG (irn=133473); based on Prance in Mori & Prance (1990), Fl. Neotrop. Monogr. 21. Accessed 2026-12-15. | Copied by the researcher in a browser |
| Gynura procumbens | `Gynura_procumbens__FOC.txt` | Flora of China Vol. 20-21, pp. 538, 541 (eFloras taxon 242445159) | Copied by the researcher in a browser |
| Mikania micrantha | `Mikania_micrantha__FOC.txt` | Flora of China Vol. 20-21, pp. 879, 881 (eFloras taxon 242423293) | Supplied by the researcher |
| Senna siamea | `Senna_siamea__FOC.txt` | Flora of China Vol. 10, p. 29 (eFloras taxon 242348613) | Supplied by the researcher |

Only the NParks and World Agroforestry texts have been checked against saved copies of their pages
(`data/interim/description_pages/`). Justicia adhatoda's NParks page has no leaf text, so nothing was added. eFloras and NYBG refused the download
(HTTP 403, 2026-12-15), so the other seven of the first eight have not been compared with their publications by Claude.
Flora of Pakistan was not used.

## What was verified when the suggestions were written (2026-12-06)

None of the pages below could be opened from this machine: eFloras answers automated requests with
HTTP 403, and flora.huh.harvard.edu, missouribotanicalgarden.org, ayush.gov.in (certificate error),
ccras.nic.in, pcimh.gov.in and pharmacopoeia.gov.in refuse or fail to connect. So:

- **No URL, volume number or page number in this file has been confirmed by me.** The document
  names are the standard references; volume numbers are from memory and marked "(check)".
- Web search showed only secondary listings: Nimba (Leaf) in the contents of an unofficial Scribd copy of
  API Part I Vol. II, and Mandukaparni (whole plant) in an unofficial Scribd copy of Vol. IV, p. 61.
  Neither is an official copy.
- I will not enter a page number into `descriptions.json` that I have not seen in the file you give me.

## Original suggestions (superseded by the table above)

### How to get each file (from your browser)

**Flora of China (FOC) on eFloras:** open https://www.efloras.org, choose "Flora of China" (flora_id=2),
search the species name, open the taxon page, and use Print -> Save as PDF. The page footer or header gives the
volume and page (for example "Flora of China Vol. 11 Page 125"); keep that line, it is the citation.
Save as `<Genus>_<species>__FOC.pdf`. FOC is the same text as the printed Flora of China (Science Press /
Missouri Botanical Garden Press), so the printed volume and page are citable.

| # | Species | Document to download | Where / what to look for | Notes |
|---|---|---|---|---|
| 1 | Azadirachta indica | First choice: **APB_BD** (Ayurvedic Pharmacopeia of Bangladesh), any volume that has Nim/Neem (Vols. I-III and VI were not provided to me, so I have not seen them). Second: **Ayurvedic Pharmacopoeia of India, Part I, Vol. II, monograph "Nimba (Leaf)"** (check) | API: official PCIM&H / Ministry of AYUSH copy. FOC: Meliaceae (Vol. 11, check) | Official API text could not be reached; use the printed volume and page of the file you obtain |
| 2 | Centella asiatica | First choice: **APB_BD** volume with Thankuni/Mandukparni (not seen). Second: **API Part I, Vol. IV, monograph "Mandukaparni"** (check; p. 61 in an unofficial copy). Third: FOC Apiaceae (Vol. 14, check) | as above | API monograph describes the whole plant; only leaf sentences are copied |
| 3 | Catharanthus roseus | **Flora of China**, Apocynaceae (Vol. 16, check) | eFloras search "Catharanthus roseus" | No Ayurvedic API monograph found; the Homoeopathic Pharmacopoeia of India entry is not an Ayurvedic source, do not use it |
| 4 | Calophyllum inophyllum | **Flora of China**, Clusiaceae / Calophyllaceae (Vol. 13, check) | eFloras search "Calophyllum inophyllum" | A web search for it returned nothing |
| 5 | Gynura procumbens | **Flora of China**, Asteraceae (Vols. 20-21, check) | eFloras search "Gynura procumbens" | Secondary web pages quote its flower text, so the treatment likely exists |
| 6 | Senna siamea | **Flora of China**, Fabaceae (Vol. 10, check), under *Senna siamea* or *Cassia siamea* | eFloras search both names | If listed as Cassia siamea, keep that name in the citation; I map it to the current name |
| 7 | Couroupita guianensis | **Flora of China**, Lecythidaceae (Vol. 13, check), if treated; otherwise the NYBG Lecythidaceae monograph page https://sweetgum.nybg.org/science/projects/lp/taxon-details/?irn=133473 (link given by the researcher; not opened by me) | eFloras search, then NYBG | Copy leaf sentences only. The earlier link here (irn=133476) is *C. subsessilis*, not this species (corrected 2026-12-15) |
| 8 | Mikania micrantha | **Flora of China**, Asteraceae (Vols. 20-21, check) | eFloras search "Mikania micrantha" | If absent: CABI Invasive Species Compendium datasheet "Mikania micrantha" |

If a species is missing from Flora of China, tell me and I will propose the next published flora
(for example Flora of Pakistan, which is also on eFloras, flora_id=5) instead of guessing.

## What I need back, per file

The species, the file name, and the printed citation line (document, volume, page range). I then add the
entries to `data/processed/descriptions.json` (leaf sentences copied verbatim, source and page attached),
check every sentence against the file's text, rebuild the text prototypes and run a kb-verifier sample.

POWO (https://powo.science.kew.org) usually gives names and distribution but rarely a leaf description; use it only if
a page carries a cited description.
