# Plant image dataset (Feature 2)

How the four Bangladeshi leaf datasets become one manifest for AyurLeaf-ProtoNet. All counts
come from `data/processed/report/` (regenerate with the commands at the end).

## Sources

| source | citation key | images | species | note |
|---|---|---|---|---|
| MedicinalLeafBD | [A1] Mendeley Data 2025 | 6,827 | 16 folders → 15 species + 1 unknown_test | single leaves on paper, 640×480 |
| BDMedicinalPlant | [A2] Data in Brief 2023 | 5,000 | 10 | shipped Train/Validation/Test folders are **pooled** and re-split with our grouped split; 13 MP photos, mostly whole branches |
| Mymensingh | [A3] Mendeley Data 2025 | 1,094 | 6 | |
| BD7Species | [A4] Mendeley Data 2026 | 6,700 | 7 | 640×640 |

Full citations, DOIs and licences: `data/raw/SOURCES.txt`. Only original images are used; the
pre-augmented copies were removed by hand before Phase 1. No file failed the corrupt-image
check (`data/processed/skipped.csv` is empty).

## Labels

`data/label_map.csv` maps every (source, folder) to a scientific name. Rules:

- `scientific_name` is the POWO accepted name; each was checked on POWO
  (`data/powo_check.csv`, with taxon links). `bd_name` keeps the name used in Bangladeshi sources
  (e.g. *Polyalthia longifolia* for *Monoon longifolium*, *Murraya koenigii* for
  *Bergera koenigii*, *Bryophyllum pinnatum* for *Kalanchoe pinnata*) so the knowledge base can
  link them.
- `bangla_name` is MPBD's romanised name; `bangla_name_bn` / `bangla_synonyms_bn` are Bengali
  script, reviewed by the author.
- Decisions taken from the dataset papers or by the author:
  - BDMedicinalPlant `Zenora` = *Gynura procumbens* (the paper's tenth species).
  - MedicinalLeafBD gives common names only. `Basil` = *Ocimum basilicum* (a separate class
    from Tulsi, *O. tenuiflorum*); `Cordia` = *Cordia dichotoma* (leaf morphology + MPBD);
    `Debdaru` = *Monoon longifolium*.
  - `Mastwood` and `Punnag` are one species, *Calophyllum inophyllum*, under its English and
    Bangla names; the two folders merge into one class (846 images).
  - `Heaven_Lotus` (`Gustavia sp.`, species unconfirmed, not Ayurvedic) has
    `role = unknown_test`: its 406 images are used only as unknown-plant test images and
    `make_splits` never puts them in train/val/test.
- The manifest builder refuses to run if a label-map row has a blank `scientific_name`, says
  "to verify", or a folder on disk has no row.

## Near-duplicate groups

Images in one `group` always land in the same split. The group rule is:

1. one group per file;
2. `imagehash.phash` (64 bit) for every image; pairs with Hamming distance ≤ 6 are merged
   (union-find, transitive), within and across datasets, **only if both images have the same
   species label**;
3. group id = smallest path in the group (deterministic).

Why same-species only: merging all pairs at ≤ 6 produced 4,771 cross-species pairs and one
chained group of 2,399 images across ~20 species. The montage
`data/processed/report/phash_threshold_check.jpg` shows these are different leaves with a
similar outline on plain paper, not duplicates (even 3 pairs at distance 0 are different
leaves). Cross-species pairs stay listed in `data/processed/duplicates.csv` (`merged = False`)
for label review. Within a species the rule is deliberately loose: some different leaves of
the same species share a group, which can only make the split stricter, never leak.

Leave-one-dataset-out: 45 groups span two sources (same species, near-identical images in two
datasets). `make_splits` removes pool images that share a group with the held-out source and
returns them as split `dropped` (181 images when BD7Species is held out, 219 for
MedicinalLeafBD, 1 for Mymensingh, 0 for BDMedicinalPlant).

Result: 19,621 images in 14,954 groups; 8,416 merged pairs; largest group 126 images
(*Centella asiatica*, MedicinalLeafBD). See `report.md` for the group-size histogram.

## Class list (approved 2026-11-29)

Rule: a `class` species needs at least 40 groups. All 30 species pass, so all 30 are classes;
`Gustavia sp.` is unknown_test. The list is in `ml/configs/classes.yaml`.

Things to keep in mind for Phase 3:

- **Imbalance**: 2,475 images (*Azadirachta indica*) vs 68 (*Mikania micrantha*, 52 groups);
  training uses the balanced sampler.
- **Single-source species**: only 5 species occur in more than one dataset (*Azadirachta indica*
  and *Centella asiatica* in 3; *Justicia adhatoda*, *Lagerstroemia speciosa* and
  *Coccinia grandis* in 2). For the other 25, source and species are confounded, which matters
  for the leave-one-dataset-out design (open item in Phase 3).
- **Imaging style differs by source** (single leaf on paper vs whole branch), another reason to
  report LODO separately.

## Reproduce

```bash
python -m ml.tools.build_manifest --config ml/configs/datasets.yaml --workers 4
python -m ml.tools.dataset_report --config ml/configs/datasets.yaml --min-groups 40
```
