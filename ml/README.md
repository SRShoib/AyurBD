# AyurLeaf-ProtoNet

Knowledge-guided, source-invariant, open-set recognition of Bangladeshi medicinal plants.

1. **Botanical-knowledge prototypes**: each species is represented by its written botanical description (Ayurvedic Pharmacopeia of Bangladesh, MPBD), encoded once by a frozen text encoder. Images are classified by cosine similarity to these prototypes, with a small learnable per-class offset.
2. **Source invariance**: a gradient-reversal domain head stops the backbone from learning dataset shortcuts (background, camera).
3. **Open-set rejection**: if the best cosine similarity is below a threshold chosen on validation data, the model answers "unknown plant".

## Setup

```bash
pip install -r requirements.txt
```

## 1. Prepare the data

`data/processed/manifest.csv`, one row per original (non-augmented) image:

| path | species | source | group (optional) |
|---|---|---|---|
| data/raw/BD7Species/Azadirachta indica (Neem)/Azadirachta indica (Neem) (1).jpg | Azadirachta indica | BD7Species | bd7_neem_1 |
| data/raw/MedicinalLeafBD/Neem/neem_1.jpg | Azadirachta indica | MedicinalLeafBD | medleafbd_neem_1 |

- `species`: always the scientific name, so the same plant from different datasets merges into one class.
- `group`: images that must stay in the same split (near-duplicates). If omitted, each image is its own group.

`data/descriptions.json`, botanical descriptions per species:

```json
{
  "Azadirachta indica": ["Leaves imparipinnate; leaflets lanceolate, falcate, serrate ..."],
  "Centella asiatica": ["Leaves orbicular-reniform, long-petioled, crenate margins ..."]
}
```

## 2. Build text prototypes

```bash
python -m ayurleaf.text_prototypes --descriptions data/descriptions.json --out artifacts/text_prototypes.pt
```

## 3. Train

```bash
# Main model, grouped stratified split
python -m ayurleaf.train --manifest data/processed/manifest.csv --out-dir runs/full

# Leave-one-dataset-out (headline generalisation result)
bash scripts/run_lodo.sh data/processed/manifest.csv

# Open-set: hold some species out completely
python -m ayurleaf.train --unknown-species "Mikania micrantha" "Andrographis paniculata" --out-dir runs/openset

# Ablations
python -m ayurleaf.train --no-text-prototypes --no-domain --out-dir runs/abl_base   # backbone + cosine head
python -m ayurleaf.train --no-domain                  --out-dir runs/abl_text      # + text prototypes
python -m ayurleaf.train --no-text-prototypes         --out-dir runs/abl_domain    # + source invariance
```

Each run writes `best.pt`, `config.json`, `history.json`, `results.json` and the split CSVs to its `--out-dir`.

## 4. Use in the web app

```python
from PIL import Image
from ayurleaf.inference import PlantIdentifier

identifier = PlantIdentifier("runs/full/best.pt")
print(identifier.predict(Image.open("leaf.jpg")))
```

## Notes

- Default backbone `convnext_tiny.fb_in22k` fits an RTX 4060 Ti 16 GB at batch 32, 224 px, with AMP. Any timm model name works (`--backbone efficientnetv2_rw_s`, `--backbone swin_tiny_patch4_window7_224`).
- Run each experiment with 3–5 seeds and report mean ± std.
- For Grad-CAM, use `pytorch-grad-cam` on `model.backbone`, with the target score set to the cosine logit of the predicted class.
