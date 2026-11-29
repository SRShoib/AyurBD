"""Encode botanical descriptions into one prototype vector per species.

Input JSON (one or more descriptions per species, ideally from the Ayurvedic
Pharmacopeia of Bangladesh and MPBD macroscopic descriptions):

{
  "Azadirachta indica": [
    "Leaves imparipinnate, leaflets lanceolate, falcate, with serrate margins ...",
    "Bitter-tasting compound leaves with 9-15 alternate leaflets ..."
  ],
  "Centella asiatica": ["Leaves orbicular-reniform, long-petioled, crenate margins ..."]
}

Usage:
python -m ayurleaf.text_prototypes --descriptions data/descriptions.json \
    --out artifacts/text_prototypes.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_ENCODER = "sentence-transformers/all-mpnet-base-v2"


@torch.no_grad()
def encode(texts: list[str], tokenizer, model, device, batch_size: int = 16) -> torch.Tensor:
    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                          max_length=256, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)  # mean pooling
        chunks.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(chunks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptions", required=True)
    ap.add_argument("--out", default="artifacts/text_prototypes.pt")
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    args = ap.parse_args()

    data: dict[str, list[str]] = json.loads(Path(args.descriptions).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder).to(device).eval()

    species, vectors = [], []
    for name, descs in sorted(data.items()):
        if isinstance(descs, str):
            descs = [descs]
        texts = [f"Leaf of {name}. {d}" for d in descs if d.strip()]
        if not texts:
            print(f"[skip] no description for {name}")
            continue
        emb = encode(texts, tokenizer, model, device).mean(0)
        species.append(name)
        vectors.append(F.normalize(emb, dim=-1))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"species": species, "embeddings": torch.stack(vectors), "encoder": args.encoder}, args.out)
    print(f"Saved {len(species)} prototypes (dim={vectors[0].numel()}) -> {args.out}")


if __name__ == "__main__":
    main()
