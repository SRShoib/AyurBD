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
python -m ayurleaf.text_prototypes --descriptions data/processed/descriptions.json \
    --out artifacts/text_prototypes.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_ENCODER = "sentence-transformers/all-mpnet-base-v2"


def description_texts(descs: str | list[str] | list[dict]) -> list[str]:
    """Non-empty description strings from either input format.

    Accepts a string, a list of strings, or the KB export format (`kb.export_descriptions`):
    a list of `{"text": <leaf sentences>, "source_id": ..., ...}` entries; there only `text`
    (the leaf sentences) is used.
    """
    if isinstance(descs, str):
        descs = [descs]
    out = []
    for d in descs:
        t = d.get("text", "") if isinstance(d, dict) else d
        if t and t.strip():
            out.append(t.strip())
    return out


@torch.no_grad()
def encode(texts: list[str], tokenizer, model, device, batch_size: int = 16) -> torch.Tensor:
    """Mean-pooled, L2-normalised sentence embeddings, one row per text."""
    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                          max_length=256, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)  # mean pooling
        chunks.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(chunks)


PROMPT_TEMPLATE = "Leaf of {name}. {text}"


def main() -> None:
    """CLI: encode descriptions into one prototype per species and save them with provenance."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptions", required=True)
    ap.add_argument("--out", default="artifacts/text_prototypes.pt")
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    args = ap.parse_args()

    raw = Path(args.descriptions).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder).to(device).eval()

    species, vectors, n_texts, skipped = [], [], {}, []
    for name, descs in sorted(data.items()):
        texts = [PROMPT_TEMPLATE.format(name=name, text=d) for d in description_texts(descs)]
        if not texts:
            print(f"[skip] no description for {name}")
            skipped.append(name)
            continue
        emb = encode(texts, tokenizer, model, device).mean(0)
        species.append(name)
        vectors.append(F.normalize(emb, dim=-1))
        n_texts[name] = len(texts)
    if not vectors:
        raise SystemExit(f"No species in {args.descriptions} has description text.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"species": species, "embeddings": torch.stack(vectors), "encoder": args.encoder,
                "descriptions_sha256": hashlib.sha256(raw).hexdigest(),
                "prompt_template": PROMPT_TEMPLATE, "texts_per_species": n_texts,
                "skipped_species": skipped}, args.out)
    print(f"Saved {len(species)} prototypes (dim={vectors[0].numel()}) -> {args.out}; "
          f"skipped {len(skipped)}: {skipped}")


if __name__ == "__main__":
    main()
