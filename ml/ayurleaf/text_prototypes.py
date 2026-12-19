"""Encode botanical descriptions into one prototype vector per species.

All descriptions of a species are joined into one text and encoded once. A text longer than the
encoder's token limit is an error: nothing is cut off silently.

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
import yaml
from transformers import AutoModel, AutoTokenizer

DEFAULT_ENCODER = "sentence-transformers/all-mpnet-base-v2"
MAX_TOKENS = 256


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
                          max_length=MAX_TOKENS, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)  # mean pooling
        chunks.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(chunks)


PROMPT_TEMPLATE = "Leaf of {name}. {text}"


def species_texts(data: dict, classes: list[str] | None = None) -> dict[str, str]:
    """The one prompt per species: the template with all its descriptions joined, in file order.

    With `classes`, every one of them must have a description, and only they are returned.
    """
    texts = {name: " ".join(description_texts(descs)) for name, descs in data.items()}
    texts = {name: PROMPT_TEMPLATE.format(name=name, text=t) for name, t in texts.items() if t}
    if classes is None:
        return dict(sorted(texts.items()))
    missing = sorted(set(classes) - set(texts))
    if missing:
        raise ValueError(f"no description for {len(missing)} classes: {missing}")
    return {name: texts[name] for name in sorted(classes)}


def token_counts(texts: dict[str, str], tokenizer) -> dict[str, int]:
    """Tokens per species, special tokens included; raises if any text would be cut off."""
    counts = {name: len(tokenizer(text, truncation=False)["input_ids"])
              for name, text in texts.items()}
    long = {name: n for name, n in counts.items() if n > MAX_TOKENS}
    if long:
        raise ValueError(f"texts longer than {MAX_TOKENS} tokens would be cut off: {long}")
    return counts


def main() -> None:
    """CLI: encode descriptions into one prototype per species and save them with provenance."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptions", required=True)
    ap.add_argument("--out", default="artifacts/text_prototypes.pt")
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    ap.add_argument("--classes", default="ml/configs/classes.yaml",
                    help="every class listed here must have a description ('' = no check)")
    args = ap.parse_args()

    raw = Path(args.descriptions).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder).to(device).eval()

    classes = None
    if args.classes:
        classes = yaml.safe_load(Path(args.classes).read_text(encoding="utf-8"))["classes"]
    texts = species_texts(data, classes)
    if not texts:
        raise SystemExit(f"No species in {args.descriptions} has description text.")
    tokens = token_counts(texts, tokenizer)
    species = list(texts)
    embeddings = encode(list(texts.values()), tokenizer, model, device)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"species": species, "embeddings": embeddings, "encoder": args.encoder,
                "descriptions_sha256": hashlib.sha256(raw).hexdigest(),
                "prompt_template": PROMPT_TEMPLATE, "max_tokens": MAX_TOKENS,
                "texts": texts, "tokens_per_species": tokens,
                "entries_per_species": {n: len(description_texts(data[n])) for n in species}},
               args.out)
    longest = max(tokens, key=tokens.get)
    print(f"Saved {len(species)} prototypes (dim={embeddings.shape[1]}) -> {args.out}; "
          f"tokens {min(tokens.values())}-{tokens[longest]} (longest: {longest}), "
          f"limit {MAX_TOKENS}")


if __name__ == "__main__":
    main()
