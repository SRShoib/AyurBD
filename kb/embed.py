"""Multilingual text embeddings with plain `transformers`.

Two candidate models, each pooled as its authors describe:
- `bge-m3` (BAAI/bge-m3): the first ([CLS]) token, no prefixes.
- `multilingual-e5-base` (intfloat/multilingual-e5-base): masked mean of the tokens, with the
  required `query: ` / `passage: ` prefixes.
Vectors are L2-normalised, so a dot product is the cosine similarity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np


@dataclass(frozen=True)
class EmbedSpec:
    """How to load and use one embedding model."""

    hf_id: str
    pooling: Literal["cls", "mean"]
    query_prefix: str = ""
    passage_prefix: str = ""


#: ordered from smallest to largest: a benchmark tie goes to the first
MODELS: dict[str, EmbedSpec] = {
    "multilingual-e5-base": EmbedSpec("intfloat/multilingual-e5-base", "mean", "query: ",
                                      "passage: "),
    "bge-m3": EmbedSpec("BAAI/bge-m3", "cls"),
}


class Embedder(Protocol):
    """Anything that turns texts into unit vectors."""

    name: str

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Vectors for what the user typed, shape (len(texts), dim)."""
        ...

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Vectors for the stored names, shape (len(texts), dim)."""
        ...


class TransformerEmbedder:
    """A Hugging Face encoder loaded once and reused."""

    def __init__(self, name: str, device: str | None = None, batch_size: int = 32,
                 max_length: int = 128) -> None:
        import torch  # imported lazily: tests use a fake embedder
        from transformers import AutoModel, AutoTokenizer

        if name not in MODELS:
            raise ValueError(f"unknown embedding model {name!r}; choose from {list(MODELS)}")
        self.name = name
        self.spec = MODELS[name]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        # the local cache first: a cached model must load without any call to the Hub (the
        # calls transformers makes can hang on a bad connection)
        local = cached_snapshot(self.spec.hf_id)
        source = str(local) if local else self.spec.hf_id
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=bool(local))
        self.model = AutoModel.from_pretrained(source, dtype=dtype,
                                               local_files_only=bool(local))
        self.model = self.model.to(self.device).eval()
        #: model commit on the Hub, recorded with benchmark results
        snapshot = local or cached_snapshot(self.spec.hf_id)
        self.revision: str | None = snapshot.name if snapshot else None

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Unit vectors for user queries."""
        return self._embed([self.spec.query_prefix + t for t in texts])

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Unit vectors for stored names."""
        return self._embed([self.spec.passage_prefix + t for t in texts])

    def _embed(self, texts: list[str]) -> np.ndarray:
        import torch

        out: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(texts[start:start + self.batch_size], padding=True,
                                   truncation=True, max_length=self.max_length,
                                   return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state.float()
            out.append(pool(hidden, batch["attention_mask"], self.spec.pooling).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 0), dtype=np.float32)


def cached_snapshot(hf_id: str) -> Path | None:
    """The folder of a model that is fully downloaded (config and weights), else None."""
    from huggingface_hub import try_to_load_from_cache

    config = try_to_load_from_cache(hf_id, "config.json")
    if not isinstance(config, str):
        return None
    folder = Path(config).parent
    weights = any((folder / n).exists() for n in ("model.safetensors", "pytorch_model.bin"))
    return folder if weights else None


def pool(hidden, mask, how: str):
    """Reduce token states (batch, tokens, dim) to unit sentence vectors."""
    import torch

    if how == "cls":
        vectors = hidden[:, 0]
    else:
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        vectors = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
    return torch.nn.functional.normalize(vectors, dim=-1)
