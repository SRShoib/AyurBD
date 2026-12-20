"""Pooling checks, and one GPU check of the real embedding models."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kb.embed import MODELS, TransformerEmbedder, cached_snapshot, pool


def test_cls_pooling_takes_the_first_token() -> None:
    hidden = torch.tensor([[[3.0, 4.0], [1.0, 0.0]]])
    out = pool(hidden, torch.tensor([[1, 1]]), "cls")
    assert torch.allclose(out, torch.tensor([[0.6, 0.8]]))


def test_mean_pooling_ignores_padding() -> None:
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]]])
    out = pool(hidden, torch.tensor([[1, 1, 0]]), "mean")
    assert torch.allclose(out, torch.full((1, 2), 0.5**0.5))


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown embedding model"):
        TransformerEmbedder("nope")


@pytest.mark.gpu
@pytest.mark.parametrize("name", list(MODELS))
def test_real_model_links_bangla_and_english(name: str) -> None:
    if cached_snapshot(MODELS[name].hf_id) is None:
        pytest.skip(f"{name} not downloaded")
    emb = TransformerEmbedder(name)
    names = emb.embed_passages(["constipation", "asthma"])
    query = emb.embed_queries(["কোষ্ঠকাঠিন্য"])
    assert np.allclose(np.linalg.norm(names, axis=1), 1, atol=1e-3)
    assert int(np.argmax(names @ query[0])) == 0
