"""The source-invariance branch: GRL schedule, the domain head's input and precision."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ayurleaf.config import Config
from ayurleaf.model import AyurLeafProtoNet, grl_for_config, grl_schedule


def tiny_model(num_sources: int = 3) -> AyurLeafProtoNet:
    return AyurLeafProtoNet("resnet18", num_classes=4, num_sources=num_sources, embed_dim=16,
                            pretrained=False, img_size=32)


def test_grl_is_zero_during_warmup_then_ramps_linearly_to_the_cap() -> None:
    assert grl_schedule(0.0, start=0.1, grl_max=0.5) == 0.0
    assert grl_schedule(0.1, start=0.1, grl_max=0.5) == 0.0
    assert grl_schedule(0.55, start=0.1, grl_max=0.5) == pytest.approx(0.25)
    assert grl_schedule(1.0, start=0.1, grl_max=0.5) == pytest.approx(0.5)
    assert grl_schedule(7.0, start=0.1, grl_max=0.5) == pytest.approx(0.5)     # held at the cap
    values = [grl_schedule(p / 100, 0.1, 0.5) for p in range(101)]
    assert values == sorted(values)


def test_grl_for_config_starts_where_the_warmup_ends_and_stays_below_the_cap() -> None:
    cfg = Config()                                       # warm-up 2 of 20 epochs, cap 0.5
    assert cfg.warmup_epochs == 2 and cfg.grl_max == 0.5
    assert grl_for_config(cfg, 0.10) == 0.0
    assert grl_for_config(cfg, 0.5) == pytest.approx(0.5 * 0.4 / 0.9)
    # the old DANN schedule was already 0.46 at 10 % of the schedule: the new one is far gentler
    assert grl_for_config(cfg, 0.2) < 0.06


def test_domain_head_sees_the_unit_norm_embedding_in_fp32() -> None:
    model = tiny_model().eval()
    x = torch.randn(4, 3, 32, 32)
    out = model(x, grl_lambda=0.5)
    assert out["domain_logits"].dtype == torch.float32
    assert torch.allclose(out["emb"].norm(dim=1), torch.ones(4), atol=1e-5)
    expected = model.domain_head(out["emb"].float())
    assert torch.allclose(out["domain_logits"], expected, atol=1e-6)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):      # even under autocast
        assert model(x, grl_lambda=0.5)["domain_logits"].dtype == torch.float32


def test_domain_logits_cannot_grow_with_the_raw_feature_norm() -> None:
    """Scaling the last projection layer scales the raw features, not the domain logits."""
    model = tiny_model().eval()
    x = torch.randn(4, 3, 32, 32)
    before = model(x, grl_lambda=0.5)["domain_logits"]
    last = model.img_proj[-1]
    with torch.no_grad():
        last.weight.mul_(1000.0)
        last.bias.mul_(1000.0)
    after = model(x, grl_lambda=0.5)["domain_logits"]
    assert torch.allclose(before, after, atol=1e-3)


def test_the_reversal_still_flips_the_gradient_into_the_backbone() -> None:
    model = tiny_model().train()
    x = torch.randn(6, 3, 32, 32)
    s = torch.tensor([0, 1, 2, 0, 1, 2])

    def grad_of_domain_loss(grl: float) -> torch.Tensor:
        model.zero_grad()
        out = model(x, grl_lambda=grl)
        F.cross_entropy(out["domain_logits"], s).backward()
        return model.img_proj[0].weight.grad.clone()

    torch.manual_seed(0)
    g1 = grad_of_domain_loss(1.0)
    torch.manual_seed(0)                                       # same dropout masks
    g_half = grad_of_domain_loss(0.5)
    assert g1.abs().sum() > 0
    assert torch.allclose(g_half, 0.5 * g1, rtol=1e-3, atol=1e-6)    # strength scales the gradient
    # the same loss without the reversal layer gives the opposite gradient
    torch.manual_seed(0)
    model.zero_grad()
    emb = F.normalize(model.img_proj(model.backbone(x)), dim=-1)
    F.cross_entropy(model.domain_head(emb), s).backward()
    plain = model.img_proj[0].weight.grad.clone()
    assert torch.allclose(g1, -plain, rtol=1e-3, atol=1e-6)


def test_no_domain_head_without_sources_or_without_the_reversal() -> None:
    assert "domain_logits" not in tiny_model(num_sources=1)(torch.randn(2, 3, 32, 32), 0.5)
    assert "domain_logits" not in tiny_model()(torch.randn(2, 3, 32, 32), 0.0)
