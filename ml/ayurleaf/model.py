"""AyurLeaf-ProtoNet: knowledge-guided, source-invariant, open-set plant recogniser.

Components
1. Backbone (timm) -> projection -> L2-normalised image embedding.
2. Class prototypes from botanical text descriptions (frozen text encoder output),
   mapped by a learnable projection, plus a small learnable residual offset per class
   ("residual prototype refinement"). Logits = scaled cosine similarity.
3. Domain head behind a gradient reversal layer that predicts the source dataset from the
   unit-norm image embedding (computed in fp32), pushing the backbone to discard
   dataset-specific cues (background, camera). The reversal is off during warm-up, then
   ramps linearly to a cap (see `grl_schedule`).
4. Open-set score = max cosine similarity to any prototype.
"""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_backbone(name: str, pretrained: bool = True, img_size: int | None = None) -> nn.Module:
    """Create a timm feature extractor (no classifier) for any model used in the study.

    Plain CNNs accept any input size. ViT and Swin have size-dependent position tables, so
    `img_size` is passed to timm for them (Swin also gets window = img_size / 32, e.g. 7 at 224
    and 12 at 384); pretrained position embeddings are interpolated by timm.
    """
    kw: dict = {}
    if img_size is not None:
        if name.startswith("vit"):
            kw["img_size"] = img_size
        elif name.startswith("swin"):
            kw.update(img_size=img_size, window_size=img_size // 32)
    return timm.create_model(name, pretrained=pretrained, num_classes=0, **kw)


def feature_width(backbone: nn.Module) -> int:
    """Width of the features a headless timm backbone returns.

    Usually `num_features`; MobileNetV3 adds a last convolution before its classifier, so its
    output is `head_hidden_size` wide.
    """
    return getattr(backbone, "head_hidden_size", None) or backbone.num_features


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class AyurLeafProtoNet(nn.Module):
    def __init__(
        self,
        backbone: str,
        num_classes: int,
        num_sources: int,
        embed_dim: int = 512,
        text_embeddings: torch.Tensor | None = None,
        pretrained: bool = True,
        img_size: int | None = None,
    ):
        super().__init__()
        self.backbone = build_backbone(backbone, pretrained, img_size)
        feat_dim = feature_width(self.backbone)

        self.img_proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim),
        )

        if text_embeddings is not None:
            if text_embeddings.shape[0] != num_classes:
                raise ValueError("text_embeddings must have one row per class")
            self.register_buffer("text_emb", F.normalize(text_embeddings.float(), dim=-1))
            self.text_proj = nn.Linear(text_embeddings.shape[1], embed_dim)
            self.base_proto = None
        else:
            self.text_emb = None
            self.text_proj = None
            self.base_proto = nn.Parameter(torch.randn(num_classes, embed_dim) * 0.02)

        self.proto_offset = nn.Parameter(torch.zeros(num_classes, embed_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        self.domain_head = None
        if num_sources > 1:
            self.domain_head = nn.Sequential(
                nn.Linear(embed_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(256, num_sources),
            )

    @property
    def uses_text(self) -> bool:
        return self.text_emb is not None

    def prototypes(self) -> torch.Tensor:
        base = self.text_proj(self.text_emb) if self.uses_text else self.base_proto
        return F.normalize(base + self.proto_offset, dim=-1)

    def forward(self, x: torch.Tensor, grl_lambda: float = 0.0) -> dict:
        feats = self.img_proj(self.backbone(x))
        emb = F.normalize(feats, dim=-1)
        cos = emb @ self.prototypes().t()
        scale = self.logit_scale.exp().clamp(max=100.0)
        out = {"logits": cos * scale, "cos": cos, "emb": emb}
        if self.domain_head is not None and grl_lambda > 0:
            # unit-norm input: the reversed gradient cannot inflate the feature norm (the cosine
            # classifier ignores it), which made the domain loss and gradients explode (Phase 3
            # stability diagnostic). fp32: no fp16 overflow in the domain head.
            with torch.autocast(device_type=emb.device.type, enabled=False):
                out["domain_logits"] = self.domain_head(GradReverse.apply(emb.float(), grl_lambda))
        return out


class LinearClassifier(nn.Module):
    """Baseline: the same timm backbone with a standard linear classification head.

    No text prototypes, no domain head, no cosine scaling. `forward` returns the same dict
    keys as `AyurLeafProtoNet` (`cos` is None), so the training loop is shared.
    """

    uses_text = False

    def __init__(self, backbone: str, num_classes: int, pretrained: bool = True,
                 img_size: int | None = None):
        super().__init__()
        self.backbone = build_backbone(backbone, pretrained, img_size)
        self.head = nn.Linear(feature_width(self.backbone), num_classes)
        self.domain_head = None

    def forward(self, x: torch.Tensor, grl_lambda: float = 0.0) -> dict:
        feats = self.backbone(x)
        return {"logits": self.head(feats), "cos": None, "emb": feats}


def grl_schedule(progress: float, start: float = 0.0, grl_max: float = 1.0) -> float:
    """Reversal strength: 0 until `progress` reaches `start`, then a linear ramp that reaches
    `grl_max` at progress 1 and stays there.

    `progress` is the share of the schedule done (step / schedule steps); `start` is the share
    taken by the learning-rate warm-up, so the reversal never ramps during warm-up. Replaces the
    DANN sigmoid, which reached 0.46 within two epochs and, with unnormalised features, made
    12 of 16 tuning trials collapse (docs/PLAN.md, Phase 3).
    """
    if progress <= start:
        return 0.0
    return grl_max * min(1.0, (progress - start) / max(1e-9, 1.0 - start))


def grl_for_config(cfg, progress: float) -> float:
    """`grl_schedule` with the warm-up share and the cap taken from the config."""
    return grl_schedule(progress, start=cfg.warmup_epochs / cfg.schedule_epochs,
                        grl_max=cfg.grl_max)


def compute_loss(model: AyurLeafProtoNet, out: dict, y, s, cfg) -> tuple[torch.Tensor, dict]:
    cls_loss = F.cross_entropy(out["logits"], y, label_smoothing=cfg.label_smoothing)
    loss = cls_loss
    parts = {"cls": cls_loss.item()}

    if "domain_logits" in out:
        dom_loss = F.cross_entropy(out["domain_logits"], s)
        loss = loss + cfg.lambda_domain * dom_loss
        parts["domain"] = dom_loss.item()

    if model.uses_text and cfg.lambda_offset > 0:
        off_loss = model.proto_offset.pow(2).sum(dim=1).mean()
        loss = loss + cfg.lambda_offset * off_loss
        parts["offset"] = off_loss.item()

    return loss, parts
