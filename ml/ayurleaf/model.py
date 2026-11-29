"""AyurLeaf-ProtoNet: knowledge-guided, source-invariant, open-set plant recogniser.

Components
1. Backbone (timm) -> projection -> L2-normalised image embedding.
2. Class prototypes from botanical text descriptions (frozen text encoder output),
   mapped by a learnable projection, plus a small learnable residual offset per class
   ("residual prototype refinement"). Logits = scaled cosine similarity.
3. Domain head behind a gradient reversal layer that predicts the source dataset,
   pushing the backbone to discard dataset-specific cues (background, camera).
4. Open-set score = max cosine similarity to any prototype.
"""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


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
    ):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features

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
            out["domain_logits"] = self.domain_head(GradReverse.apply(feats, grl_lambda))
        return out


def grl_schedule(progress: float) -> float:
    """DANN schedule: ramps the reversal strength from 0 to 1 over training."""
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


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
