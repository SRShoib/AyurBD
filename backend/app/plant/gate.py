"""Leaf gate: a linear head on BioCLIP image features, in front of the species model.

BioCLIP turns the photo into a feature vector; a small linear head (`gate_head.npz`, trained by
`ml/tools/gate_calibrate.py`) gives the probability of four classes: a single leaf, a whole plant
or flower, a medical image (X-ray or scan), anything else. A photo goes on to the species model
only if the leaf probability reaches the frozen cut-off. Otherwise the most probable of the other
three classes decides the reply: close photo, medical reply, or not a leaf.

Zero-shot prompts were tried first and did not separate leaves from non-leaves (runs/gate_probe)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict

CLASSES = ("leaf", "whole_plant", "medical", "other")
Decision = Literal["leaf", "whole_plant", "medical", "not_leaf"]
FROZEN_NAME = "gate_frozen.json"


class GateConfig(BaseModel):
    """`gate.yaml`."""

    model_config = ConfigDict(extra="forbid")

    model: str
    cache_dir: str | None = None
    head: str  # the head file, next to gate.yaml
    path: Path | None = None

    @classmethod
    def load(cls, path: Path) -> GateConfig:
        """Read and validate; the head file must exist."""
        config = cls.model_validate(
            {**yaml.safe_load(Path(path).read_text(encoding="utf-8")), "path": Path(path)})
        if not config.head_path.exists():
            raise ValueError(f"gate head not found: {config.head_path}")
        return config

    @property
    def head_path(self) -> Path:
        """Where the head file is."""
        return Path(self.path).with_name(self.head) if self.path else Path(self.head)

    def sha256(self) -> str:
        """Identifies the feature model and the head a cut-off was chosen for."""
        h = hashlib.sha256(self.model.encode("utf-8"))
        h.update(self.head_path.read_bytes())
        return h.hexdigest()[:16]


@dataclass(frozen=True)
class Head:
    """A linear head: softmax(features @ coef.T + intercept) over `classes`."""

    classes: tuple[str, ...]
    coef: np.ndarray
    intercept: np.ndarray

    @classmethod
    def load(cls, path: Path) -> Head:
        """Read a head file; its classes must be the gate's four."""
        data = np.load(path, allow_pickle=False)
        head = cls(tuple(str(c) for c in data["classes"]), data["coef"].astype(np.float64),
                   data["intercept"].astype(np.float64))
        if set(head.classes) != set(CLASSES):
            raise ValueError(f"gate head classes {head.classes}, expected {CLASSES}")
        return head

    def save(self, path: Path) -> None:
        """Write the head file."""
        np.savez(path, classes=np.array(self.classes), coef=self.coef,
                 intercept=self.intercept)

    def probabilities(self, features: np.ndarray) -> dict[str, float]:
        """Class probabilities of one feature vector (or the rows of a matrix: dict of arrays)."""
        logits = np.atleast_2d(features) @ self.coef.T + self.intercept
        e = np.exp(logits - logits.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        out = {c: p[:, i] for i, c in enumerate(self.classes)}
        return {c: float(v[0]) for c, v in out.items()} if np.ndim(features) == 1 else out


class NotFrozenError(RuntimeError):
    """No cut-off has been frozen for this gate."""


def frozen_path(config_path: Path) -> Path:
    """Where the cut-off of the gate at `config_path` is written."""
    return Path(config_path).with_name(FROZEN_NAME)


def load_cutoff(config_path: Path, config: GateConfig) -> float:
    """The frozen leaf cut-off; refuses a missing one or one made for another head."""
    path = frozen_path(config_path)
    if not path.exists():
        raise NotFrozenError("run `python -m ml.tools.gate_calibrate` first")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("gate_sha256") != config.sha256():
        raise NotFrozenError("the frozen cut-off belongs to another head or model")
    return float(data["t_leaf"])


def decide(scores: dict[str, float], t_leaf: float) -> Decision:
    """The rule: a leaf if its probability reaches the cut-off, else the best other class."""
    if scores["leaf"] >= t_leaf:
        return "leaf"
    rest = {k: scores[k] for k in CLASSES if k != "leaf"}
    return {"whole_plant": "whole_plant", "medical": "medical", "other": "not_leaf"}[
        max(rest, key=rest.__getitem__)]


@dataclass(frozen=True)
class GateResult:
    """What the gate saw."""

    decision: Decision
    scores: dict[str, float]


Encoder = Callable[[Image.Image], np.ndarray]
"""An upright RGB image -> a unit-length BioCLIP feature vector."""


def bioclip_encoder(config: GateConfig, device: str | None = None) -> Encoder:
    """Load BioCLIP once."""
    import open_clip
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(config.model,
                                                                 cache_dir=config.cache_dir)
    model = model.to(device).eval()

    @torch.no_grad()
    def encode(image: Image.Image) -> np.ndarray:
        x = preprocess(image).unsqueeze(0).to(device)
        feature = model.encode_image(x).float()
        return (feature / feature.norm(dim=-1, keepdim=True))[0].cpu().numpy()

    return encode


class LeafGate:
    """The encoder, the head and the frozen cut-off."""

    def __init__(self, encoder: Encoder, head: Head, t_leaf: float) -> None:
        self.encoder, self.head, self.t_leaf = encoder, head, t_leaf

    def scores(self, image: Image.Image) -> dict[str, float]:
        """The four class probabilities of a photo, turned upright first."""
        upright = ImageOps.exif_transpose(image).convert("RGB")
        return self.head.probabilities(self.encoder(upright))

    def __call__(self, image: Image.Image) -> GateResult:
        scores = self.scores(image)
        return GateResult(decide(scores, self.t_leaf), scores)


def load_gate(config_path: Path, device: str | None = None) -> LeafGate:
    """The gate as served; refuses to load without a frozen cut-off for this head."""
    config = GateConfig.load(config_path)
    t_leaf = load_cutoff(config_path, config)  # before loading the model
    return LeafGate(bioclip_encoder(config, device), Head.load(config.head_path), t_leaf)
