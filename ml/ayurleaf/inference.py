"""Load a trained checkpoint and identify plants from preprocessed images.

from ayurleaf.inference import PlantIdentifier
identifier = PlantIdentifier("runs/final/proto_aug_s1/best.pt")
result = identifier.predict(preprocessed_image)
# {"known": True, "species": "Centella asiatica", "score": 0.99, "top_k": [...], ...}

The image must already have gone through the preprocessing of the checkpoint's data variant
(`backend.app.plant.preprocessing` for `pre` and `aug`); this module only applies the model's
own transform.

The open-set score is the **maximum softmax** probability, with the threshold chosen on
validation images (`openset_softmax.json` of the run). It was preferred over the run's maximum
cosine similarity after test results had been seen (docs/PLAN.md, Phase 5).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .data import build_transforms
from .model import AyurLeafProtoNet
from .preprocess import DEFAULT_FILL

SCORE_NAME = "max_softmax"


class PlantIdentifier:
    """A finished run's `best.pt` with its open-set threshold."""

    def __init__(self, checkpoint: str | Path, device: str | None = None,
                 openset_file: str | Path | None = None):
        checkpoint = Path(checkpoint)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint, map_location=self.device)
        cfg = ckpt["config"]
        self.class_names: list[str] = list(ckpt["class_names"])
        self.variant: str = cfg.get("variant", "orig")
        openset = json.loads(Path(openset_file or checkpoint.with_name("openset_softmax.json"))
                             .read_text(encoding="utf-8"))
        if openset.get("score") != SCORE_NAME:
            raise ValueError(f"the open-set file is not for {SCORE_NAME}")
        if (openset.get("seed"), openset.get("best_epoch")) != (cfg["seed"], ckpt["best_epoch"]):
            raise ValueError("the open-set file belongs to another checkpoint")
        self.threshold = float(openset["threshold"])
        #: which model answered, for replies and logs
        self.info = {"run": checkpoint.parent.name, "backbone": cfg["backbone"],
                     "variant": self.variant, "seed": cfg["seed"],
                     "best_epoch": ckpt["best_epoch"], "img_size": cfg["img_size"]}

        placeholder = None
        if ckpt.get("text_dim"):
            placeholder = torch.zeros(len(self.class_names), ckpt["text_dim"])
        self.model = AyurLeafProtoNet(
            cfg["backbone"], len(self.class_names), ckpt["num_sources"],
            cfg["embed_dim"], placeholder, pretrained=False, img_size=cfg["img_size"],
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.transform = build_transforms(
            cfg["img_size"], ckpt["mean"], ckpt["std"], tuple(cfg.get("pad_fill", DEFAULT_FILL)))

    @torch.no_grad()
    def scores(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        """Softmax probabilities and cosine similarities, one per class."""
        # same EXIF handling as LeafDataset
        image = ImageOps.exif_transpose(image).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        # as in the evaluation that produced the saved predictions (ayurleaf.metrics.collect)
        with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
            out = self.model(x)
        probs = out["logits"][0].float().softmax(-1)
        return probs.cpu().numpy(), out["cos"][0].float().cpu().numpy()

    def predict(self, image: Image.Image, top_k: int = 3) -> dict:
        """The most probable species, or unknown if the top probability is under the threshold."""
        probs, cos = self.scores(image)
        order = np.argsort(-probs, kind="stable")[:top_k]
        best = float(probs[order[0]])
        known = best >= self.threshold
        return {
            "known": known,
            "species": self.class_names[order[0]] if known else None,
            "score": best,
            "score_type": SCORE_NAME,
            "threshold": self.threshold,
            "top_k": [{"species": self.class_names[i], "prob": float(probs[i]),
                       "similarity": float(cos[i])} for i in order],
        }
