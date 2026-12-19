"""Load a trained checkpoint and identify plants from images (use this from FastAPI).

from ayurleaf.inference import PlantIdentifier
identifier = PlantIdentifier("runs/full/best.pt")
result = identifier.predict(Image.open("leaf.jpg"))
# {"known": True, "species": "Centella asiatica", "similarity": 0.83, "top_k": [...]}
"""
from __future__ import annotations

import torch
from PIL import Image, ImageOps

from .data import build_transforms
from .model import AyurLeafProtoNet
from .preprocess import DEFAULT_FILL


class PlantIdentifier:
    def __init__(self, checkpoint: str, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint, map_location=self.device)
        cfg = ckpt["config"]
        self.class_names: list[str] = ckpt["class_names"]
        if "threshold" not in ckpt:
            raise ValueError(f"{checkpoint} has no open-set threshold (not a finished run)")
        self.threshold: float = ckpt["threshold"]

        placeholder = None
        if ckpt.get("text_dim"):
            placeholder = torch.zeros(len(self.class_names), ckpt["text_dim"])
        self.model = AyurLeafProtoNet(
            cfg["backbone"], len(self.class_names), ckpt["num_sources"],
            cfg["embed_dim"], placeholder, pretrained=False, img_size=cfg["img_size"],
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        # Phase 5: user photos go through ayurleaf.preprocess first when the checkpoint was
        # trained on the `pre` or `aug` variant (see cfg["variant"]); then this transform.
        self.variant: str = cfg.get("variant", "orig")
        self.transform = build_transforms(
            cfg["img_size"], ckpt["mean"], ckpt["std"], tuple(cfg.get("pad_fill", DEFAULT_FILL)))

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> dict:
        # same EXIF handling as LeafDataset, so phone photos are oriented as in training
        image = ImageOps.exif_transpose(image).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        out = self.model(x)
        cos = out["cos"][0].float()
        probs = out["logits"][0].float().softmax(-1)
        values, idx = cos.topk(min(top_k, len(self.class_names)))
        best = float(values[0])
        return {
            "known": best >= self.threshold,
            "species": self.class_names[idx[0]] if best >= self.threshold else None,
            "similarity": best,
            "threshold": self.threshold,
            "top_k": [
                {"species": self.class_names[i], "similarity": float(v), "prob": float(probs[i])}
                for v, i in zip(values.tolist(), idx.tolist(), strict=True)
            ],
        }
