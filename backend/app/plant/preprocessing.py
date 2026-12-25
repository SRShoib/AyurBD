"""A user's photo, treated exactly like the images the model was evaluated on.

`preprocess_image` (the shared function) with the training config, then the JPEG save that the
`pre` files went through. At start-up the config, the mask network's weights and the library
versions are compared with the manifest of the preprocessed training images."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

from PIL import Image

from ayurleaf.preprocess import (
    MaskFn,
    PreprocessConfig,
    preprocess_image,
    rembg_mask_fn,
)
from ml.tools.preprocess_images import JPEG_QUALITY, library_versions, weights_sha256

log = logging.getLogger(__name__)
#: mask statuses that mean no leaf could be cut out (`ayurleaf.preprocess.mask_stats`)
COVERAGE_REASONS = frozenset({"coverage_low", "coverage_high", "all_borders"})


class PreprocessMismatch(RuntimeError):
    """This machine would not reproduce the training preprocessing."""


def mismatches(cfg: PreprocessConfig, meta: dict) -> list[str]:
    """What differs from the run that made the training images."""
    out = []
    if cfg.sha256() != meta["cfg_sha"]:
        out.append("config")
    if weights_sha256(cfg.mask_model) != meta["mask_weights_sha256"]:
        out.append("mask weights")
    installed = library_versions()
    out += [f"{name} {installed.get(name)} (training: {version})"
            for name, version in meta["libraries"].items() if installed.get(name) != version]
    return out


class Preprocessor:
    """Built once: the config, the mask network and the check against the training run."""

    def __init__(self, config_path: Path, meta_path: Path, *, mask_fn: MaskFn | None = None,
                 allow_mismatch: bool = False) -> None:
        self.cfg = PreprocessConfig.from_yaml(config_path)
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.mismatches = mismatches(self.cfg, meta)
        if self.mismatches:
            if not allow_mismatch:
                raise PreprocessMismatch(", ".join(self.mismatches))
            log.warning("preprocessing differs from training: %s", self.mismatches)
        #: the preprocessing version, as the training manifest names it
        self.run_key: str = meta["run_key"]
        self.mask_fn = mask_fn or rembg_mask_fn(self.cfg.mask_model)

    def __call__(self, image: Image.Image) -> tuple[Image.Image, dict]:
        """The image as the model's transform expects it, and the mask statistics."""
        out, info = preprocess_image(image, self.mask_fn, self.cfg)
        buffer = io.BytesIO()
        out.save(buffer, format="JPEG", quality=JPEG_QUALITY)
        buffer.seek(0)
        with Image.open(buffer) as saved:
            return saved.convert("RGB"), info
