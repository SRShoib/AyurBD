"""What the species model does with the development images the gate would let through.

The gate, the preprocessing with its coverage check and the species model with the open-set
threshold are separate steps (`backend.app.plant.flow`). The gate head changes from attempt to
attempt, the other two do not, so their answer for every development image is computed once and
cached in `runs/gate_calibrate/species_dev.npz`: whether the preprocessing stopped it (the leaf
is not clearly visible) and the model's top max-softmax probability.

    python -m ml.tools.gate_species        # fill the cache for every reviewed development image

Only development images are read; test images are never touched."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from backend.app.plant.preprocessing import COVERAGE_REASONS
from backend.app.settings import load_settings
from ml.tools.gate_images import read_manifest

CACHE = Path("runs/gate_calibrate/species_dev.npz")


def development_paths() -> list[str]:
    """Paths (as in the feature cache) of the reviewed development images that were not dropped."""
    from ml.tools.gate_probe import ROOT

    return [(ROOT / r["file"]).as_posix() for r in read_manifest().values()
            if r["split"] == "dev" and r["reviewed"] == "yes" and r["set"] != "drop"]


def _identify(paths: Sequence[str]) -> dict[str, tuple[bool, float]]:
    """(stopped by the coverage check, max softmax) of each image, by the app's own path."""
    from ayurleaf.inference import PlantIdentifier
    from backend.app.plant.preprocessing import Preprocessor

    s = load_settings()
    pre = Preprocessor(s.preprocess_config, s.preprocess_meta)  # as the test run: never a mismatch
    model = PlantIdentifier(s.checkpoint_dir / "best.pt", s.device,
                            s.checkpoint_dir / s.openset_file)
    out: dict[str, tuple[bool, float]] = {}
    for n, path in enumerate(paths, 1):
        with Image.open(path) as image:
            image.load()
            prepared, info = pre(image)
        unclear = info.get("status") == "fallback" and info.get("reason") in COVERAGE_REASONS
        probs, _ = model.scores(prepared)
        out[path] = (bool(unclear), float(probs.max()))
        if n % 50 == 0:
            print(f"{n}/{len(paths)}", flush=True)
    return out


def cache_key() -> str:
    """Identifies the model and the preprocessing the cached answers came from."""
    s = load_settings()
    meta = json.loads(s.preprocess_meta.read_text(encoding="utf-8"))
    h = hashlib.sha256((s.checkpoint_dir / "best.pt").read_bytes())
    h.update(str(meta["run_key"]).encode("utf-8"))
    return h.hexdigest()[:16]


def species_outcomes(paths: Sequence[str], cache: Path = CACHE) -> dict[str, tuple[bool, float]]:
    """The cached answers for `paths`; images not yet in the cache are run and added to it. A cache
    made with another checkpoint or preprocessing run is not used."""
    known: dict[str, tuple[bool, float]] = {}
    key = cache_key()
    if cache.exists():
        z = np.load(cache)
        if "key" in z.files and str(z["key"]) == key:
            known = {p: (bool(u), float(m)) for p, u, m in zip(
                z["path"], z["unclear"], z["prob"], strict=True)}
    if missing := [p for p in paths if p not in known]:
        known |= _identify(missing)
        cache.parent.mkdir(parents=True, exist_ok=True)
        keys = list(known)
        np.savez(cache, key=key, path=keys, unclear=[known[k][0] for k in keys],
                 prob=[known[k][1] for k in keys])
    return {p: known[p] for p in paths}


def threshold() -> float:
    """The open-set threshold the app serves."""
    s = load_settings()
    return float(json.loads((s.checkpoint_dir / s.openset_file).read_text(encoding="utf-8"))
                 ["threshold"])


if __name__ == "__main__":
    got = species_outcomes(development_paths())
    print(f"{len(got)} development images in {CACHE}")
