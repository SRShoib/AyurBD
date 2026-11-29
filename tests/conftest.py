"""Shared fixtures: a tiny synthetic image-dataset tree for the manifest and report tools."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

LABEL_MAP_HEADER = "source,raw_label,scientific_name,role,notes\n"
LABEL_MAP_ROWS = [
    "DsA,Leaf One,Species one,class,",
    "DsA,Leaf Two,Species two,class,",
    "DsB,One,Species one,class,",  # DsB/Train/One and DsB/Test/One pool into this label
    "DsB,Odd,Genus sp.,unknown_test,open-set only",
]


def smooth_image(seed: int, size: int = 160) -> Image.Image:
    """A smooth random RGB image; its phash is stable under resizing and re-encoding."""
    rng = np.random.default_rng(seed)
    small = (rng.random((6, 6, 3)) * 255).astype(np.uint8)
    return Image.fromarray(small).resize((size, size), Image.BILINEAR)


def save(img: Image.Image, path: Path, **kw) -> None:
    """Save an image, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, **kw)


def write_config(root: Path, merge_across_species: bool = False) -> Path:
    """Write datasets.yaml for the synthetic tree and return its path."""
    cfg = {
        "extensions": [".jpg", ".jpeg", ".png"],
        "label_map": "data/label_map.csv",
        "phash": {"hash_size": 8, "max_distance": 6,
                  "merge_across_species": merge_across_species},
        "outputs": {
            "manifest": "data/processed/manifest.csv",
            "phash_cache": "data/processed/phash.csv",
            "duplicates": "data/processed/duplicates.csv",
            "skipped": "data/processed/skipped.csv",
            "report_dir": "data/processed/report",
        },
        "datasets": [
            {"name": "DsA", "root": "data/raw/DsA", "label_rule": "parent_dir",
             "expected_count": 7},
            {"name": "DsB", "root": "data/raw/DsB", "label_rule": "parent_dir",
             "expected_count": 4},
        ],
    }
    path = root / "datasets.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    """Two tiny datasets.

    Near-duplicates: a1 ~ a1_small (same species, same source), a2 ~ c1 (same species,
    across sources), a3 ~ b3 (different species: listed, merged only if allowed).
    Also one truncated JPEG and one non-image file.
    """
    raw = tmp_path / "data" / "raw"
    save(smooth_image(1), raw / "DsA/Leaf One/a1.jpg", quality=95)
    save(smooth_image(1).resize((140, 140)), raw / "DsA/Leaf One/a1_small.jpg", quality=70)
    save(smooth_image(2), raw / "DsA/Leaf One/a2.jpg", quality=95)
    save(smooth_image(3), raw / "DsA/Leaf One/a3.jpg", quality=95)
    save(smooth_image(4), raw / "DsA/Leaf Two/b1.jpg", quality=95)
    save(smooth_image(5), raw / "DsA/Leaf Two/b2.png")
    save(smooth_image(3), raw / "DsA/Leaf Two/b3.jpg", quality=85)
    save(smooth_image(2), raw / "DsB/Train/One/c1.JPG", quality=80)
    save(smooth_image(6), raw / "DsB/Test/One/c2.jpg", quality=95)
    save(smooth_image(7), raw / "DsB/Train/Odd/u1.jpg", quality=95)
    good = raw / "DsB/Test/One/c2.jpg"
    (raw / "DsB/Test/One/broken.jpg").write_bytes(good.read_bytes()[:300])
    (raw / "DsB/notes.txt").write_text("not an image")

    (tmp_path / "data" / "label_map.csv").write_text(
        LABEL_MAP_HEADER + "\n".join(LABEL_MAP_ROWS) + "\n", encoding="utf-8"
    )
    write_config(tmp_path)
    return tmp_path
