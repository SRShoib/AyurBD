"""The served model's open-set score and the serving preprocessing."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ayurleaf.inference import PlantIdentifier
from ayurleaf.preprocess import PreprocessConfig, preprocess_image
from backend.app.plant import preprocessing as P
from ml.tools.preprocess_images import JPEG_QUALITY
from ml.tools.serve_check import compare

CONFIG = Path("ml/configs/preprocess.yaml")


def fixed_identifier(probs, threshold=0.9) -> PlantIdentifier:
    identifier = PlantIdentifier.__new__(PlantIdentifier)
    identifier.class_names = ["A a", "B b", "C c", "D d"]
    identifier.threshold = threshold
    identifier.scores = lambda image: (np.array(probs, dtype=np.float32),
                                       np.array([0.1, 0.9, 0.2, 0.3], dtype=np.float32))
    return identifier


def test_the_species_is_the_most_probable_one_not_the_most_similar():
    out = fixed_identifier([0.95, 0.03, 0.01, 0.01]).predict(Image.new("RGB", (8, 8)))
    assert out["known"] and out["species"] == "A a" and out["score_type"] == "max_softmax"
    assert [t["species"] for t in out["top_k"]] == ["A a", "B b", "C c"]
    unsure = fixed_identifier([0.6, 0.3, 0.05, 0.05]).predict(Image.new("RGB", (8, 8)))
    assert not unsure["known"] and unsure["species"] is None and len(unsure["top_k"]) == 3


@pytest.mark.parametrize(("openset", "why"), [
    ({"score": "max_cosine", "seed": 1, "best_epoch": 3, "threshold": 0.5}, "not for"),
    ({"score": "max_softmax", "seed": 2, "best_epoch": 3, "threshold": 0.5}, "another"),
    ({"score": "max_softmax", "seed": 1, "best_epoch": 4, "threshold": 0.5}, "another"),
])
def test_an_open_set_file_of_another_score_or_run_is_refused(tmp_path, openset, why):
    torch.save({"config": {"seed": 1, "variant": "aug"}, "class_names": ["A"], "best_epoch": 3},
               tmp_path / "best.pt")
    (tmp_path / "openset_softmax.json").write_text(json.dumps(openset), encoding="utf-8")
    with pytest.raises(ValueError, match=why):
        PlantIdentifier(tmp_path / "best.pt", "cpu")


def meta_file(tmp_path, **change) -> Path:
    cfg = PreprocessConfig.from_yaml(CONFIG)
    meta = {"cfg_sha": cfg.sha256(), "mask_weights_sha256": "w", "libraries": {"numpy": "1"},
            "run_key": "key1", **change}
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    return path


def leaf_mask(img: Image.Image) -> np.ndarray:
    mask = np.zeros((img.height, img.width), dtype=np.uint8)
    mask[img.height // 4: -img.height // 4, img.width // 4: -img.width // 4] = 255
    return mask


def test_the_serving_image_is_the_shared_pipeline_plus_the_jpeg_save(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "weights_sha256", lambda model: "w")
    monkeypatch.setattr(P, "library_versions", lambda: {"numpy": "1"})
    pre = P.Preprocessor(CONFIG, meta_file(tmp_path), mask_fn=leaf_mask)
    photo = Image.fromarray(np.random.default_rng(0).integers(0, 255, (120, 90, 3), np.uint8))
    out, info = pre(photo)
    assert pre.run_key == "key1" and info["status"] in {"ok", "fallback"}
    direct, _ = preprocess_image(photo, leaf_mask, pre.cfg)
    buffer = io.BytesIO()
    direct.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    assert np.array_equal(np.asarray(out), np.asarray(Image.open(buffer).convert("RGB")))


@pytest.mark.parametrize("change", [{"cfg_sha": "other"}, {"mask_weights_sha256": "other"},
                                    {"libraries": {"numpy": "2"}}])
def test_a_different_preprocessing_setup_refuses_to_start(tmp_path, monkeypatch, change):
    monkeypatch.setattr(P, "weights_sha256", lambda model: "w")
    monkeypatch.setattr(P, "library_versions", lambda: {"numpy": "1"})
    with pytest.raises(P.PreprocessMismatch):
        P.Preprocessor(CONFIG, meta_file(tmp_path, **change), mask_fn=leaf_mask)
    allowed = P.Preprocessor(CONFIG, meta_file(tmp_path, **change), mask_fn=leaf_mask,
                             allow_mismatch=True)
    assert allowed.mismatches


def test_the_serve_check_counts_differences():
    saved = np.array([[0.9, 0.1], [0.4, 0.6]])
    probs = np.array([[0.9, 0.1], [0.7, 0.3]])
    out = compare(probs, saved, 0.65, np.array([0, 3]))
    assert out["same_top1"] == 1 and out["same_known_decision"] == 1
    assert out["images_over_tolerance"] == 1 and out["images_with_identical_pixels"] == 1
