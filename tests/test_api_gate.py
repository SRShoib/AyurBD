"""The leaf gate's rule and frozen cut-off, and the order of the identification steps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app.plant import gate as G
from backend.app.plant.flow import MESSAGES, PlantService, message

CONFIG = Path("backend/app/plant/gate.yaml")
PHOTO = Image.new("RGB", (64, 64), (20, 120, 20))


def head(tmp_path, coef=None) -> Path:
    """A gate folder with a head file and a gate.yaml that points to it."""
    folder = tmp_path / "gate"
    folder.mkdir()
    G.Head(G.CLASSES, np.array(coef if coef is not None else np.eye(4, 3)), np.zeros(4)).save(
        folder / "gate_head.npz")
    (folder / "gate.yaml").write_text("model: some-model\nhead: gate_head.npz\n",
                                      encoding="utf-8")
    return folder / "gate.yaml"


def test_the_shipped_config_names_a_head_and_four_classes():
    text = CONFIG.read_text(encoding="utf-8")
    assert "head: gate_head.npz" in text and "prompts" not in text.replace("Zero-shot prompts", "")
    assert G.CLASSES == ("leaf", "whole_plant", "medical", "other")


def test_the_rule_sends_a_leaf_on_and_names_the_best_other_class():
    def scores(leaf, whole, medical, other):
        return {"leaf": leaf, "whole_plant": whole, "medical": medical, "other": other}

    assert G.decide(scores(0.6, 0.2, 0.1, 0.1), 0.5) == "leaf"
    assert G.decide(scores(0.3, 0.5, 0.1, 0.1), 0.5) == "whole_plant"
    assert G.decide(scores(0.3, 0.1, 0.5, 0.1), 0.5) == "medical"
    assert G.decide(scores(0.3, 0.1, 0.1, 0.5), 0.5) == "not_leaf"
    # a medical image the head believes is mostly a leaf-like picture still needs the cut-off
    assert G.decide(scores(0.49, 0.0, 0.51, 0.0), 0.5) == "medical"


def test_the_head_gives_probabilities_and_a_matrix_gives_arrays(tmp_path):
    h = G.Head.load(G.GateConfig.load(head(tmp_path)).head_path)
    p = h.probabilities(np.array([5.0, 0.0, 0.0]))
    assert sum(p.values()) == pytest.approx(1.0) and max(p, key=p.get) == "leaf"
    many = h.probabilities(np.array([[5.0, 0, 0], [0, 5.0, 0]]))
    assert many["whole_plant"][1] > 0.9 and many["whole_plant"][0] < 0.05


def test_a_head_with_other_classes_is_refused(tmp_path):
    path = tmp_path / "h.npz"
    np.savez(path, classes=np.array(["a", "b", "c", "d"]), coef=np.zeros((4, 3)),
             intercept=np.zeros(4))
    with pytest.raises(ValueError, match="classes"):
        G.Head.load(path)


def test_the_cutoff_must_be_frozen_for_this_head(tmp_path):
    copy = head(tmp_path)
    config = G.GateConfig.load(copy)
    with pytest.raises(G.NotFrozenError):
        G.load_cutoff(copy, config)
    frozen = G.frozen_path(copy)
    frozen.write_text(json.dumps({"gate_sha256": "old", "t_leaf": 0.2}), encoding="utf-8")
    with pytest.raises(G.NotFrozenError):
        G.load_cutoff(copy, config)
    frozen.write_text(json.dumps({"gate_sha256": config.sha256(), "t_leaf": 0.2}),
                      encoding="utf-8")
    assert G.load_cutoff(copy, config) == 0.2
    G.Head(G.CLASSES, np.ones((4, 3)), np.zeros(4)).save(copy.with_name("gate_head.npz"))
    with pytest.raises(G.NotFrozenError):  # a new head makes the frozen cut-off invalid
        G.load_cutoff(copy, G.GateConfig.load(copy))


def test_the_gate_scores_a_photo_with_its_encoder_and_head(tmp_path):
    h = G.Head.load(G.GateConfig.load(head(tmp_path)).head_path)
    gate = G.LeafGate(lambda image: np.array([0.0, 0.0, 5.0]), h, t_leaf=0.5)
    assert gate(PHOTO).decision == "medical"
    assert set(gate(PHOTO).scores) == set(G.CLASSES)


class Steps:
    """A fake gate, preprocessor and model that record the order they are called in."""

    class_names = [f"S{i}" for i in range(30)]

    def __init__(self, decision="leaf", reason="", known=True):
        self.decision, self.reason, self.known, self.calls = decision, reason, known, []

    def gate(self, image):
        self.calls.append("gate")
        return G.GateResult(self.decision, {"leaf": 0.9, "other": 0.1})

    def preprocess(self, image):
        self.calls.append("preprocess")
        return image, {"status": "fallback" if self.reason else "ok", "reason": self.reason}

    def predict(self, image, top_k=3):
        self.calls.append("model")
        return {"known": self.known, "species": "S0" if self.known else None}

    def service(self) -> PlantService:
        return PlantService(self.gate, self.preprocess, self)


@pytest.mark.parametrize(("kwargs", "status", "calls"), [
    ({"decision": "whole_plant"}, "close_photo", ["gate"]),
    ({"decision": "not_leaf"}, "not_leaf", ["gate"]),
    ({"decision": "medical"}, "medical_image", ["gate"]),
    ({"reason": "coverage_low"}, "leaf_unclear", ["gate", "preprocess"]),
    ({"reason": "coverage_high"}, "leaf_unclear", ["gate", "preprocess"]),
    ({"reason": "all_borders"}, "leaf_unclear", ["gate", "preprocess"]),
    ({"reason": "green_lost"}, "identified", ["gate", "preprocess", "model"]),
    ({"known": False}, "unknown_plant", ["gate", "preprocess", "model"]),
    ({}, "identified", ["gate", "preprocess", "model"]),
])
def test_the_first_step_that_stops_a_photo_decides(kwargs, status, calls):
    steps = Steps(**kwargs)
    outcome = steps.service().identify(PHOTO)
    assert outcome.status == status and steps.calls == calls


def test_messages_name_the_class_count_in_both_languages():
    assert "30 medicinal plants" in message("unknown_plant", "en", 30)
    assert "৩০টি" in message("unknown_plant", "bn", 30)
    assert message("identified", "en", 30) is None
    assert set(MESSAGES) == {"close_photo", "not_leaf", "unknown_plant", "leaf_unclear",
                             "medical_image"}


def test_the_medical_reply_is_the_researchers_wording():
    assert message("medical_image", "en", 30) == (
        "This app only identifies plant leaves; it cannot read X-rays or medical images. "
        "For a medical problem, please see a doctor.")
    assert message("medical_image", "bn", 30).startswith("এই অ্যাপ শুধু গাছের পাতা চিনতে পারে;")
