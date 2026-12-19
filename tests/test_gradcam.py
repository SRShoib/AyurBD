"""Grad-CAM: the fixed image-picking rule and the map itself."""
import numpy as np
import torch

from ml.tools.gradcam import grad_cam, overlay, pick_examples


def test_pick_examples_takes_first_wrong_by_path_and_correct_by_seed():
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    pred = np.array([0, 1, 0, 1, 1, 1, 1])          # class 0 has two errors, class 1 none
    paths = np.array(["d", "c", "a", "b", "e", "f", "g"])
    picked = pick_examples(y, pred, paths)
    assert picked == pick_examples(y, pred, paths)
    assert [e["kind"] for e in picked] == ["correct", "correct", "wrong"]
    assert {e["label"] for e in picked} == {0}
    assert {e["index"] for e in picked[:2]} == {0, 2}
    assert picked[2]["index"] == 3                  # path "b" comes before "c"


def test_pick_examples_without_errors_is_empty():
    y = np.array([0, 1])
    assert pick_examples(y, y.copy(), np.array(["a", "b"])) == []


class _Tiny(torch.nn.Module):
    """Class 1 responds to brightness; the map must sit where the image is bright."""

    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Identity()

    def forward(self, x):
        pooled = self.body(x).mean(dim=(2, 3)).sum(dim=1)
        return {"logits": torch.stack([-pooled, pooled], dim=1)}


def test_grad_cam_highlights_the_region_that_drives_the_predicted_class():
    x = torch.zeros(1, 3, 8, 8)
    x[..., :4, :4] = 1.0
    model = _Tiny()
    cam, pred, prob = grad_cam(model, x, model.body)
    assert pred == 1 and 0.5 < prob <= 1.0
    assert cam.shape == (8, 8)
    assert cam.max() == 1.0 and cam[0, 0] == 1.0 and cam[7, 7] == 0.0
    assert not model.body._forward_hooks


def test_overlay_keeps_the_image_range():
    image = np.full((4, 4, 3), 200, dtype=np.uint8)
    out = overlay(image, np.linspace(0, 1, 16).reshape(4, 4))
    assert out.shape == (4, 4, 3) and out.min() >= 0 and out.max() <= 1
