"""Grad-CAM grid for the proposed model and ConvNeXt-T on the same test images (inference only).

The images follow a fixed rule, so none is chosen by eye: for every species the reference run
(the proposed model) gets wrong at least once, its first wrong test image in path order and two
correct ones drawn with a fixed seed. Both models are shown on those images, each with the map
of the class it predicts. Maps are scaled per image, so brightness is not comparable between
images. Added after seeing test results.

    python -m ml.tools.gradcam
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from ayurleaf.data import build_transforms  # noqa: E402
from ayurleaf.preprocess import letterbox  # noqa: E402
from ml.tools.infer_time import from_run  # noqa: E402

COLOURMAP = "inferno"


def pick_examples(y: np.ndarray, pred: np.ndarray, paths: np.ndarray, n_correct: int = 2,
                  seed: int = 42) -> list[dict]:
    """For each class with an error: `n_correct` random correct images, then the first wrong one.

    Returns dicts `{label, kind, index}`; classes in label order, correct images in path order.
    """
    order = np.argsort(paths, kind="stable")
    rng = np.random.default_rng(seed)
    out = []
    for label in sorted({int(v) for v in y[y != pred]}):
        of_class = order[y[order] == label]
        right, wrong = of_class[pred[of_class] == label], of_class[pred[of_class] != label]
        chosen = sorted(rng.choice(len(right), size=min(n_correct, len(right)), replace=False))
        out += [{"label": label, "kind": "correct", "index": int(right[i])} for i in chosen]
        out.append({"label": label, "kind": "wrong", "index": int(wrong[0])})
    return out


def grad_cam(model: torch.nn.Module, x: torch.Tensor,
             layer: torch.nn.Module) -> tuple[np.ndarray, int, float]:
    """(map in [0, 1] at the size of `x`, predicted class, its softmax) for one image.

    Standard Grad-CAM on `layer`: its feature maps weighted by the mean gradient of the
    predicted class's logit, negative values cut off.
    """
    kept = {}

    def save(_module, _inputs, output) -> None:
        output.retain_grad()
        kept["maps"] = output

    handle = layer.register_forward_hook(save)
    try:
        model.eval()
        logits = model(x.requires_grad_(True))["logits"][0]
        pred = int(logits.argmax())
        model.zero_grad(set_to_none=True)
        logits[pred].backward()
    finally:
        handle.remove()
    maps = kept["maps"]
    weights = maps.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * maps).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear",
                                          align_corners=False)[0, 0].detach()
    peak = float(cam.max())
    cam = cam / peak if peak > 0 else cam
    return cam.cpu().numpy(), pred, float(logits.detach().softmax(0)[pred])


def overlay(image: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """The map on the image: the stronger the map, the more of its colour."""
    colour = plt.get_cmap(COLOURMAP)(cam)[..., :3]
    weight = (0.25 + 0.5 * cam)[..., None]
    return np.clip((1 - weight) * image / 255.0 + weight * colour, 0, 1)


def load_model(run: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """The trained model of a run and its checkpoint."""
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = from_run(run)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def plot_grid(examples: list[dict], rows: list[str], path: Path) -> None:
    """Columns = images (grouped by species), rows = input and one overlay per model."""
    n = len(examples)
    per_species = max(1, sum(e["label"] == examples[0]["label"] for e in examples))
    fig, axes = plt.subplots(len(rows) + 1, n, figsize=(1.9 * n, 2.3 * (len(rows) + 1)),
                             squeeze=False)
    for col, e in enumerate(examples):
        axes[0, col].imshow(e["image"])
        axes[0, col].set_title(f"$\\it{{{e['species'].replace(' ', '~')}}}$\n"
                               f"{e['kind']} ({rows[0]})", fontsize=8)
        for row, name in enumerate(rows, 1):
            out = e["outputs"][name]
            axes[row, col].imshow(overlay(e["image"], out["cam"]))
            mark = "correct" if out["pred"] == e["species"] else "WRONG"
            axes[row, col].set_title(f"{mark}, p = {out['prob']:.2f}\n"
                                     f"$\\it{{{out['pred'].replace(' ', '~')}}}$", fontsize=7)
    for row, name in enumerate(("Input", *rows)):
        axes[row, 0].set_ylabel(name, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(w_pad=0.3, h_pad=1.8, rect=(0, 0.04, 1, 1))
    for start in range(per_species, n, per_species):      # a line between species
        x = (axes[0, start - 1].get_position().x1 + axes[0, start].get_position().x0) / 2
        fig.add_artist(plt.Line2D([x, x], [0.05, 0.99], color="#999999", linewidth=0.8))
    bar = fig.colorbar(ScalarMappable(Normalize(0, 1), COLOURMAP),
                       cax=fig.add_axes((0.35, 0.02, 0.3, 0.012)), orientation="horizontal")
    bar.set_label("Grad-CAM weight, scaled per image", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, default=Path("runs/final/proto_aug_s1"))
    ap.add_argument("--other", type=Path, default=Path("runs/baselines/convnext_t_aug_s1"))
    ap.add_argument("--names", nargs=2, default=["AyurLeaf-ProtoNet", "ConvNeXt-T"])
    ap.add_argument("--out", type=Path,
                    default=Path("reports/figures/phase3/proto_aug_s1/gradcam_grid.png"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    with np.load(a.run / "test_predictions.npz") as z:
        y, pred, paths = z["y"], z["pred"], z["path"]
    class_names = json.loads((a.run / "class_names.json").read_text(encoding="utf-8"))
    picked = pick_examples(y, pred, paths, seed=a.seed)
    if not picked:
        raise SystemExit(f"{a.run} has no wrong test image; there is nothing to show")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    examples, table = [], []
    for e in picked:
        with Image.open(paths[e["index"]]) as im:
            photo = ImageOps.exif_transpose(im).convert("RGB")
        examples.append({**e, "species": class_names[e["label"]], "photo": photo, "outputs": {}})
    for name, run in zip(a.names, (a.run, a.other), strict=True):
        model, ckpt = load_model(run, device)
        if list(ckpt["class_names"]) != class_names:
            raise ValueError(f"{run}: class order differs from {a.run}")
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        size, fill = cfg["img_size"], tuple(cfg["pad_fill"])
        transform = build_transforms(size, ckpt["mean"], ckpt["std"], fill)
        with np.load(run / "test_predictions.npz") as z:
            stored = dict(zip(z["path"].tolist(), z["pred"].tolist(), strict=True))
        for e in examples:
            x = transform(e["photo"]).unsqueeze(0).to(device)
            cam, got, prob = grad_cam(model, x, model.backbone.stages[-1])
            if got != stored[str(paths[e["index"]])]:
                raise ValueError(f"{run}: prediction differs from the stored one for "
                                 f"{paths[e['index']]}")
            e["image"] = np.asarray(letterbox(e["photo"], size, fill))
            e["outputs"][name] = {"cam": cam, "pred": class_names[got], "prob": prob}
            table.append({"model": name, "run": run.as_posix(), "path": str(paths[e["index"]]),
                          "species": e["species"], "shown as": e["kind"],
                          "predicted": class_names[got], "probability": round(prob, 4)})
    plot_grid(examples, a.names, a.out)
    pd.DataFrame(table).to_csv(a.out.with_suffix(".csv"), index=False, lineterminator="\n")
    print(f"{len(examples)} images -> {a.out}")


if __name__ == "__main__":
    main()
