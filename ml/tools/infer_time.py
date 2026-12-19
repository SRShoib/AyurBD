"""Model forward time per image (batch 1, GPU, AMP) for every model of the comparison table.

Only the forward pass is timed, on a random input: image loading and preprocessing are left out.
Weights do not change the time, so the models are built from each run's `config.json` without
loading pretrained weights. Writes `runs/benchmark/inference/results.json`.

    python -m ml.tools.infer_time
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ayurleaf.config import Config
from ayurleaf.train import build_model, load_text_prototypes
from ml.tools.make_tables import PROPOSED, model_name

WARMUP, STEPS = 30, 300


def median_ms(model: torch.nn.Module, img_size: int, device: str = "cuda") -> float:
    """Median wall-clock milliseconds of one forward pass on one image."""
    x = torch.randn(1, 3, img_size, img_size, device=device)
    model = model.to(device).eval()
    times = []
    with torch.no_grad(), torch.autocast(device_type=device, enabled=device == "cuda"):
        for i in range(WARMUP + STEPS):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            if i >= WARMUP:
                times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def from_run(run: Path) -> torch.nn.Module:
    """The model of a finished ProtoNet or linear-head run, with untrained weights."""
    values = json.loads((run / "config.json").read_text(encoding="utf-8"))
    values.update(pretrained=False, pad_fill=tuple(values["pad_fill"]))
    cfg = Config(**values)
    names = json.loads((run / "class_names.json").read_text(encoding="utf-8"))
    text = (load_text_prototypes(cfg.prototypes, names)
            if cfg.arch == "protonet" and cfg.use_text_prototypes else None)
    return build_model(cfg, len(names), 4 if cfg.arch == "protonet" else 1, text)


class _BioClip(torch.nn.Module):
    """BioCLIP image encoder and a linear head: what the probe runs at inference."""

    def __init__(self, cache_dir: str) -> None:
        super().__init__()
        import open_clip

        from ml.tools.bioclip import MODEL
        self.clip = open_clip.create_model_and_transforms(MODEL, cache_dir=cache_dir)[0]
        self.head = torch.nn.Linear(512, 30)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.clip.encode_image(x).float())


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--proposed-run", type=Path, default=Path("runs/final/proto_aug_s1"))
    ap.add_argument("--baselines", type=Path, default=Path("runs/baselines"))
    ap.add_argument("--cache-dir", default="model_cache/hf/hub")
    ap.add_argument("--out", type=Path, default=Path("runs/benchmark/inference/results.json"))
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs the GPU: CPU times would not be comparable")

    ms = {PROPOSED: median_ms(from_run(a.proposed_run), 224)}
    for results in sorted(a.baselines.glob("*/results.json")):
        meta = json.loads(results.read_text(encoding="utf-8"))["meta"]
        ms[model_name(meta)] = median_ms(from_run(results.parent), meta["img_size"])
    clip = median_ms(_BioClip(a.cache_dir), 224)
    ms["BioCLIP zero-shot"] = ms["BioCLIP linear probe"] = clip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(
        {"gpu": torch.cuda.get_device_name(0), "batch_size": 1, "amp": True,
         "warmup": WARMUP, "steps": STEPS, "ms_per_image": ms}, indent=2), encoding="utf-8")
    for name, value in ms.items():
        print(f"{name:24s} {value:6.1f} ms")


if __name__ == "__main__":
    main()
