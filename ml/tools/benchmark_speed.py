"""Time the proposed model at each input size (Phase 3.5), to plan tuning and the final runs.

Real `raw` train images, the training loop's own model, loss, AMP and loader settings. The first
iterations are not counted. No metric is computed and only train images are read.

    python -m ml.tools.benchmark_speed --sizes 224 384
    python -m ml.tools.benchmark_speed --models all --variant aug --sizes 224 --batch-sizes 32
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import cycle
from pathlib import Path

import torch
from timm.data import resolve_data_config
from torch.utils.data import DataLoader

from ayurleaf.config import Config
from ayurleaf.data import LeafDataset, balanced_sampler, build_transforms
from ayurleaf.model import compute_loss
from ayurleaf.train import build_model, get_splits, seed_everything
from ml.tools.baselines import BASELINES


def measure(cfg: Config, warmup: int = 10, steps: int = 50, eval_batches: int = 20) -> dict:
    """Seconds per training step, inference images per second and peak GPU memory for `cfg`."""
    seed_everything(cfg.seed)
    device = torch.device("cuda")
    train = get_splits(cfg, evaluate_test=False)["train"]
    classes = {c: i for i, c in enumerate(sorted(train["species"].unique()))}
    sources = {s: i for i, s in enumerate(sorted(train["source"].unique()))}
    model = build_model(cfg, len(classes), len(sources), None).to(device)
    data_cfg = resolve_data_config({}, model=model.backbone)
    tf = build_transforms(cfg.img_size, data_cfg["mean"], data_cfg["std"], cfg.pad_fill)
    ds = LeafDataset(train, classes, sources, tf)
    loader = DataLoader(ds, batch_size=cfg.batch_size, sampler=balanced_sampler(ds.labels),
                        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
                        persistent_workers=cfg.num_workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    batches = cycle(loader)
    model.train()
    start = 0.0
    for i in range(warmup + steps):
        if i == warmup:
            torch.cuda.synchronize()
            start = time.time()
        x, y, s = next(batches)
        x, y, s = x.to(device, non_blocking=True), y.to(device), s.to(device)
        with torch.autocast(device_type="cuda"):
            loss, _ = compute_loss(model, model(x, grl_lambda=0.5), y, s, cfg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    per_step = (time.time() - start) / steps
    peak = torch.cuda.max_memory_reserved() / 2**30
    model.eval()
    x = next(batches)[0].to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda"):
        model(x)
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(eval_batches):
            model(x)
        torch.cuda.synchronize()
    return {"img_size": cfg.img_size, "batch_size": cfg.batch_size,
            "seconds_per_step": per_step, "train_images_per_s": cfg.batch_size / per_step,
            "eval_images_per_s": eval_batches * cfg.batch_size / (time.time() - start),
            "peak_vram_gb": peak}


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[224, 384])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 48])
    ap.add_argument("--models", nargs="*", default=[],
                    help="baseline names or 'all'; empty = the proposed model")
    ap.add_argument("--variant", default="raw")
    ap.add_argument("--out", default="runs/benchmark/speed.json")
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the speed benchmark needs the GPU")
    rows = []
    names = sorted(BASELINES) if a.models == ["all"] else a.models
    for model in names or ["proposed"]:
        for size in a.sizes:
            for batch in a.batch_sizes:
                cfg = Config(variant=a.variant, img_size=size, batch_size=batch,
                             use_text_prototypes=False, seed=1)
                if model != "proposed":
                    cfg.arch, cfg.backbone, cfg.use_domain = "linear", BASELINES[model][0], False
                    cfg.pretrained = False          # same speed, and nothing is downloaded
                row = {"model": model}
                try:
                    row.update(measure(cfg))
                except torch.cuda.OutOfMemoryError:
                    row.update(img_size=size, batch_size=batch, out_of_memory=True)
                rows.append(row)
                torch.cuda.empty_cache()
                print(row, flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "rows": rows}, indent=2),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
