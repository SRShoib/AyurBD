"""Train AyurLeaf-ProtoNet and evaluate closed-set + open-set performance.

Examples
  # Standard grouped split
  python -m ayurleaf.train --manifest data/processed/manifest.csv --out-dir runs/full

  # Leave-one-dataset-out (unseen BD7Species at test time)
  python -m ayurleaf.train --holdout-source BD7Species --out-dir runs/lodo_bd7

  # Open-set: hold out two species completely
  python -m ayurleaf.train --unknown-species "Mikania micrantha" "Andrographis paniculata"

  # Ablations
  python -m ayurleaf.train --no-text-prototypes --out-dir runs/abl_no_text
  python -m ayurleaf.train --no-domain --out-dir runs/abl_no_domain
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from timm.data import resolve_data_config
from torch.utils.data import DataLoader

from .config import Config
from .data import LeafDataset, balanced_sampler, build_transforms, load_manifest, make_splits
from .metrics import closed_set, collect, open_set, pick_threshold
from .model import AyurLeafProtoNet, compute_loss, grl_schedule


def parse_args() -> Config:
    d = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=d.manifest)
    ap.add_argument("--prototypes", default=d.prototypes)
    ap.add_argument("--out-dir", default=d.out_dir)
    ap.add_argument("--holdout-source", default=None)
    ap.add_argument("--unknown-species", nargs="*", default=[])
    ap.add_argument("--backbone", default=d.backbone)
    ap.add_argument("--img-size", type=int, default=d.img_size)
    ap.add_argument("--embed-dim", type=int, default=d.embed_dim)
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--lr-backbone", type=float, default=d.lr_backbone)
    ap.add_argument("--lr-head", type=float, default=d.lr_head)
    ap.add_argument("--lambda-domain", type=float, default=d.lambda_domain)
    ap.add_argument("--lambda-offset", type=float, default=d.lambda_offset)
    ap.add_argument("--patience", type=int, default=d.patience)
    ap.add_argument("--num-workers", type=int, default=d.num_workers)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--no-text-prototypes", action="store_true")
    ap.add_argument("--no-domain", action="store_true")
    ap.add_argument("--no-balanced-sampling", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args()
    return Config(
        manifest=a.manifest, prototypes=a.prototypes, out_dir=a.out_dir,
        holdout_source=a.holdout_source, unknown_species=a.unknown_species,
        backbone=a.backbone, img_size=a.img_size, embed_dim=a.embed_dim,
        epochs=a.epochs, batch_size=a.batch_size, lr_backbone=a.lr_backbone,
        lr_head=a.lr_head, lambda_domain=a.lambda_domain, lambda_offset=a.lambda_offset,
        patience=a.patience, num_workers=a.num_workers, seed=a.seed,
        use_text_prototypes=not a.no_text_prototypes, use_domain=not a.no_domain,
        balanced_sampling=not a.no_balanced_sampling, amp=not a.no_amp,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_text_prototypes(path: str, class_names: list[str]) -> torch.Tensor:
    blob = torch.load(path, map_location="cpu")
    index = {name: i for i, name in enumerate(blob["species"])}
    missing = [c for c in class_names if c not in index]
    if missing:
        raise ValueError(f"No text description for {len(missing)} classes: {missing}")
    return blob["embeddings"][[index[c] for c in class_names]]


def make_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Data -------------------------------------------------------------
    splits = make_splits(load_manifest(cfg.manifest), cfg)
    class_names = sorted(splits["train"]["species"].unique())
    source_names = sorted(splits["train"]["source"].unique())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    source_to_idx = {s: i for i, s in enumerate(source_names)}
    for k, v in splits.items():
        print(f"{k:>8}: {len(v):6d} images")
        v.to_csv(out_dir / f"split_{k}.csv", index=False)

    text_emb = load_text_prototypes(cfg.prototypes, class_names) if cfg.use_text_prototypes else None
    use_domain = cfg.use_domain and len(source_names) > 1

    model = AyurLeafProtoNet(
        cfg.backbone, len(class_names), len(source_names) if use_domain else 1,
        cfg.embed_dim, text_emb, cfg.pretrained,
    ).to(device)

    data_cfg = resolve_data_config({}, model=model.backbone)
    train_tf, eval_tf = build_transforms(cfg.img_size, data_cfg["mean"], data_cfg["std"])
    ds = {
        "train": LeafDataset(splits["train"], class_to_idx, source_to_idx, train_tf),
        "val": LeafDataset(splits["val"], class_to_idx, source_to_idx, eval_tf),
        "test": LeafDataset(splits["test"], class_to_idx, source_to_idx, eval_tf),
        "unknown": LeafDataset(splits["unknown"], class_to_idx, source_to_idx, eval_tf),
    }
    loader_kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    sampler = balanced_sampler(ds["train"].labels) if cfg.balanced_sampling else None
    train_loader = DataLoader(ds["train"], sampler=sampler, shuffle=sampler is None,
                              drop_last=True, **loader_kw)
    eval_loaders = {k: DataLoader(ds[k], shuffle=False, **loader_kw) for k in ("val", "test", "unknown")}

    # ---- Optimisation -----------------------------------------------------
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": cfg.lr_backbone},
        {"params": head_params, "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = make_scheduler(optimizer, cfg.warmup_epochs * len(train_loader), total_steps)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- Training loop ----------------------------------------------------
    best_f1, bad_epochs, step = -1.0, 0, 0
    ckpt_path = out_dir / "best.pt"
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        t0, running = time.time(), {}
        for x, y, s in train_loader:
            x, y, s = x.to(device, non_blocking=True), y.to(device), s.to(device)
            grl = grl_schedule(step / max(1, total_steps)) if use_domain else 0.0
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x, grl_lambda=grl)
                loss, parts = compute_loss(model, out, y, s, cfg)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + v

        val = closed_set(collect(model, eval_loaders["val"], device, use_amp), class_names)
        avg = {k: v / len(train_loader) for k, v in running.items()}
        history.append({"epoch": epoch + 1, **avg, "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        print(f"epoch {epoch + 1:3d} | " + " ".join(f"{k}={v:.4f}" for k, v in avg.items())
              + f" | val acc={val['accuracy']:.4f} f1={val['macro_f1']:.4f} | {time.time() - t0:.0f}s")

        if val["macro_f1"] > best_f1:
            best_f1, bad_epochs = val["macro_f1"], 0
            torch.save({
                "state_dict": model.state_dict(), "class_names": class_names,
                "source_names": source_names, "config": cfg.__dict__,
                "text_dim": None if text_emb is None else int(text_emb.shape[1]),
                "num_sources": len(source_names) if use_domain else 1,
                "mean": data_cfg["mean"], "std": data_cfg["std"],
            }, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    # ---- Final evaluation with the best checkpoint -------------------------
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    val_res = collect(model, eval_loaders["val"], device, use_amp)
    threshold = pick_threshold(val_res["maxcos"], cfg.target_tpr)
    ckpt["threshold"] = threshold
    torch.save(ckpt, ckpt_path)

    test_res = collect(model, eval_loaders["test"], device, use_amp)
    results = {"val": closed_set(val_res, class_names), "test": closed_set(test_res, class_names),
               "threshold": threshold}
    if len(ds["unknown"]) > 0:
        unk_res = collect(model, eval_loaders["unknown"], device, use_amp)
        results["open_set_maxcos"] = open_set(test_res["maxcos"], unk_res["maxcos"], threshold)
        e_thr = pick_threshold(val_res["energy"], cfg.target_tpr)
        results["open_set_energy"] = open_set(test_res["energy"], unk_res["energy"], e_thr)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    t = results["test"]
    print(f"\nTEST  acc={t['accuracy']:.4f}  macro-F1={t['macro_f1']:.4f}  (n={t['n']})")
    if "open_set_maxcos" in results:
        o = results["open_set_maxcos"]
        print(f"OPEN  AUROC={o['auroc']:.4f}  FPR@{int(cfg.target_tpr * 100)}TPR={o['fpr_at_tpr']:.4f}")
    print(f"Saved -> {out_dir}")


if __name__ == "__main__":
    main()
