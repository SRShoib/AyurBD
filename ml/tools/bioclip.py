"""BioCLIP rows of the comparison (PLAN.md 3.7): zero-shot and a linear probe. No backbone training.

The image encoder is frozen; every image is encoded once and the linear head is fitted on those
features. Inputs are the same letterboxed 224 px images as for the other models, normalised with
BioCLIP's own values. Both rows are written as run folders in the format of `ayurleaf.train`, so
the same code computes their test, strict-clean and open-set numbers.

Order: the head learning rate is chosen on the `raw` train and validation images only (20 epochs,
`baselines.best_rate`); then the probe is fitted on `aug` with the schedule and the epoch-20 rule
of every other run; test and unknown images are encoded and scored after that.

    python -m ml.tools.bioclip
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ayurleaf.config import Config
from ayurleaf.data import LeafDataset, build_transforms
from ayurleaf.evaluate import evaluate_run, full_metrics
from ayurleaf.leak import matched_comparison
from ayurleaf.metrics import open_set, pick_threshold, quick_scores, subset_res
from ayurleaf.train import get_splits, make_scheduler, provenance, strict_mask
from ml.tools.baselines import best_rate

MODEL = "hf-hub:imageomics/bioclip"
PROMPT = "a photo of {}"            # fixed before any test number (PLAN.md 3.7)
HEAD_RATES = (3e-4, 1e-3, 3e-3)
SWEEP_EPOCHS = 20
SEED = 1
RES_KEYS = ("y", "pred", "probs", "maxcos", "energy", "source")


def predictions(logits: torch.Tensor, y: np.ndarray, source: np.ndarray) -> dict:
    """The per-image arrays `ayurleaf.train` saves; `maxcos` holds max softmax, as for every
    linear baseline."""
    logits = logits.float().cpu()
    probs = logits.softmax(1)
    return {"y": y, "pred": logits.argmax(1).numpy(), "probs": probs.numpy(),
            "maxcos": probs.max(1).values.numpy(),
            "energy": torch.logsumexp(logits, dim=1).numpy(), "source": source}


def fit_head(x: torch.Tensor, y: torch.Tensor, x_val: torch.Tensor, y_val: np.ndarray,
             n_classes: int, lr: float, cfg: Config, epochs: int, best_from_epoch: int,
             balanced: bool, seed: int = SEED) -> tuple[torch.nn.Linear, list[dict], int]:
    """Fit a linear head on fixed features; returns (best head, history, best epoch).

    The optimiser, schedule, label smoothing and early stopping are those of `ayurleaf.train`: the
    best epoch and the patience count from `best_from_epoch` on, by validation macro-F1.
    """
    torch.manual_seed(seed)
    head = torch.nn.Linear(x.shape[1], n_classes).to(x.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    steps = len(x) // cfg.batch_size
    if steps == 0:
        raise ValueError(f"fewer than {cfg.batch_size} training features")
    scheduler = make_scheduler(optimizer, cfg.warmup_epochs * steps, cfg.schedule_epochs * steps,
                               cfg.lr_floor)
    generator = torch.Generator().manual_seed(seed)
    weights = 1.0 / torch.bincount(y.cpu())[y.cpu()].double()
    history: list[dict] = []
    best_f1, best_epoch, bad, window_open, best_state = -1.0, 0, 0, False, None
    for epoch in range(1, epochs + 1):
        order = (torch.multinomial(weights, len(x), replacement=True, generator=generator)
                 if balanced else torch.randperm(len(x), generator=generator)).to(x.device)
        loss_sum, hits = 0.0, 0
        for i in range(steps):
            batch = order[i * cfg.batch_size:(i + 1) * cfg.batch_size]
            logits = head(x[batch])
            loss = F.cross_entropy(logits, y[batch], label_smoothing=cfg.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                loss_sum += float(F.cross_entropy(logits, y[batch], reduction="sum"))
                hits += int((logits.argmax(1) == y[batch]).sum())
        with torch.no_grad():
            val_logits = head(x_val)
        val = predictions(val_logits, y_val, np.zeros_like(y_val))
        acc, f1 = quick_scores(val)
        history.append({
            "epoch": epoch, "train_loss": loss_sum / (steps * cfg.batch_size),
            "train_acc": hits / (steps * cfg.batch_size),
            "val_loss": float(F.cross_entropy(val_logits.float().cpu(), torch.from_numpy(y_val))),
            "val_acc": acc, "val_macro_f1": f1})
        opens = not window_open and epoch >= best_from_epoch and math.isfinite(f1)
        if opens or f1 > best_f1:
            best_f1, best_epoch, bad = f1, epoch, 0
            window_open = window_open or opens
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        elif window_open:
            bad += 1
            if bad >= cfg.patience:
                break
    head.load_state_dict(best_state)
    return head, history, best_epoch


def encode(model, frame: pd.DataFrame, class_to_idx: dict, source_to_idx: dict, transform,
           batch_size: int = 128) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """(features, labels, sources) of every row of `frame`, in row order."""
    loader = DataLoader(LeafDataset(frame, class_to_idx, source_to_idx, transform),
                        batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    feats, ys, sources = [], [], []
    device = next(model.parameters()).device
    with torch.no_grad():
        for x, y, s in loader:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                feats.append(model.encode_image(x.to(device, non_blocking=True)).float())
            ys.append(y.numpy())
            sources.append(s.numpy())
    return torch.cat(feats), np.concatenate(ys), np.concatenate(sources)


def write_run(run: Path, cfg: Config, meta: dict, class_names: list[str], source_names: list[str],
              frames: dict[str, pd.DataFrame], preds: dict[str, dict], history: list[dict],
              fig_root: str) -> dict:
    """One run folder like `ayurleaf.train` writes: predictions, `results.json`, figures."""
    run.mkdir(parents=True, exist_ok=True)
    (run / "class_names.json").write_text(json.dumps(class_names), encoding="utf-8")
    (run / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    cfg.save(run / "config.json")
    for name in ("val", "test", "unknown", "leak"):
        arrays = {k: preds[name][k] for k in RES_KEYS}
        if name == "test":
            arrays["path"] = frames["test"]["path"].to_numpy(dtype=str)
            arrays["group"] = pd.factorize(frames["test"]["group"])[0]
        if name in ("test", "leak"):
            arrays["leak_sim"] = frames[name]["leak_sim"].to_numpy(dtype=float)
        np.savez_compressed(run / f"{name}_predictions.npz", **arrays)

    val, test, unknown = preds["val"], preds["test"], preds["unknown"]
    threshold = pick_threshold(val["maxcos"], cfg.target_tpr)
    results = {"meta": meta, "val": full_metrics(val, class_names, source_names),
               "threshold": threshold,
               "open_set_maxcos": open_set(test["maxcos"], unknown["maxcos"], threshold),
               "open_set_energy": open_set(test["energy"], unknown["energy"],
                                           pick_threshold(val["energy"], cfg.target_tpr))}
    leak = preds["leak"]
    if len(leak["y"]):                      # the images dropped as too close to train
        hit, test_hit = leak["pred"] == leak["y"], test["pred"] == test["y"]
        results["leak_sensitivity"] = {
            "n": int(len(hit)), "accuracy": float(hit.mean()),
            "clean_test_accuracy": float(test_hit.mean()),
            "difference": float(hit.mean() - test_hit.mean()),
            "matched": matched_comparison(
                {"y": leak["y"], "correct": hit, "group": frames["leak"]["group"].to_numpy()},
                {"y": test["y"], "correct": test_hit,
                 "group": frames["test"]["group"].to_numpy()}, len(class_names))}
    strict = strict_mask(frames["val"])
    if strict is not None and strict.any():
        acc, f1 = quick_scores(subset_res(val, strict))
        results["val_strict"] = {"accuracy": acc, "f1_macro": f1, "n": int(strict.sum())}
    (run / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["test"] = evaluate_run(run, fig_root, source_names, n_boot=cfg.bootstrap_n)
    return results


def _choose_rate(model, class_to_idx: dict, source_to_idx: dict, transform, out: Path,
                 device: str) -> float:
    """Head learning rate by validation on `raw` (train and val images only)."""
    cfg = Config(variant="raw")
    splits = get_splits(cfg, evaluate_test=False)
    x, y, _ = encode(model, splits["train"], class_to_idx, source_to_idx, transform)
    x_val, y_val, src = encode(model, splits["val"], class_to_idx, source_to_idx, transform)
    strict = strict_mask(splits["val"])
    rows = []
    for lr in HEAD_RATES:
        head, _, epoch = fit_head(x, torch.from_numpy(y).to(device), x_val, y_val,
                                  len(class_to_idx), lr, cfg, SWEEP_EPOCHS, 1, balanced=True)
        with torch.no_grad():
            val = predictions(head(x_val), y_val, src)
        rows.append({"lr_backbone": lr,               # the name `best_rate` sorts by; head rate
                     "val_macro_f1": quick_scores(val)[1],
                     "val_strict_macro_f1": quick_scores(subset_res(val, strict))[1],
                     "best_epoch": epoch})
    table = pd.DataFrame(rows)
    row, rule = best_rate(table)
    table.rename(columns={"lr_backbone": "lr_head"}).to_csv(out / "lr_trials.csv", index=False)
    print(f"head lr {row['lr_backbone']:g}, decided by {rule} on raw validation")
    return float(row["lr_backbone"])


def main(argv: list[str] | None = None) -> None:
    """Zero-shot and linear probe on the fixed split."""
    import open_clip

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-root", default="runs/bioclip")
    ap.add_argument("--cache-dir", default="model_cache/hf/hub")
    ap.add_argument("--fig-root", default="reports/figures/phase3")
    a = ap.parse_args(argv)
    out = Path(a.out_root)
    if any(out.glob("*/results.json")):
        raise SystemExit(f"{out} already holds results; the test set is scored once")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, cache_dir=a.cache_dir)
    tokenizer = open_clip.get_tokenizer(MODEL, cache_dir=a.cache_dir)
    model = model.to(device).eval()
    norm = preprocess.transforms[-1]
    cfg = Config(variant="aug", arch="linear", backbone=MODEL, use_text_prototypes=False,
                 use_domain=False, seed=SEED)
    transform = build_transforms(cfg.img_size, norm.mean, norm.std, cfg.pad_fill)

    splits = get_splits(cfg)
    class_names = sorted(splits["train"]["species"].unique())
    source_names = sorted(splits["train"]["source"].unique())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    source_to_idx = {s: i for i, s in enumerate(source_names)}

    lr = _choose_rate(model, class_to_idx, source_to_idx, transform, out, device)
    frames = {k: splits[k] for k in ("train", "val", "test", "unknown", "leak")}
    feats = {k: encode(model, v, class_to_idx, source_to_idx, transform)
             for k, v in frames.items()}
    x, y, _ = feats["train"]
    head, history, best_epoch = fit_head(
        x, torch.from_numpy(y).to(device), feats["val"][0], feats["val"][1], len(class_names), lr,
        cfg, cfg.epochs, cfg.best_from_epoch, balanced=False)

    with torch.no_grad():
        text = F.normalize(model.encode_text(
            tokenizer([PROMPT.format(c) for c in class_names]).to(device)).float(), dim=-1)
        scale = model.logit_scale.exp().item()
        zero = {k: predictions(scale * F.normalize(feats[k][0], dim=-1) @ text.t(),
                               feats[k][1], feats[k][2])
                for k in ("val", "test", "unknown", "leak")}
        probe = {k: predictions(head(feats[k][0]), feats[k][1], feats[k][2])
                 for k in ("val", "test", "unknown", "leak")}

    encoder_params = sum(p.numel() for p in model.visual.parameters())
    base = {"provenance": provenance(cfg, None), "variant": "aug", "backbone": MODEL,
            "img_size": cfg.img_size, "seed": SEED, "classes": len(class_names),
            "open_set_score": "max_softmax", "legacy_split": False, "collapsed": False}
    def saved(name: str, head_lr: float) -> Config:       # the encoder is frozen: rate 0
        return dataclasses.replace(cfg, lr_backbone=0.0, lr_head=head_lr,
                                   out_dir=(out / name).as_posix())

    steps = len(x) // cfg.batch_size
    write_run(out / "bioclip_zeroshot", saved("bioclip_zeroshot", 0.0),
              {**base, "arch": "bioclip_zeroshot", "params": encoder_params, "prompt": PROMPT,
               "train_images": 0, "epochs_run": 0, "best_epoch": None,
               "selection_window_reached": None},
              class_names, source_names, frames, zero, [], a.fig_root)
    write_run(out / "bioclip_probe_s1", saved("bioclip_probe_s1", lr),
              {**base, "arch": "bioclip_linear", "params": encoder_params + sum(
                  p.numel() for p in head.parameters()), "lr_head": lr,
               "train_images": len(x), "epochs_run": len(history), "best_epoch": best_epoch,
               "steps_per_epoch": steps, "optimizer_steps": steps * len(history),
               "sampler": "shuffle",
               "best_from_epoch": cfg.best_from_epoch,
               "selection_window_reached": len(history) >= cfg.best_from_epoch},
              class_names, source_names, frames, probe, history, a.fig_root)
    for name in ("bioclip_zeroshot", "bioclip_probe_s1"):
        t = json.loads((out / name / "results.json").read_text(encoding="utf-8"))["test"]
        print(f"{name}: test acc {t['accuracy']:.4f}, macro-F1 {t['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
