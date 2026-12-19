"""Train AyurLeaf-ProtoNet (or a linear-head baseline) and evaluate it.

Protocol (Phase 3): one fixed split file, one data variant per run, no random augmentation at
training time, early stopping and best-epoch selection on validation macro-F1, and the test
set read once, with the best checkpoint, only when ``evaluate_test`` is true. Tuning trials
call ``train(cfg, evaluate_test=False)``: in that mode no test or unknown dataset is built.

The best epoch and the early-stopping patience count only from epoch `best_from_epoch` on,
when the gradient-reversal ramp has reached its cap, for every model. A run that ends before
that epoch (collapsed, or shorter) keeps the best of the epochs it has and records
`selection_window_reached: false`.

A run whose training loss stays at chance level for `collapse_epochs` epochs is stopped and
marked `collapsed` in `results.json` (`meta`); see `is_dead_epoch`.

Examples
  # Final run on the fixed split, preprocessed images
  python -m ayurleaf.train --variant pre --out-dir runs/final/pre_s1 --seed 1

  # Tuning trial (validation only)
  python -m ayurleaf.train --variant raw --epochs 20 --no-eval-test --out-dir runs/tune/t01

  # Baseline with a plain linear head
  python -m ayurleaf.train --arch linear --backbone resnet50 --variant aug

  # Leave-one-dataset-out (legacy split by source; needs --split "")
  python -m ayurleaf.train --split "" --holdout-source BD7Species --out-dir runs/lodo_bd7

  # Open-set: hold out two species completely (legacy split)
  python -m ayurleaf.train --split "" --unknown-species "Mikania micrantha" "Mentha spicata"

  # Ablations
  python -m ayurleaf.train --no-text-prototypes --out-dir runs/abl_no_text
  python -m ayurleaf.train --no-domain --out-dir runs/abl_no_domain
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from timm.data import resolve_data_config
from torch.utils.data import DataLoader

from .config import Config
from .data import (
    LeafDataset,
    balanced_sampler,
    build_transforms,
    file_sha256,
    load_manifest,
    load_split,
    make_splits,
    resolve_variant,
)
from .evaluate import evaluate_run, full_metrics
from .leak import STRICT_THRESHOLD, matched_comparison
from .metrics import collect, open_set, pick_threshold, quick_scores, subset_res
from .model import AyurLeafProtoNet, LinearClassifier, compute_loss, grl_for_config

EXCLUDE_LIST = "ml/configs/exclude_images.csv"


def _bool_flag(ap: argparse.ArgumentParser, name: str, default: bool, help_: str) -> None:
    """Add `--name` / `--no-name` (dest = name with underscores)."""
    ap.add_argument(f"--{name}", dest=name.replace("-", "_"), action="store_true", help=help_)
    ap.add_argument(f"--no-{name}", dest=name.replace("-", "_"), action="store_false")
    ap.set_defaults(**{name.replace("-", "_"): default})


def _config_file(path: str | None) -> dict:
    """`Config` fields from a YAML file such as `best_config.yaml`; unknown keys are errors."""
    if not path:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = sorted(set(data) - {f.name for f in dataclasses.fields(Config)})
    if unknown:
        raise ValueError(f"{path}: unknown Config fields {unknown}")
    if "pad_fill" in data:
        data["pad_fill"] = tuple(data["pad_fill"])
    return data


def parse_args(argv: list[str] | None = None) -> tuple[Config, bool, bool]:
    """Parse the command line; returns (config, evaluate_test, overwrite).

    Values come from the `Config` defaults, then `--config`, then the flags given on the line.
    """
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("manifest", "split", "variant", "raw-manifest", "pre-manifest", "aug-manifest",
                 "prototypes", "out-dir", "arch", "backbone"):
        ap.add_argument(f"--{name}", default=getattr(d, name.replace("-", "_")))
    ap.add_argument("--config", default=None,
                    help="YAML of Config fields (best_config.yaml); flags given here win")
    ap.add_argument("--holdout-source", default=None)
    ap.add_argument("--split-seed", type=int, default=d.split_seed,
                    help="legacy LODO / held-out-species splits only")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    ap.add_argument("--unknown-species", nargs="*", default=[])
    for name in ("img-size", "embed-dim", "epochs", "batch-size", "warmup-epochs", "patience",
                 "schedule-epochs", "num-workers", "seed", "collapse-epochs",
                 "best-from-epoch"):
        ap.add_argument(f"--{name}", type=int, default=getattr(d, name.replace("-", "_")))
    for name in ("lr-backbone", "lr-head", "lr-floor", "weight-decay", "label-smoothing",
                 "lambda-domain", "lambda-offset", "grl-max", "collapse-loss-frac"):
        ap.add_argument(f"--{name}", type=float, default=getattr(d, name.replace("-", "_")))
    # legacy spellings kept: --no-text-prototypes, --no-domain, --no-balanced-sampling, --no-amp
    ap.add_argument("--no-text-prototypes", action="store_true")
    ap.add_argument("--no-domain", action="store_true")
    ap.add_argument("--no-balanced-sampling", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (tests only)")
    _bool_flag(ap, "eval-test", True, "evaluate the best checkpoint on the test split "
               "(--no-eval-test for tuning trials: the test split is never loaded)")
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    from_file = _config_file(pre.parse_known_args(argv)[0].config)
    switched_off = {"pretrained": "no_pretrained", "use_text_prototypes": "no_text_prototypes",
                    "use_domain": "no_domain", "balanced_sampling": "no_balanced_sampling",
                    "amp": "no_amp"}
    dests = {action.dest for action in ap._actions}
    off = {flag: not from_file[k] for k, flag in switched_off.items() if k in from_file}
    ap.set_defaults(**{k: v for k, v in from_file.items() if k in dests}, **off)
    no_flag = {k: v for k, v in from_file.items() if k not in dests and k not in switched_off}
    a = ap.parse_args(argv)
    cfg = Config(
        **no_flag,
        manifest=a.manifest, split=a.split, variant=a.variant, raw_manifest=a.raw_manifest,
        pre_manifest=a.pre_manifest, aug_manifest=a.aug_manifest, prototypes=a.prototypes,
        out_dir=a.out_dir, holdout_source=a.holdout_source, split_seed=a.split_seed,
        unknown_species=a.unknown_species,
        arch=a.arch, backbone=a.backbone, pretrained=not a.no_pretrained, img_size=a.img_size,
        embed_dim=a.embed_dim, epochs=a.epochs, batch_size=a.batch_size,
        lr_backbone=a.lr_backbone, lr_head=a.lr_head, weight_decay=a.weight_decay,
        warmup_epochs=a.warmup_epochs, schedule_epochs=a.schedule_epochs, lr_floor=a.lr_floor,
        label_smoothing=a.label_smoothing,
        lambda_domain=a.lambda_domain, lambda_offset=a.lambda_offset, patience=a.patience,
        grl_max=a.grl_max, collapse_epochs=a.collapse_epochs,
        collapse_loss_frac=a.collapse_loss_frac, best_from_epoch=a.best_from_epoch,
        num_workers=a.num_workers, seed=a.seed, use_text_prototypes=not a.no_text_prototypes,
        use_domain=not a.no_domain, balanced_sampling=not a.no_balanced_sampling,
        amp=not a.no_amp,
    )
    return cfg, a.eval_test, a.overwrite


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch. Runs are not bit-reproducible (AMP, cuDNN, workers)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def load_text_prototypes(path: str, class_names: list[str]) -> torch.Tensor:
    """Text embeddings for `class_names`, in that order; fails if any class has none."""
    blob = torch.load(path, map_location="cpu")
    index = {name: i for i, name in enumerate(blob["species"])}
    missing = [c for c in class_names if c not in index]
    if missing:
        raise ValueError(f"No text description for {len(missing)} classes: {missing}")
    return blob["embeddings"][[index[c] for c in class_names]]


def is_dead_epoch(train_loss: float, chance_loss: float, frac: float,
                  check_level: bool = True) -> bool:
    """True if an epoch counts towards the collapse guard.

    A loss that is not finite always counts. Otherwise the epoch counts when the mean training
    cross-entropy is above `frac` x `chance_loss` (ln of the class count, i.e. guessing with
    uniform labels), and only if `check_level` (false in the warm-up epochs, whose running mean
    still holds the first high-loss steps of a healthy run). With `balanced_sampling` off the
    labels are not uniform, so a prior-only model sits below `chance_loss` and is not caught.
    """
    if not math.isfinite(train_loss):
        return True
    return check_level and train_loss > frac * chance_loss


def make_scheduler(optimizer, warmup_steps: int, decay_steps: int, floor: float):
    """Linear warm-up, cosine decay to `floor` x peak at step `decay_steps`, then constant.

    `decay_steps` counts the warm-up. It does not depend on how long the run may last, so a short
    tuning run and a long final run follow the same learning rates.
    """
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def provenance(cfg: Config, text_blob_sha: str | None) -> dict:
    """sha256 of every input file that defines the experiment (stored with each run)."""
    files = {"manifest": cfg.manifest, "exclude_list": EXCLUDE_LIST}
    if not uses_legacy_split(cfg):
        files["split"] = cfg.split
    if cfg.variant in ("raw", "pre", "aug"):
        files["raw_manifest" if cfg.variant == "raw" else "pre_manifest"] = (
            cfg.raw_manifest if cfg.variant == "raw" else cfg.pre_manifest)
    if cfg.variant == "aug":
        files["aug_manifest"] = cfg.aug_manifest
    out = {k: file_sha256(v) for k, v in files.items() if v and Path(v).exists()}
    out["descriptions_sha256"] = text_blob_sha
    return out


def uses_legacy_split(cfg: Config) -> bool:
    """True for leave-one-dataset-out and held-out-species runs (split built from the manifest
    with `split_seed`) instead of the fixed split file."""
    return bool(not cfg.split or cfg.holdout_source or cfg.unknown_species)


def protocol_info(cfg: Config) -> dict:
    """What a derived split (LODO, held-out species) holds out, from the `split_meta.json` next
    to the split file; empty for the fixed split."""
    meta_file = Path(cfg.split).with_name("split_meta.json") if cfg.split else None
    if meta_file is None or not meta_file.exists():
        return {}
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    keys = ("protocol", "held_out_source", "held_out_species")
    return {k: meta[k] for k in keys if k in meta}


def get_splits(cfg: Config, evaluate_test: bool = True) -> dict:
    """Fixed split file (default) or the legacy by-source / held-out-species split.

    With ``evaluate_test=False`` (tuning) only the train and validation frames are returned;
    test and unknown come back empty, so nothing downstream can read them.
    """
    names = ("train", "val") + (("test", "unknown", "leak") if evaluate_test else ())
    if uses_legacy_split(cfg):
        manifest = load_manifest(cfg.manifest)
        if Path(EXCLUDE_LIST).exists():
            manifest = manifest[~manifest["path"].isin(set(pd.read_csv(EXCLUDE_LIST)["path"]))]
        splits = make_splits(manifest, cfg)
        splits = {k: (v if k in names or k == "dropped" else v.iloc[0:0])
                  for k, v in splits.items()}
        splits["leak"] = splits["train"].iloc[0:0]
    else:
        splits = load_split(cfg.split, names)
    splits = resolve_variant(splits, cfg)
    unseen = (set(splits["val"]["species"]) | set(splits["test"]["species"])) - set(
        splits["train"]["species"])
    if unseen and not uses_legacy_split(cfg):
        raise ValueError(f"{len(unseen)} classes are missing from the train split")
    return splits


def build_model(cfg: Config, num_classes: int, num_sources: int, text_emb):
    """AyurLeaf-ProtoNet (`arch='protonet'`) or a plain linear-head baseline (`'linear'`)."""
    if cfg.arch == "linear":
        return LinearClassifier(cfg.backbone, num_classes, cfg.pretrained, cfg.img_size)
    if cfg.arch != "protonet":
        raise ValueError(f"arch must be 'protonet' or 'linear', got {cfg.arch!r}")
    return AyurLeafProtoNet(cfg.backbone, num_classes, num_sources, cfg.embed_dim, text_emb,
                            cfg.pretrained, cfg.img_size)


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def train(cfg: Config, evaluate_test: bool = True, make_figures: bool = True,
          overwrite: bool = False) -> dict:
    """Run one experiment and return its `results.json` content.

    With ``evaluate_test=False`` only the train and validation splits are loaded; nothing about
    the test or unknown images is read, and the result holds validation numbers only.
    A run directory that already holds results is refused (``overwrite=True`` to replace it), so
    stale files can never be mistaken for this run and the test is evaluated once per run.

    The `aug` train set is balanced already and is shuffled; other variants use the class-balanced
    sampler (unless ``balanced_sampling`` is off). ``meta`` records which, with the step counts.

    The epoch log's ``train_loss``/``train_acc`` are running averages in training mode on
    class-balanced (for `aug`: shuffled, augmented) batches with the weights changing
    during the epoch; ``val_*`` are deterministic evaluations. They are not comparable numbers.
    """
    out_dir = Path(cfg.out_dir)
    names = ("results.json", "best.pt", "last.pt", "test_predictions.npz", "val_predictions.npz",
             "unknown_predictions.npz", "leak_predictions.npz", "history.json")
    stale = [n for n in names if (out_dir / n).exists()]
    if stale and not overwrite:
        raise FileExistsError(f"{out_dir} already holds {stale}; use a new directory")
    seed_everything(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in stale:
        (out_dir / n).unlink()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Data -------------------------------------------------------------
    splits = get_splits(cfg, evaluate_test)
    class_names = sorted(splits["train"]["species"].unique())
    source_names = sorted(splits["train"]["source"].unique())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    source_to_idx = {s: i for i, s in enumerate(source_names)}
    use_names = ("train", "val") + (("test", "unknown", "leak") if evaluate_test else ())
    for k in use_names:
        print(f"{k:>8}: {len(splits[k]):6d} images")
        splits[k].to_csv(out_dir / f"split_{k}.csv", index=False)
    (out_dir / "class_names.json").write_text(json.dumps(class_names), encoding="utf-8")

    text_emb, text_sha = None, None
    if cfg.arch == "protonet" and cfg.use_text_prototypes:
        text_emb = load_text_prototypes(cfg.prototypes, class_names)
        text_sha = torch.load(cfg.prototypes, map_location="cpu").get("descriptions_sha256")
    use_domain = cfg.arch == "protonet" and cfg.use_domain and len(source_names) > 1
    prov = provenance(cfg, text_sha)
    cfg.save(out_dir / "config.json")
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    model = build_model(cfg, len(class_names), len(source_names) if use_domain else 1,
                        text_emb).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    data_cfg = resolve_data_config({}, model=model.backbone)
    tf = build_transforms(cfg.img_size, data_cfg["mean"], data_cfg["std"], cfg.pad_fill)
    ds = {k: LeafDataset(splits[k], class_to_idx, source_to_idx, tf) for k in use_names}
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    loader_kw: dict = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                           pin_memory=device.type == "cuda", worker_init_fn=_worker_init)
    if cfg.num_workers > 0:
        loader_kw.update(persistent_workers=True, prefetch_factor=4)
    # the `aug` set is balanced already: plain shuffling sees every image once per epoch
    balanced = cfg.balanced_sampling and cfg.variant != "aug"
    sampler = balanced_sampler(ds["train"].labels, g) if balanced else None
    train_loader = DataLoader(ds["train"], sampler=sampler, shuffle=sampler is None,
                              drop_last=True, generator=g, **loader_kw)
    skip = ("persistent_workers", "prefetch_factor")   # eval loaders: no idle workers (16 GB RAM)
    eval_kw = {k: v for k, v in loader_kw.items() if k not in skip}
    eval_loaders = {k: DataLoader(ds[k], shuffle=False, **eval_kw)
                    for k in use_names if k != "train"}

    # ---- Optimisation -----------------------------------------------------
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": cfg.lr_backbone},
        {"params": head_params, "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)
    schedule_steps = cfg.schedule_epochs * len(train_loader)
    scheduler = make_scheduler(optimizer, cfg.warmup_epochs * len(train_loader), schedule_steps,
                               cfg.lr_floor)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- Training loop ----------------------------------------------------
    best_f1, best_epoch, bad_epochs, step = -1.0, 0, 0, 0
    window_open = False              # true once a best epoch >= best_from_epoch is saved
    chance_loss = math.log(len(class_names))
    near_chance, collapsed, collapse_epoch = 0, False, None
    ckpt_path = out_dir / "best.pt"
    ckpt_info = {                       # what a checkpoint needs besides its weights and epoch
        "class_names": class_names, "source_names": source_names, "config": cfg.__dict__,
        "text_dim": None if text_emb is None else int(text_emb.shape[1]),
        "num_sources": len(source_names) if use_domain else 1,
        "mean": data_cfg["mean"], "std": data_cfg["std"],
    }
    history: list[dict] = []
    val_strict = strict_mask(splits["val"])      # never drives best epoch, patience or threshold
    for epoch in range(cfg.epochs):
        model.train()
        t0, running = time.time(), {}
        n_seen = n_correct = 0
        ce_sum = 0.0
        for x, y, s in train_loader:
            x, y, s = x.to(device, non_blocking=True), y.to(device), s.to(device)
            progress = min(1.0, step / max(1, schedule_steps))
            grl = grl_for_config(cfg, progress) if use_domain else 0.0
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
            with torch.no_grad():
                logits = out["logits"].detach().float()
                ce_sum += float(F.cross_entropy(logits, y, reduction="sum"))
                n_correct += int((logits.argmax(1) == y).sum())
                n_seen += len(y)

        val_res = collect(model, eval_loaders["val"], device, use_amp)
        val_acc, val_f1 = quick_scores(val_res)
        avg = {k: v / len(train_loader) for k, v in running.items()}
        history.append({"epoch": epoch + 1, **avg, "train_loss": ce_sum / n_seen,
                        "train_acc": n_correct / n_seen, "val_loss": float(val_res["loss"]),
                        "val_acc": val_acc, "val_macro_f1": val_f1,
                        "grl": grl,                       # reversal strength at the last step
                        "seconds": time.time() - t0})
        if val_strict is not None and val_strict.any():     # logged only
            s_acc, s_f1 = quick_scores(subset_res(val_res, val_strict))
            history[-1].update({"val_strict_acc": s_acc, "val_strict_macro_f1": s_f1})
        h = history[-1]
        print(f"epoch {epoch + 1:3d} | train loss={h['train_loss']:.4f} acc={h['train_acc']:.4f}"
              f" | val loss={h['val_loss']:.4f} acc={val_acc:.4f} f1={val_f1:.4f}"
              f" | {h['seconds']:.0f}s")

        # the warm-up epochs only count as dead when the loss is not finite
        dead = is_dead_epoch(h["train_loss"], chance_loss, cfg.collapse_loss_frac,
                             check_level=epoch + 1 > cfg.warmup_epochs)
        # The first healthy epoch from `best_from_epoch` on replaces any earlier best; earlier
        # epochs are kept only for a run that never gets there, and use up no patience.
        opens = (not window_open and epoch + 1 >= cfg.best_from_epoch and not dead
                 and math.isfinite(val_f1))
        if opens or val_f1 > best_f1:
            best_f1, best_epoch, bad_epochs = val_f1, epoch + 1, 0
            window_open = window_open or opens
            torch.save({"state_dict": model.state_dict(), **ckpt_info,
                        "best_epoch": best_epoch}, ckpt_path)
        elif window_open:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"Early stopping at epoch {epoch + 1} (best epoch {best_epoch})")
                break
        # collapse guard
        near_chance = near_chance + 1 if dead else 0
        if cfg.collapse_epochs > 0 and near_chance >= cfg.collapse_epochs:
            collapsed, collapse_epoch = True, epoch + 2 - cfg.collapse_epochs
            print(f"COLLAPSED: train loss at chance level since epoch {collapse_epoch}; stopping")
            break

    if not window_open:
        print(f"WARNING: no healthy epoch from {cfg.best_from_epoch} on; the best checkpoint is "
              f"epoch {best_epoch}")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if not ckpt_path.exists():
        raise RuntimeError("no epoch produced a finite validation macro-F1; nothing to evaluate")
    if evaluate_test and cfg.arch == "protonet":
        # for the source probe (docs/PLAN.md): the weights after the last epoch, where the
        # reversal has had its full effect even if the best validation epoch came earlier
        torch.save({"state_dict": model.state_dict(), **ckpt_info, "best_epoch": best_epoch,
                    "epoch": len(history), "grl": history[-1]["grl"]}, out_dir / "last.pt")

    # ---- Final evaluation with the best checkpoint -------------------------
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    val_res = collect(model, eval_loaders["val"], device, use_amp)
    threshold = pick_threshold(val_res["maxcos"], cfg.target_tpr)
    ckpt["threshold"] = threshold
    torch.save(ckpt, ckpt_path)

    keys = ("y", "pred", "probs", "maxcos", "energy", "source")
    np.savez_compressed(out_dir / "val_predictions.npz", **{k: val_res[k] for k in keys})
    results: dict = {
        "meta": {"provenance": prov, "params": n_params, "epochs_run": len(history),
                 "best_epoch": best_epoch, "variant": cfg.variant, "arch": cfg.arch,
                 "best_from_epoch": cfg.best_from_epoch,
                 "selection_window_reached": window_open,
                 "backbone": cfg.backbone, "img_size": cfg.img_size, "seed": cfg.seed,
                 "train_images": len(ds["train"]), "classes": len(class_names),
                 "optimizer_steps": step, "steps_per_epoch": len(train_loader),
                 "batch_size": cfg.batch_size, "collapsed": collapsed,
                 "grl_at_best_epoch": history[best_epoch - 1]["grl"],
                 "collapse_epoch": collapse_epoch,
                 "schedule_epochs": cfg.schedule_epochs, "lr_floor": cfg.lr_floor,
                 "sampler": "class_balanced" if balanced else "shuffle",
                 "open_set_score": "max_cosine" if cfg.arch == "protonet" else "max_softmax",
                 "legacy_split": uses_legacy_split(cfg),
                 **protocol_info(cfg),
                 "mean_seconds_per_epoch": float(np.mean([h["seconds"] for h in history]))},
        "val": full_metrics(val_res, class_names, source_names),
        "threshold": threshold,
    }
    if val_strict is not None and val_strict.any():     # tie-break of the learning-rate sweep
        acc, f1 = quick_scores(subset_res(val_res, val_strict))
        results["val_strict"] = {"accuracy": acc, "f1_macro": f1, "n": int(val_strict.sum()),
                                 "n_classes": int(len(np.unique(val_res["y"][val_strict]))),
                                 "threshold": STRICT_THRESHOLD}
    if evaluate_test:
        test_res = collect(model, eval_loaders["test"], device, use_amp)
        test_arrays = {k: test_res[k] for k in keys}
        check_alignment(test_res["y"], splits["test"], class_to_idx)
        test_arrays["path"] = splits["test"]["path"].to_numpy(dtype=str)
        test_arrays["group"] = pd.factorize(splits["test"]["group"])[0]   # for group bootstrap
        if "leak_sim" in splits["test"].columns:       # similarity to the nearest train image
            test_arrays["leak_sim"] = splits["test"]["leak_sim"].to_numpy(dtype=float)
        np.savez_compressed(out_dir / "test_predictions.npz", **test_arrays)
        if len(ds["unknown"]) > 0:
            unk_res = collect(model, eval_loaders["unknown"], device, use_amp)
            np.savez_compressed(out_dir / "unknown_predictions.npz",
                                **{k: unk_res[k] for k in keys})
            results["open_set_maxcos"] = open_set(test_res["maxcos"], unk_res["maxcos"], threshold)
            e_thr = pick_threshold(val_res["energy"], cfg.target_tpr)
            results["open_set_energy"] = open_set(test_res["energy"], unk_res["energy"], e_thr)
            if val_strict is not None and val_strict.any():
                results["open_set_maxcos_val_strict"] = open_set_val_strict(
                    val_res, val_strict, test_res, unk_res, cfg.target_tpr)
        if len(ds["leak"]) > 0:
            results["leak_sensitivity"] = leak_sensitivity(
                model, eval_loaders["leak"], splits["leak"], test_res, splits["test"], out_dir,
                device, use_amp, len(class_names))
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if evaluate_test:
        results["test"] = evaluate_run(out_dir, cfg.fig_root, source_names, figures=make_figures,
                                       n_boot=cfg.bootstrap_n)
        t = results["test"]
        print(f"\nTEST  acc={t['accuracy']:.4f}  macro-F1={t['macro_f1']:.4f}  "
              f"AUC={t['auc_macro_ovr']:.4f}  (n={t['n']})")
        if collapsed:
            print(f"WARNING: this run COLLAPSED (from epoch {collapse_epoch}); the numbers above "
                  f"are those of its best validation epoch ({best_epoch}). Report it as collapsed.")
        if "open_set_maxcos" in results:
            o = results["open_set_maxcos"]
            print(f"OPEN  AUROC={o['auroc']:.4f}  FPR@{int(cfg.target_tpr * 100)}TPR="
                  f"{o['fpr_at_tpr']:.4f}")
    print(f"Saved -> {out_dir}")
    return results


def check_alignment(y: np.ndarray, frame: pd.DataFrame, class_to_idx: dict[str, int]) -> None:
    """Fail unless the prediction arrays follow the row order of `frame` (labels agree)."""
    expected = frame["species"].map(class_to_idx).to_numpy()
    if len(y) != len(frame) or not (np.asarray(y) == expected).all():
        raise RuntimeError("prediction arrays are not aligned with the split frame rows")


def strict_mask(frame: pd.DataFrame) -> np.ndarray | None:
    """Rows whose nearest train image is below `STRICT_THRESHOLD`; None without `leak_sim`.

    NaN is an error: the fixed split gives every val/test image a similarity.
    """
    if "leak_sim" not in frame.columns:
        return None
    sim = frame["leak_sim"].to_numpy(dtype=float)
    if np.isnan(sim).any():
        raise ValueError("leak_sim has NaN values in an evaluation split")
    return sim < STRICT_THRESHOLD


def open_set_val_strict(val_res: dict, strict: np.ndarray, test_res: dict, unk_res: dict,
                        target_tpr: float) -> dict:
    """Sensitivity row: the open-set threshold taken from the strict val images only.

    The reject threshold used everywhere else comes from the full val set; this row shows how
    much it would move if near-copy-free val images alone set it. Test known images and unknowns
    are the same as in the main row. Never used to select anything.
    """
    thr = pick_threshold(val_res["maxcos"][strict], target_tpr)
    full = pick_threshold(val_res["maxcos"], target_tpr)
    return {**open_set(test_res["maxcos"], unk_res["maxcos"], thr),
            "n_val_strict": int(strict.sum()), "n_val": int(len(strict)),
            "threshold_full_val": full, "strict_threshold": STRICT_THRESHOLD}


def leak_sensitivity(model, loader, frame: pd.DataFrame, test_res: dict, test_frame: pd.DataFrame,
                     out_dir: Path, device, use_amp: bool, n_classes: int) -> dict:
    """Accuracy on the `dropped_leak` images and what it says about leakage (see `leak.py`).

    A sensitivity check, reported next to the clean test accuracy and never used for any
    decision. Predictions are saved with each image's `leak_sim`.
    """
    res = collect(model, loader, device, use_amp)
    sim = frame["leak_sim"].to_numpy(dtype=float) if "leak_sim" in frame.columns else None
    arrays = {k: res[k] for k in ("y", "pred", "probs", "maxcos", "energy", "source")}
    if sim is not None:
        arrays["leak_sim"] = sim
    np.savez_compressed(out_dir / "leak_predictions.npz", **arrays)
    acc = float((res["pred"] == res["y"]).mean())
    t_correct = test_res["pred"] == test_res["y"]
    clean = float(t_correct.mean())
    out = {"n": int(len(res["y"])), "accuracy": acc, "clean_test_accuracy": clean,
           "difference": acc - clean,
           "mean_leak_sim": None if sim is None else float(np.nanmean(sim))}
    if len(test_frame) != len(test_res["y"]) or len(frame) != len(res["y"]):
        raise RuntimeError("prediction order no longer matches the split frames")
    if "group" in frame.columns and "group" in test_frame.columns:
        leak_d = {"y": res["y"], "correct": res["pred"] == res["y"],
                  "group": frame["group"].to_numpy()}
        test_d = {"y": test_res["y"], "correct": t_correct, "group": test_frame["group"].to_numpy()}
        out["matched"] = matched_comparison(leak_d, test_d, n_classes)
        if "leak_sim" in test_frame.columns:       # same comparison against the strict-clean test
            keep = test_frame["leak_sim"].to_numpy(dtype=float) < STRICT_THRESHOLD
            out["matched_strict_reference"] = matched_comparison(
                leak_d, {k: v[keep] for k, v in test_d.items()}, n_classes)
    if "group_leak" in test_frame.columns:
        keep = ~test_frame["group_leak"].to_numpy(dtype=bool)
        out["test_accuracy_without_group_leak"] = float(t_correct[keep].mean())
        out["n_removed_by_group_drop"] = int((~keep).sum())
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    cfg, evaluate_test, overwrite = parse_args(argv)
    train(cfg, evaluate_test=evaluate_test, overwrite=overwrite)


if __name__ == "__main__":
    main()
