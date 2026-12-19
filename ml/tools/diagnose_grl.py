"""Per-step stability diagnostic for AyurLeaf-ProtoNet training (validation only).

Why: in the tuning search 12 of 16 trials collapsed to chance level in epoch 2 or 3, and two
produced NaN. This tool re-runs the same training loop as `ayurleaf.train.train` (same data,
model, optimiser, schedule, AMP, gradient clipping), changing nothing, and logs every step:
total / classification / domain loss, GRL strength, both learning rates, gradient norms (before
clipping: total, backbone, head, domain head), the logit scale, the norm of the
features before normalisation, and the AMP loss scale. It reads only the train and validation
splits.

It does not edit any file covered by the tuning resume check; the loop below is a copy of
`train()`'s with logging added, so a result here describes the training code as it is.

Source-invariance check: besides the per-step signals it logs the domain classifier's accuracy
(training batches, and the validation set after each epoch). With a working reversal that
accuracy is pulled towards chance; the `probe` arm trains the domain head with the reversal
switched off (strength 1e-9), which shows how separable the sources are without any reversal.

  python -m ml.tools.diagnose_grl --epochs 5 --seeds 1 2 3 --stress-lambda 0.5 --long-epochs 20
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from timm.data import resolve_data_config
from torch.utils.data import DataLoader

from ayurleaf.config import Config
from ayurleaf.data import LeafDataset, balanced_sampler, build_transforms
from ayurleaf.metrics import collect, quick_scores
from ayurleaf.model import compute_loss, grl_for_config
from ayurleaf.train import (
    _worker_init,
    build_model,
    get_splits,
    load_text_prototypes,
    make_scheduler,
    seed_everything,
)

PROBE_GRL = 1e-9    # "no reversal": the domain head trains, the backbone gets no useful gradient

STEP_COLUMNS = ["step", "epoch", "loss", "cls", "domain", "dom_acc", "offset", "grl", "lr_backbone",
                "lr_head", "grad_total", "grad_backbone", "grad_head", "grad_domain",
                "logit_scale", "logit_scale_raw", "feat_norm", "amp_scale", "finite"]


def _mean_norm(feats: torch.Tensor) -> float:
    """Mean L2 norm over the batch of `feats` (batch, dim)."""
    return float(feats.detach().float().norm(dim=1).mean())


def _grad_norm(params) -> float:
    """L2 norm of the gradients of `params` (0.0 when none has a gradient)."""
    grads = [p.grad.detach().float().flatten() for p in params if p.grad is not None]
    return float(torch.linalg.vector_norm(torch.cat(grads))) if grads else 0.0


@torch.no_grad()
def domain_accuracy(model, loader, device, use_amp: bool) -> float:
    """Accuracy of the domain head on `loader` (source labels), reversal strength irrelevant."""
    model.eval()
    hit = n = 0
    for x, _y, s in loader:
        with torch.autocast(device_type="cuda", enabled=use_amp):
            out = model(x.to(device), grl_lambda=PROBE_GRL)
        hit += int((out["domain_logits"].argmax(1).cpu() == s).sum())
        n += len(s)
    return hit / max(1, n)


def diagnose(cfg: Config, out_dir: Path, overwrite: bool = False,
             probe: bool = False) -> pd.DataFrame:
    """Train `cfg.epochs` epochs on train, evaluate val each epoch; write steps/epochs CSVs.

    ``probe=True`` replaces the reversal strength by `PROBE_GRL` (domain head trained, no
    reversal). Returns the per-step frame. Only train and validation images are loaded.
    """
    out_dir = Path(out_dir)
    if (out_dir / "steps.csv").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds steps.csv; use a new directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = get_splits(cfg, evaluate_test=False)
    class_names = sorted(splits["train"]["species"].unique())
    source_names = sorted(splits["train"]["source"].unique())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    source_to_idx = {s: i for i, s in enumerate(source_names)}
    text_emb = None
    if cfg.arch == "protonet" and cfg.use_text_prototypes:
        text_emb = load_text_prototypes(cfg.prototypes, class_names)
    use_domain = cfg.arch == "protonet" and cfg.use_domain and len(source_names) > 1
    model = build_model(cfg, len(class_names), len(source_names) if use_domain else 1,
                        text_emb).to(device)

    feat_box: dict = {}
    if hasattr(model, "img_proj"):      # features before normalisation (the domain head now reads
                                        # the unit-norm embedding)
        model.img_proj.register_forward_hook(
            lambda _m, _i, o: feat_box.__setitem__("norm", _mean_norm(o)))

    data_cfg = resolve_data_config({}, model=model.backbone)
    tf = build_transforms(cfg.img_size, data_cfg["mean"], data_cfg["std"], cfg.pad_fill)
    ds = {k: LeafDataset(splits[k], class_to_idx, source_to_idx, tf) for k in ("train", "val")}
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    kw: dict = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                    pin_memory=device.type == "cuda", worker_init_fn=_worker_init)
    train_kw = dict(kw)
    if cfg.num_workers > 0:
        train_kw.update(persistent_workers=True, prefetch_factor=4)
    sampler = (balanced_sampler(ds["train"].labels, g)
               if cfg.balanced_sampling and cfg.variant != "aug" else None)
    train_loader = DataLoader(ds["train"], sampler=sampler, shuffle=sampler is None,
                              drop_last=True, generator=g, **train_kw)
    val_loader = DataLoader(ds["val"], shuffle=False, **kw)

    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    domain_params = list(model.domain_head.parameters()) if model.domain_head is not None else []
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": cfg.lr_backbone},
        {"params": head_params, "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)
    schedule_steps = cfg.schedule_epochs * len(train_loader)
    scheduler = make_scheduler(optimizer, cfg.warmup_epochs * len(train_loader), schedule_steps,
                               cfg.lr_floor)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rows: list[dict] = []
    epochs: list[dict] = []
    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        for x, y, s in train_loader:
            x, y, s = x.to(device, non_blocking=True), y.to(device), s.to(device)
            progress = min(1.0, step / max(1, schedule_steps))
            grl = grl_for_config(cfg, progress) if use_domain else 0.0
            if probe and use_domain:
                grl = PROBE_GRL
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x, grl_lambda=grl)
                loss, parts = compute_loss(model, out, y, s, cfg)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gb, gh, gd = (_grad_norm(backbone_params), _grad_norm(head_params),
                          _grad_norm(domain_params))        # before clipping, like `total`
            total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            dom_acc = (float((out["domain_logits"].argmax(1) == s).float().mean())
                       if "domain_logits" in out else math.nan)
            rows.append({
                "step": step, "epoch": epoch + 1, "loss": float(loss.detach()), "cls": parts["cls"],
                "domain": parts.get("domain", math.nan), "dom_acc": dom_acc,
                "offset": parts.get("offset", math.nan),
                "grl": grl, "lr_backbone": optimizer.param_groups[0]["lr"],
                "lr_head": optimizer.param_groups[1]["lr"], "grad_total": float(total),
                "grad_backbone": gb, "grad_head": gh, "grad_domain": gd,
                "logit_scale": float(model.logit_scale.detach().exp()),
                "logit_scale_raw": float(model.logit_scale.detach()),
                "feat_norm": feat_box.get("norm", math.nan),
                "amp_scale": float(scaler.get_scale()) if use_amp else math.nan,
                "finite": bool(math.isfinite(float(loss.detach())) and math.isfinite(float(total))),
            })
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
        res = collect(model, val_loader, device, use_amp)
        acc, f1 = quick_scores(res)
        dom_val = domain_accuracy(model, val_loader, device, use_amp) if use_domain else math.nan
        epochs.append({"epoch": epoch + 1, "val_acc": acc, "val_macro_f1": f1,
                       "val_loss": float(res["loss"]), "val_domain_acc": dom_val,
                       "seconds": time.time() - t0})
        e = epochs[-1]
        print(f"epoch {epoch + 1} | val acc={acc:.4f} f1={f1:.4f} loss={e['val_loss']:.3f}"
              f" | val domain acc={dom_val:.3f} | {e['seconds']:.0f}s", flush=True)

    frame = pd.DataFrame(rows, columns=STEP_COLUMNS)
    frame.to_csv(out_dir / "steps.csv", index=False)
    pd.DataFrame(epochs).to_csv(out_dir / "epochs.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(cfg.__dict__, indent=2), encoding="utf-8")
    shares = splits["val"]["source"].value_counts(normalize=True).round(4).to_dict()
    (out_dir / "arm.json").write_text(json.dumps(
        {"probe": probe, "sources": source_names, "val_source_shares": shares}, indent=2),
        encoding="utf-8")
    return frame


def epoch_summary(steps: pd.DataFrame, epochs: pd.DataFrame) -> pd.DataFrame:
    """One row per epoch: mean/max of the main signals plus validation scores."""
    agg = steps.groupby("epoch").agg(
        cls=("cls", "mean"), domain_mean=("domain", "mean"), domain_max=("domain", "max"),
        dom_acc_train=("dom_acc", "mean"),
        grl_end=("grl", "last"), grad_total_max=("grad_total", "max"),
        grad_domain_max=("grad_domain", "max"), feat_norm_max=("feat_norm", "max"),
        logit_scale_end=("logit_scale", "last"), nonfinite=("finite", lambda c: int((~c).sum())),
    )
    cols = [c for c in ("val_acc", "val_macro_f1", "val_domain_acc") if c in epochs]
    return agg.join(epochs.set_index("epoch")[cols]).reset_index()


def plot_runs(runs: dict[str, pd.DataFrame], out: Path) -> None:
    """One figure, one panel per signal, one line per run (steps on x).

    Lines differ in colour and in dash pattern, so identity never rests on colour alone.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#2a6fbb", "#d9730d", "#2b9f78", "#a855a0", "#c0392b", "#6b7280"]
    dashes = ["-", "--", "-.", ":", "-", "--"]
    panels = [("cls", "classification loss", False), ("domain", "domain loss", False),
              ("grl", "GRL strength", False), ("grad_total", "gradient norm before clipping", True),
              ("feat_norm", "norm of the features before normalisation", True),
              ("dom_acc", "domain-classifier accuracy (training batches, rolling 50)", False)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=False)
    for ax, (col, title, log) in zip(axes.ravel(), panels, strict=True):
        for k, (name, df) in enumerate(runs.items()):
            y = df[col].replace([math.inf, -math.inf], math.nan)
            if col == "dom_acc":
                y = y.rolling(50, min_periods=5).mean()
            ax.plot(df["step"], y, lw=0.9, color=colours[k % 6], ls=dashes[k % 6], label=name)
        ax.set_title(title, fontsize=9)
        if log:
            ax.set_yscale("log")
        ax.grid(alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("optimiser step")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def arms(a: argparse.Namespace) -> list[tuple[str, dict, bool]]:
    """(name, Config overrides, probe) for every arm of the check, in run order."""
    out: list[tuple[str, dict, bool]] = []
    for seed in a.seeds:
        out.append((f"fix_l{a.lambda_domain:g}_s{seed}",
                    dict(seed=seed, lambda_domain=a.lambda_domain), False))
    out.append((f"stress_l{a.stress_lambda:g}_s{a.seeds[0]}",
                dict(seed=a.seeds[0], lambda_domain=a.stress_lambda), False))
    out.append((f"probe_noreversal_s{a.seeds[0]}",
                dict(seed=a.seeds[0], lambda_domain=a.lambda_domain), True))
    if a.long_epochs:
        out.append((f"long{a.long_epochs}_l{a.stress_lambda:g}_s{a.seeds[0]}",
                    dict(seed=a.seeds[0], lambda_domain=a.stress_lambda, epochs=a.long_epochs),
                    False))
    return out


def main(argv: list[str] | None = None) -> None:
    """Run every arm of the check and print a per-epoch summary of each."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--lambda-domain", type=float, default=0.3)
    ap.add_argument("--stress-lambda", type=float, default=0.5)
    ap.add_argument("--long-epochs", type=int, default=0,
                    help="extra run of this many epochs at the stress lambda (0 = none)")
    ap.add_argument("--variant", default="raw")
    ap.add_argument("--out-root", default="runs/diagnostic_fix")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.out_root)
    runs: dict[str, pd.DataFrame] = {}
    for name, over, probe in arms(a):
        cfg = Config(**{"epochs": a.epochs, **over}, variant=a.variant, num_workers=a.workers,
                     out_dir=str(root / name))
        print(f"== {name} (probe={probe}, lambda_domain={cfg.lambda_domain}, seed {cfg.seed},"
              f" {cfg.epochs} epochs, grl_max {cfg.grl_max}) ==", flush=True)
        runs[name] = diagnose(cfg, root / name, a.overwrite, probe)
        summary = epoch_summary(runs[name], pd.read_csv(root / name / "epochs.csv"))
        summary.to_csv(root / name / "epoch_summary.csv", index=False)
        print(summary.round(3).to_string(index=False), flush=True)
    plot_runs(runs, root / "diagnostic.png")


if __name__ == "__main__":
    main()
