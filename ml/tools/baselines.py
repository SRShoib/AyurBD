"""Baseline classifiers trained under the same conditions as AyurLeaf-ProtoNet.

Each baseline is a timm backbone with a standard linear head (`arch="linear"`): same split, same
data variant, same loaders and (no) training-time augmentation, same optimiser and schedule,
same epoch budget and early stopping. Only the model differs. Light tuning is a per-model
learning-rate sweep (`--sweep`: 3 values, 20 epochs, one seed, on `raw`, validation only; see
`best_rate` for the rule); the final runs use `aug` with the chosen rates. All other
hyper-parameters stay at the `Config` defaults and are NOT taken from the ProtoNet tuning, which
would favour the proposed model.

    python -m ml.tools.baselines --list
    python -m ml.tools.baselines --sweep --model all --variant raw
    python -m ml.tools.baselines --model all --seeds 1 2 3 --variant aug \
        --lr-file ml/configs/baseline_lr.yaml    # the default; every model must be in it
    python -m ml.tools.baselines --model convnext_t --seeds 1 --tag lodo_Mymensingh \
        --split <dir>/split.csv --aug-manifest <dir>/augmented_manifest.csv --out-root runs/lodo

`--tag` names a run on a derived split (LODO, few-shot): it goes in front of the run folder name,
so that the run and its figures do not replace those of the main split.

Finished runs (a `results.json` exists) are skipped, so the command can be restarted.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import pandas as pd
import yaml

from ayurleaf.config import Config

# name -> (timm model with pretrained-weights tag, note on the pretraining data)
BASELINES: dict[str, tuple[str, str]] = {
    "resnet50": ("resnet50.a1_in1k", "ImageNet-1k"),
    "densenet121": ("densenet121.ra_in1k", "ImageNet-1k"),
    "efficientnetv2_s": ("tf_efficientnetv2_s.in21k_ft_in1k", "ImageNet-21k, fine-tuned 1k"),
    "mobilenetv3_large": ("mobilenetv3_large_100.ra_in1k", "ImageNet-1k"),
    "convnext_t": ("convnext_tiny.fb_in22k", "ImageNet-22k (same weights as the proposed model)"),
    "vit_b16": ("vit_base_patch16_224.augreg_in21k_ft_in1k", "ImageNet-21k, fine-tuned 1k"),
    "swin_t": ("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", "ImageNet-22k, fine-tuned 1k"),
}

# Config fields a shared YAML may set for baselines: protocol fields only. Hyper-parameters
# tuned for the proposed model (lr, weight decay, label smoothing, lambda_domain) are refused.
SHARED_FIELDS = {"img_size", "epochs", "patience", "num_workers", "amp", "warmup_epochs",
                 "schedule_epochs", "lr_floor", "best_from_epoch",
                 "batch_size", "pad_fill", "split", "raw_manifest", "pre_manifest",
                 "aug_manifest", "fig_root"}


def load_overrides(path: str | Path | None) -> dict:
    """Read a YAML mapping of Config fields (e.g. `best_config.yaml`); unknown keys are errors."""
    if not path:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    fields = {f.name for f in dataclasses.fields(Config)}
    unknown = set(data) - fields
    if unknown:
        raise ValueError(f"{path}: unknown Config fields {sorted(unknown)}")
    tuned = set(data) - SHARED_FIELDS
    if tuned:
        raise ValueError(f"{path}: {sorted(tuned)} are tuned for the proposed model and are not "
                         f"shared with baselines (use --lr-file for per-model learning rates)")
    return data


def baseline_config(name: str, seed: int, variant: str, out_root: str | Path,
                    base: dict | None = None, tag: str | None = None, **overrides) -> Config:
    """Config for baseline `name`, seed and data variant; `base` holds shared settings."""
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; choose from {sorted(BASELINES)}")
    kw = dict(base or {})
    kw.update(overrides)
    kw.update(arch="linear", backbone=BASELINES[name][0], seed=seed, variant=variant,
              use_text_prototypes=False, use_domain=False,
              out_dir=str(Path(out_root) / "_".join(
                  p for p in (tag, f"{name}_{variant}_s{seed}") if p)))
    return Config(**kw)


def run_all(names: list[str], seeds: list[int], variant: str, out_root: str, base: dict,
            lr_overrides: dict[str, dict] | None = None, tag: str | None = None) -> None:
    """Train every (model, seed) whose `results.json` does not yet hold test results.

    A run that stopped before the test evaluation finished is run again. All runs of one variant
    under `out_root` must come from the same input files.
    """
    from ayurleaf.train import train
    from ml.tools.tune import _check_inputs, input_hashes

    for name in names:
        for seed in seeds:
            cfg = baseline_config(name, seed, variant, out_root, base, tag,
                                  **(lr_overrides or {}).get(name, {}))
            Path(out_root).mkdir(parents=True, exist_ok=True)
            record = "_".join(p for p in ("inputs", variant, tag) if p) + ".json"
            _check_inputs(Path(out_root), input_hashes(cfg), record)
            done = Path(cfg.out_dir) / "results.json"
            complete = done.exists() and "test" in json.loads(done.read_text(encoding="utf-8"))
            if complete:
                old = json.loads((Path(cfg.out_dir) / "config.json").read_text(encoding="utf-8"))
                new = json.loads(json.dumps(dataclasses.asdict(cfg)))
                if old != new:
                    raise RuntimeError(f"{cfg.out_dir} holds a finished run with a different "
                                       f"config; use another --out-root")
                print(f"skip {cfg.out_dir} (done, same config)")
                continue
            print(f"=== {name} seed {seed} variant {variant} -> {cfg.out_dir}")
            # anything left here is from a run that did not finish (a power cut leaves best.pt
            # without results.json): start it again from epoch 1
            train(cfg, evaluate_test=True, overwrite=True)


LR_SWEEP = (3e-5, 1e-4, 3e-4)
"""Backbone learning rates tried for every baseline; the head uses `HEAD_LR_FACTOR` times each."""
HEAD_LR_FACTOR = 10.0
SWEEP_EPOCHS = 20
SWEEP_SEED = 1
TIE_MARGIN = 0.005
"""Rates within this much validation macro-F1 (0.5 points) of the best count as tied."""


def best_rate(trials: pd.DataFrame) -> tuple[pd.Series, str]:
    """The chosen row of one model's sweep and the rule that decided it.

    Highest validation macro-F1. If other rates are within `TIE_MARGIN` of it, the highest
    strict-clean validation macro-F1 among those (val images below the 0.95 similarity cut); an
    exact tie there goes to the lower rate.
    """
    top = trials["val_macro_f1"].max()
    tied = trials[trials["val_macro_f1"] >= top - TIE_MARGIN - 1e-9]
    if len(tied) == 1:
        return tied.iloc[0], "val macro-F1"
    if tied["val_strict_macro_f1"].isna().any():
        raise ValueError("tied rates without a strict-clean val macro-F1 (split without leak_sim?)")
    order = tied.sort_values(["val_strict_macro_f1", "lr_backbone"], ascending=[False, True])
    return order.iloc[0], "strict-clean val macro-F1"


def _merge_trials(file: Path, rows: list[dict]) -> None:
    """Add `rows` to the sweep log, replacing earlier rows of the same model and rate."""
    new = pd.DataFrame(rows)
    if file.exists():
        new = pd.concat([pd.read_csv(file), new], ignore_index=True)
    new.drop_duplicates(["model", "lr_backbone"], keep="last").to_csv(file, index=False)


def swept_rates(lr_file: Path, names: list[str]) -> dict[str, dict]:
    """The learning rates of the sweep; every model of a final run must have them."""
    if not lr_file.exists():
        raise SystemExit(f"{lr_file} does not exist: run --sweep first")
    lrs = yaml.safe_load(lr_file.read_text(encoding="utf-8")) or {}
    missing = [n for n in names if n not in lrs]
    if missing:
        raise SystemExit(f"no swept learning rate in {lr_file} for {missing}: run --sweep first")
    return lrs


def _write_rates(trials_file: Path, lr_file: Path, out_root: str) -> list[str]:
    """Write the chosen rates of every model that has all of `LR_SWEEP`; returns the rule notes."""
    chosen, rules = {}, []
    for model, trials in pd.read_csv(trials_file).groupby("model"):
        if not set(LR_SWEEP) <= set(trials["lr_backbone"]):
            continue                                  # unfinished: no rate is written for it
        row, rule = best_rate(trials)
        chosen[model] = {"lr_backbone": float(row["lr_backbone"]), "lr_head": float(row["lr_head"])}
        rules.append(f"# {model}: lr_backbone {row['lr_backbone']:g}, decided by {rule}")
    lr_file.parent.mkdir(parents=True, exist_ok=True)
    header = [f"# Learning-rate sweep ({out_root}): validation macro-F1; rates within "
              f"{TIE_MARGIN * 100:g} points: strict-clean val macro-F1, then the lower rate",
              *rules]
    lr_file.write_text("\n".join(header) + "\n" + yaml.safe_dump(chosen), encoding="utf-8")
    return rules


def run_sweep(names: list[str], variant: str, out_root: str, base: dict, lr_file: Path,
              train_fn=None) -> pd.DataFrame:
    """Try `LR_SWEEP` for each model and choose by `best_rate`; test is never loaded.

    After each run it writes `<out_root>/trials.csv` and rewrites `lr_file` from it, so the file
    never keeps rates of an earlier sweep (the format `--lr-file` reads).
    """
    from ml.tools.tune import _check_inputs, _finished, input_hashes

    if train_fn is None:
        from ayurleaf.train import train as train_fn
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for name in names:
        for lr in LR_SWEEP:
            cfg = baseline_config(
                name, SWEEP_SEED, variant, out, base, lr_backbone=lr,
                lr_head=lr * HEAD_LR_FACTOR, epochs=SWEEP_EPOCHS,
                best_from_epoch=1)     # as the recorded sweep runs: the best of any epoch
            cfg.out_dir = (out / f"{name}_{variant}_lr{lr:g}").as_posix()
            if not rows:
                _check_inputs(out, input_hashes(cfg))
            result = _finished(cfg)
            if result is None:
                print(f"=== {name} lr_backbone {lr:g} -> {cfg.out_dir}", flush=True)
                result = train_fn(cfg, evaluate_test=False, make_figures=False, overwrite=True)
            rows.append({"model": name, "lr_backbone": lr, "lr_head": lr * HEAD_LR_FACTOR,
                         "val_macro_f1": result["val"]["f1_macro"],
                         "val_accuracy": result["val"]["accuracy"],
                         "val_strict_macro_f1": result.get("val_strict", {}).get("f1_macro"),
                         "n_val_strict": result.get("val_strict", {}).get("n"),
                         "best_epoch": result["meta"]["best_epoch"],
                         "optimizer_steps": result["meta"]["optimizer_steps"],
                         "seconds_per_epoch": result["meta"]["mean_seconds_per_epoch"]})
            _merge_trials(out / "trials.csv", rows)
            rules = _write_rates(out / "trials.csv", lr_file, out_root)
    print("\n".join(rules))
    return pd.read_csv(out / "trials.csv")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the registry and exit")
    ap.add_argument("--model", default="all", help="a registry name or 'all'")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--variant", default=None,
                    help="default aug for final runs, raw with --sweep")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--split", default=None, help="a derived split file; needs --tag")
    ap.add_argument("--aug-manifest", default=None, help="train list of the derived split")
    ap.add_argument("--tag", default=None, help="prefix of the run folder for a derived split")
    ap.add_argument("--config", default=None,
                    help="YAML of shared protocol fields (not best_config.yaml)")
    ap.add_argument("--lr-file", default=None,
                    help="final runs: rates from the sweep, default ml/configs/baseline_lr.yaml "
                         "(--sweep writes to --sweep-best)")
    ap.add_argument("--out-root", default=None,
                    help="default runs/baselines, or runs/lr_sweep with --sweep")
    ap.add_argument("--sweep", action="store_true", help="learning-rate sweep, validation only")
    ap.add_argument("--sweep-best", default="ml/configs/baseline_lr.yaml")
    a = ap.parse_args(argv)
    if a.sweep and a.lr_file:
        ap.error("--sweep writes the rates to --sweep-best; --lr-file is for the final runs")
    if (a.split or a.aug_manifest) and not a.tag:
        ap.error("--split / --aug-manifest need --tag, or the main-split runs are replaced")
    if a.sweep and (a.split or a.tag):
        ap.error("the sweep uses the main split only")
    out_root = a.out_root or ("runs/lr_sweep" if a.sweep else "runs/baselines")
    variant = a.variant or ("raw" if a.sweep else "aug")
    if a.list:
        for k, (tag, note) in BASELINES.items():
            print(f"{k:20s} {tag:50s} {note}")
        return
    names = sorted(BASELINES) if a.model == "all" else [a.model]
    base = load_overrides(a.config)
    base["img_size"] = a.img_size
    base.update({k: v for k, v in (("split", a.split), ("aug_manifest", a.aug_manifest)) if v})
    if a.sweep:
        table = run_sweep(names, variant, out_root, base, Path(a.sweep_best))
        print(table.to_string(index=False))
        return
    lrs = swept_rates(Path(a.lr_file or "ml/configs/baseline_lr.yaml"), names)
    run_all(names, a.seeds, variant, out_root, base, lrs, a.tag)


if __name__ == "__main__":
    main()
