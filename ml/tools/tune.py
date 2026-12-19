"""Hyperparameter search for the proposed model (Phase 3.4): seeded random search.

Every trial trains on the train split and is judged by validation macro-F1 (near-ties by
`baselines.best_rate`: strict-clean val macro-F1, then the lower rate); test and unknown
images are never loaded (`evaluate_test=False`). The trial values are fixed by the search file
before anything runs. A stopped search continues with the first unfinished trial, unless an input
file or the training code changed, in which case it refuses.

    python -m ml.tools.tune --dry-run     # list the trials, train nothing
    python -m ml.tools.tune
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ayurleaf.config import Config


def sample_trials(spec: dict) -> list[dict]:
    """Parameter values of every trial: trial 0 is the `Config` default, the rest are sampled.

    Trial `i` depends only on `sample_seed` and `i`, so a longer search keeps the earlier trials.
    """
    defaults = Config()
    factor = spec.get("head_lr_factor")

    def tie_head(values: dict) -> dict:
        return {**values, "lr_head": factor * values["lr_backbone"]} if factor else values

    trials = [tie_head({name: getattr(defaults, name) for name in spec["space"]})]
    for i in range(1, spec["n_trials"]):
        rng = np.random.default_rng([spec["sample_seed"], i])
        values: dict = {}
        for name, how in spec["space"].items():
            (kind, arg), = how.items()
            if kind == "choice":
                values[name] = arg[int(rng.integers(len(arg)))]
            elif kind == "uniform":
                values[name] = float(rng.uniform(*arg))
            elif kind == "log_uniform":
                values[name] = float(np.exp(rng.uniform(np.log(arg[0]), np.log(arg[1]))))
            else:
                raise ValueError(f"unknown kind {kind!r} for {name}")
        trials.append(tie_head(values))
    return trials


def trial_config(spec: dict, values: dict, index: int, **overrides) -> Config:
    """The `Config` of one trial (`overrides` are for tests)."""
    # trials keep the best of any epoch, as the recorded 20-epoch searches did; the final runs
    # count from `Config.best_from_epoch`
    base = dict(variant=spec["variant"], epochs=spec["epochs"], img_size=spec["img_size"],
                best_from_epoch=spec.get("best_from_epoch", 1),
                seed=spec["train_seed"], use_text_prototypes=spec["use_text_prototypes"],
                out_dir=(Path(spec["out_root"]) / f"t{index:02d}").as_posix())
    return Config(**{**base, **values, **overrides})


def _row(index: int, values: dict, result: dict) -> dict:
    meta, val = result["meta"], result["val"]
    return {"trial": index, **values, "val_macro_f1": val["f1_macro"],
            "val_accuracy": val["accuracy"], "best_epoch": meta["best_epoch"],
            "val_strict_macro_f1": result.get("val_strict", {}).get("f1_macro"),
            "epochs_run": meta["epochs_run"], "optimizer_steps": meta["optimizer_steps"],
            "collapsed": bool(meta.get("collapsed", False)),
            "grl_at_best_epoch": meta.get("grl_at_best_epoch"),
            "seconds_per_epoch": meta["mean_seconds_per_epoch"]}


def _finished(cfg: Config) -> dict | None:
    """The result of an earlier run of exactly this trial, or None."""
    run = Path(cfg.out_dir)
    if not (run / "results.json").exists():
        return None
    saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
    wanted = json.loads(json.dumps(asdict(cfg)))
    changed = sorted(k for k in wanted if saved.get(k) != wanted[k])
    if changed:
        raise ValueError(f"{run} was run with other settings ({changed}); use another out_root")
    return json.loads((run / "results.json").read_text(encoding="utf-8"))


def input_hashes(cfg: Config) -> dict[str, str | None]:
    """sha256 of the files and training code a trial's result depends on."""
    import ayurleaf
    from ayurleaf.data import file_sha256
    from ayurleaf.train import EXCLUDE_LIST

    files = {"split": cfg.split, "exclude_list": EXCLUDE_LIST,
             "raw_manifest": cfg.raw_manifest if cfg.variant == "raw" else cfg.pre_manifest,
             "text_prototypes": cfg.prototypes if cfg.use_text_prototypes else None}
    if cfg.variant == "aug":
        files["aug_manifest"] = cfg.aug_manifest
        files["aug_meta"] = Path(cfg.aug_manifest).with_name("augmented_meta.json").as_posix()
    package = Path(ayurleaf.__file__).parent
    for name in ("config", "data", "evaluate", "leak", "metrics", "model", "preprocess",
                 "train"):
        files[f"{name}.py"] = (package / f"{name}.py").as_posix()
    return {k: file_sha256(v) if v and Path(v).exists() else None for k, v in files.items()}


def _check_inputs(out: Path, hashes: dict, name: str = "inputs.json") -> None:
    """Remember the inputs of the first trial; refuse to add trials made from other ones."""
    file = out / name
    if not file.exists():
        file.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        return
    saved = json.loads(file.read_text(encoding="utf-8"))
    changed = sorted(k for k in hashes if saved.get(k) != hashes[k])
    if changed:
        raise ValueError(f"inputs changed since the first trial ({changed}); use another out_root")


def run_search(spec: dict, train_fn: Callable, best_file: Path, **overrides) -> pd.DataFrame:
    """Run or resume all trials; `trials.csv` after each, `best_file` once all are done."""
    out = Path(spec["out_root"])
    out.mkdir(parents=True, exist_ok=True)
    _check_inputs(out, input_hashes(trial_config(spec, sample_trials(spec)[0], 0, **overrides)))
    rows = []
    for i, values in enumerate(sample_trials(spec)):
        cfg = trial_config(spec, values, i, **overrides)
        result = _finished(cfg)
        if result is None:
            print(f"--- trial {i}: {values}", flush=True)
            result = train_fn(cfg, evaluate_test=False, make_figures=False, overwrite=True)
        rows.append(_row(i, values, result))
        pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
    from ml.tools.baselines import best_rate

    table = pd.DataFrame(rows)
    ok = table[~table["collapsed"]]     # a collapsed trial is never chosen
    if ok.empty:
        raise SystemExit("every trial collapsed; no best config written")
    best, rule = best_rate(ok)
    chosen = sample_trials(spec)[int(best["trial"])]
    note = f" ({len(ok)} not collapsed)" if len(ok) < len(table) else ""
    best_file.write_text(
        f"# Trial {int(best['trial'])} of {len(table)}{note}, chosen by "
        f"{rule} (val macro-F1 = {best['val_macro_f1']:.4f}, {out.as_posix()}/trials.csv)\n"
        + yaml.safe_dump(
            {**chosen, "img_size": spec["img_size"]}, sort_keys=False), encoding="utf-8")
    return table


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--space", default="ml/configs/search_space.yaml")
    ap.add_argument("--best", default="ml/configs/best_config.yaml")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    spec = yaml.safe_load(Path(a.space).read_text(encoding="utf-8"))
    if a.dry_run:
        print(pd.DataFrame(sample_trials(spec)).rename_axis("trial").to_string(
            float_format=lambda v: f"{v:.3g}"))
        return
    if spec["use_text_prototypes"] and not Path(Config().prototypes).exists():
        raise SystemExit(f"{Config().prototypes} does not exist: build the text prototypes first")
    from ayurleaf.train import train

    table = run_search(spec, train, Path(a.best))
    print(table.sort_values("val_macro_f1", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
