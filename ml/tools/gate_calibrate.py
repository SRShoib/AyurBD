"""Train the leaf gate's linear head, choose its cut-off on validation leaves, show the numbers and,
once the researcher agrees, freeze it.

    python -m ml.tools.gate_calibrate            # train, propose the cut-off, show the numbers
    python -m ml.tools.gate_calibrate --freeze   # write gate_frozen.json, which the app serves

The head (`backend/app/plant/gate_head.npz`) is a multinomial logistic regression on BioCLIP image
features with four classes: leaf, whole plant, medical (X-ray or scan), other. Its training
images: leaf = original training photos of the 30 species (plain backgrounds) plus the
development single-leaf photos on natural backgrounds (the paper leaves weigh 0.5 of the leaf
class, the natural-background leaves 0.5 x `--natural-weight`, so the leaf class weighs more than
the others when that is above 1); whole plant, medical and other = the reviewed development images,
each class weighing 1. The cut-off is the highest
leaf probability that keeps at least `KEEP` of the validation leaf photos (the raw files).

The headline numbers are cross-validated, never from the images the head was fitted on: each
non-plant category is judged by a head that never saw it; the X-rays (grouped by Commons category
or Open Images class), the whole plants and the natural-background leaves (both grouped by taxon)
by 5-fold group cross-validation, and in the taxon folds the other kind of image of the held-out
taxa is left out of training too. Every
attempt is kept with its numbers in `runs/gate_calibrate/<time>/results.json`. Test images are
never read."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from backend.app.plant.gate import CLASSES, GateConfig, Head, decide, frozen_path
from backend.app.settings import load_settings
from ml.tools.gate_eval import OUT as EVAL_OUT
from ml.tools.gate_eval import TABLE as EVAL_TABLE
from ml.tools.gate_images import changed_files, read_manifest, rows_sha256
from ml.tools.gate_probe import EMB, VAL, embed, embed_train

#: share of validation leaf photos the gate must let through (user decision, 2026-12-20)
KEEP = 0.99
C = 10.0
OUT = Path("runs/gate_calibrate")
TRAIN_EMB = EMB.with_name("train_embeddings.npz")
REPLIES = ("leaf", "whole_plant", "medical", "not_leaf")


def cutoff(leaf_scores: Sequence[float], keep: float = KEEP) -> float:
    """The highest score that at least `keep` of the values reach."""
    scores = np.sort(np.asarray(leaf_scores, dtype=float))
    if scores.size == 0:
        raise ValueError("no validation scores")
    drop = int(np.floor(scores.size * (1 - keep) + 1e-9))  # how many may fall below
    return float(scores[drop])


class Data:
    """The cached features, sorted into what the head learns from and what it is judged on."""

    def __init__(self, emb: Path = EMB, train: Path = TRAIN_EMB) -> None:
        z, t = np.load(emb), np.load(train)
        f, kind, self.cat = z["feats"], z["kind"], z["category"]
        group, path = z["group"], z["path"]
        self.val = f[kind == "val_leaf"]
        self.paper = t["feats"]
        natural = kind == "dev_leaf"
        self.natural, self.natural_taxa = f[natural], group[natural]
        self.natural_path = path[natural]
        self.whole = f[kind == "dev_whole_plant"]
        self.whole_path = path[kind == "dev_whole_plant"]
        self.whole_taxa = group[kind == "dev_whole_plant"]
        non_plant = kind == "dev_non_plant"
        medical = non_plant & (self.cat == "xray")
        self.medical, self.medical_path = f[medical], path[medical]
        self.medical_group = group[medical]
        other = non_plant & ~medical
        self.other, self.other_cat = f[other], self.cat[other]
        self.other_path = path[other]

    def training(self, skip_category: str | None = None, medical: np.ndarray | None = None,
                 whole: np.ndarray | None = None, natural: np.ndarray | None = None,
                 natural_weight: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(features, labels, weights): every class has total weight 1, and the paper and the
        natural-background leaves half of the leaf class each. `natural_weight` multiplies the
        natural-background leaves' half (2: they count twice as much as the paper leaves)."""
        medical = self.medical if medical is None else medical
        whole = self.whole if whole is None else whole
        natural = self.natural if natural is None else natural
        keep = self.other_cat != skip_category
        parts = [(self.paper, "leaf", 0.5 if len(natural) else 1.0),
                 (natural, "leaf", 0.5 * natural_weight), (whole, "whole_plant", 1.0),
                 (medical, "medical", 1.0), (self.other[keep], "other", 1.0)]
        parts = [p for p in parts if len(p[0])]
        x = np.vstack([p[0] for p in parts])
        y = np.concatenate([[p[1]] * len(p[0]) for p in parts])
        w = np.concatenate([np.full(len(p[0]), p[2] / len(p[0])) for p in parts])
        return x, y, w * len(w)


def fit(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> Head:
    """The linear head."""
    m = LogisticRegression(C=C, max_iter=5000).fit(x, y, sample_weight=w)
    order = [list(m.classes_).index(c) for c in CLASSES if c in m.classes_]
    classes = tuple(m.classes_[i] for i in order)
    # float64 like the loaded head, so the cut-off is the same before and after saving
    return Head(classes, m.coef_[order].astype(np.float64), m.intercept_[order].astype(np.float64))


def replies(head: Head, features: np.ndarray, t_leaf: float) -> list[str]:
    """The decision of the gate for each feature vector."""
    p = head.probabilities(features)
    return [decide({c: float(p[c][i]) for c in p}, t_leaf) for i in range(len(features))]


def leaf_cutoff(head: Head, data: Data) -> float:
    """The cut-off of a head on the validation leaves."""
    return cutoff(head.probabilities(data.val)["leaf"])


def tally(r: Sequence[str]) -> dict:
    """Counts of the replies."""
    c = Counter(r)
    return {"n": len(r), **{k: c.get(k, 0) for k in REPLIES}}


def cross_validated(data: Data, natural_weight: float = 1.0) -> tuple[dict, dict]:
    """What a head that never saw the images does with them (see the module doc): the tallies,
    and the reply of every image by group (`other`, `medical`, `whole`, `natural`, in the order of
    the `Data` arrays)."""
    out: dict = {}
    each = {"other": [""] * len(data.other), "medical": [""] * len(data.medical),
            "whole": [""] * len(data.whole), "natural": [""] * len(data.natural)}
    nw = {"natural_weight": natural_weight}
    for cat in sorted(set(data.other_cat)):
        head = fit(*data.training(skip_category=cat, **nw))
        t = leaf_cutoff(head, data)
        idx = np.flatnonzero(data.other_cat == cat)
        got = replies(head, data.other[idx], t)
        for i, g in zip(idx, got, strict=True):
            each["other"][i] = g
        out[f"other: {cat} (category held out)"] = tally(got)
    for tr, te in GroupKFold(5).split(data.medical, groups=data.medical_group):
        head = fit(*data.training(medical=data.medical[tr], **nw))
        for i, g in zip(te, replies(head, data.medical[te], leaf_cutoff(head, data)),
                        strict=True):
            each["medical"][i] = g
    out["X-rays and scans (5-fold, source category held out)"] = tally(each["medical"])
    # the taxa of a held-out fold are unseen in both plant classes: their leaves and their whole
    # plants both stay out of training
    for held, name in (("whole", "whole plants (5-fold, taxa held out)"),
                       ("natural", "natural-background leaves (5-fold, taxa held out)")):
        x, taxa = ((data.whole, data.whole_taxa) if held == "whole"
                   else (data.natural, data.natural_taxa))
        for _tr, te in GroupKFold(5).split(x, groups=taxa):
            gone = set(taxa[te])
            keep_whole = ~np.isin(data.whole_taxa, list(gone))
            keep_natural = ~np.isin(data.natural_taxa, list(gone))
            head = fit(*data.training(whole=data.whole[keep_whole],
                                      natural=data.natural[keep_natural],
                                      natural_weight=natural_weight))
            for i, g in zip(te, replies(head, x[te], leaf_cutoff(head, data)), strict=True):
                each[held][i] = g
        out[name] = tally(each[held])
    return out, each


def end_to_end(data: Data, each: dict, species: dict, threshold: float) -> dict:
    """Per group: how many images the gate lets through (`reach`), how many of those the
    preprocessing stops (`unclear`) and how many end with a species name (`shown`: gate leaf,
    leaf visible, model top probability at least `threshold`). `non_plant_ex_xray` joins the eight
    held-out categories."""
    paths = {"other": data.other_path, "medical": data.medical_path, "whole": data.whole_path,
             "natural": data.natural_path}
    out = {}
    for group, reply in each.items():
        reach = unclear = shown = 0
        for path, r in zip(paths[group], reply, strict=True):
            if r != "leaf":
                continue
            reach += 1
            stopped, prob = species[str(path)]
            unclear += stopped
            shown += (not stopped) and prob >= threshold
        out[group] = {"n": len(reply), "reach": reach, "unclear": unclear, "shown": shown}
    return out


def refuse_after_test(scored: Sequence[Path] = (EVAL_OUT / "results.json", EVAL_TABLE),
                      listed: Sequence[dict] | None = None) -> None:
    """The head and the cut-off may not change once test images are listed (downloaded) or the
    test sets have been scored."""
    if any(p.exists() for p in scored):
        raise SystemExit("the test set has been scored; the cut-off may not change now")
    rows = list(read_manifest().values()) if listed is None else listed
    if any(r["split"] == "test" for r in rows):
        raise SystemExit("test images are already listed in the manifest: the head and the "
                         "cut-off may not change now")


def latest_attempt(gate_sha256: str, root: Path = OUT) -> dict:
    """The newest attempt made with this head and model."""
    for path in sorted(root.glob("*/results.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("gate_sha256") == gate_sha256:
            return data
    raise SystemExit("no attempt with this head: run without --freeze first")


def git_commit() -> str | None:
    """The commit the working tree is on (read only), or None outside a repository."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def provenance() -> dict:
    """What the end-to-end numbers depended on besides the images."""
    from ml.tools.gate_species import cache_key, threshold

    s = load_settings()
    return {"open_set_threshold": threshold(), "species_cache_key": cache_key(),
            "checkpoint_dir": s.checkpoint_dir.as_posix(),
            "cv_folds": "GroupKFold(5), deterministic; held-out categories for non-plant",
            "git_commit": git_commit()}


def verify_frozen(config_path: Path) -> dict:
    """Recompute the frozen cut-off from the head and the validation leaves and check it, and the
    validation split, against `gate_frozen.json`. Returns the frozen record; exits on a mismatch."""
    config = GateConfig.load(config_path)
    path = frozen_path(config_path)
    if not path.exists():
        raise SystemExit("the gate is not frozen")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen.get("gate_sha256") != config.sha256():
        raise SystemExit("gate_frozen.json belongs to another head or model")
    val_file = load_settings().checkpoint_dir / "split_val.csv"
    if hashlib.sha256(val_file.read_bytes()).hexdigest() != frozen["validation"]["split_sha256"]:
        raise SystemExit("the validation split changed since the cut-off was frozen")
    z = np.load(EMB)
    val_paths = set(pd.read_csv(val_file)["src_path"])
    if set(z["path"][z["kind"] == "val_leaf"]) != val_paths:
        raise SystemExit("the cached validation features are not those of the validation split")
    head = Head.load(config.head_path)
    t = cutoff(head.probabilities(z["feats"][z["kind"] == "val_leaf"])["leaf"])
    if abs(t - float(frozen["t_leaf"])) > 1e-9:
        raise SystemExit(f"frozen t_leaf {frozen['t_leaf']} differs from the one recomputed "
                         f"from the head and the validation leaves ({t})")
    return frozen


def passes(e2e: dict) -> dict:
    """The researcher's rule for choosing a weight (docs/PLAN.md, Phase 5)."""
    other, xray = e2e["other"], e2e["medical"]
    return {"no X-ray reaches the species model": xray["reach"] == 0,
            "at most 1% of non-plant images end with a species name":
                other["shown"] <= 0.01 * other["n"]}


def compare(data: Data, weights: Sequence[float]) -> dict:
    """Every weight judged by the cross-validated and the end-to-end numbers; saves no head."""
    from ml.tools.gate_species import species_outcomes, threshold

    paths = [str(p) for p in (*data.natural_path, *data.whole_path, *data.medical_path,
                              *data.other_path)]
    species, thr = species_outcomes(paths), threshold()
    out: dict = {"open_set_threshold": thr, "provenance": provenance(), "weights": {}}
    for w in weights:
        cv, each = cross_validated(data, w)
        e2e = end_to_end(data, each, species, thr)
        rule = passes(e2e)
        head = fit(*data.training(natural_weight=w))
        out["weights"][str(w)] = {
            "cross_validated": cv, "end_to_end": e2e, "rule": rule, "passes": all(rule.values()),
            "natural_accepted": e2e["natural"]["reach"],
            "validation_kept": float(np.mean(
                head.probabilities(data.val)["leaf"] >= leaf_cutoff(head, data)))}
    return out


def main(argv: list[str] | None = None) -> None:
    """Train and propose, or freeze the proposed cut-off."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--natural-weight", type=float, default=1.0,
                    help="weight of the natural-background leaves (1 = as the paper leaves)")
    ap.add_argument("--compare", type=float, nargs="+", metavar="W",
                    help="judge these natural-leaf weights, end to end; saves no head")
    a = ap.parse_args(argv)
    refuse_after_test()
    settings = load_settings()
    config_path = settings.gate_config
    if (settings.checkpoint_dir / "split_val.csv").resolve() != VAL.resolve():
        raise SystemExit("the validation split of the served checkpoint is not the one the "
                         "gate tools use (gate_probe.VAL)")
    if a.freeze:
        config = GateConfig.load(config_path)
        data = latest_attempt(config.sha256())
        rows = [r for r in read_manifest().values() if r["split"] == "dev" and r["set"] != "drop"]
        val_file = settings.checkpoint_dir / "split_val.csv"
        if rows_sha256(rows) != data["development_images_sha256"]:
            raise SystemExit("the development images changed since that attempt: run it again")
        if hashlib.sha256(val_file.read_bytes()).hexdigest() != data["validation"]["split_sha256"]:
            raise SystemExit("the validation split changed since that attempt: run it again")
        frozen_path(config_path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"frozen: t_leaf = {data['t_leaf']:.4f} -> {frozen_path(config_path)}\n"
              "commit that file and the head before downloading the test images")
        return
    rows = [r for r in read_manifest().values() if r["split"] == "dev"]
    if unreviewed := [r["file"] for r in rows if r.get("reviewed") != "yes"]:
        raise SystemExit(f"{len(unreviewed)} development images are not reviewed")
    used = [r for r in rows if r["set"] != "drop"]
    if changed := changed_files(used):
        raise SystemExit(f"listed images are missing or changed: {changed[:3]}")
    if not TRAIN_EMB.exists():
        embed_train()
    embed()  # only images not yet cached are encoded
    data = Data()
    if a.compare:
        result = compare(data, a.compare)
        run = OUT / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_weights")
        run.mkdir(parents=True, exist_ok=True)
        (run / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        print(f"saved in {run}; no head was written")
        return
    head = fit(*data.training(natural_weight=a.natural_weight))
    t_leaf = leaf_cutoff(head, data)
    head.save(config_path.with_name("gate_head.npz"))
    config = GateConfig.load(config_path)
    p_val = head.probabilities(data.val)["leaf"]
    from ml.tools.gate_species import species_outcomes, threshold

    cv, each = cross_validated(data, a.natural_weight)
    every = [str(p) for p in (*data.natural_path, *data.whole_path, *data.medical_path,
                              *data.other_path)]
    e2e = end_to_end(data, each, species_outcomes(every), threshold())
    result = {
        "gate_sha256": config.sha256(), "t_leaf": t_leaf, "keep_target": KEEP, "C": C,
        "natural_weight": a.natural_weight,
        "classes": list(head.classes),
        "training_images": {"paper leaves": len(data.paper),
                            "natural-background leaves": len(data.natural),
                            "whole plants": len(data.whole), "medical": len(data.medical),
                            "other": len(data.other)},
        "validation": {"n": len(data.val), "kept": float(np.mean(p_val >= t_leaf)),
                       "split_sha256": hashlib.sha256(VAL.read_bytes()).hexdigest()},
        "cross_validated": cv, "end_to_end": e2e,
        "development_images_sha256": rows_sha256(used),
    }
    result["provenance"] = provenance()
    result["natural_weight_rule"] = "docs/PLAN.md, Phase 5: rule for choosing the weight"
    run = OUT / datetime.now().strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    (run / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"not frozen ({run}). If these numbers are acceptable: "
          "python -m ml.tools.gate_calibrate --freeze")


if __name__ == "__main__":
    main()
