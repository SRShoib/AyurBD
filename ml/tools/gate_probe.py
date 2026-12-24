"""Try gate prompt sets on validation leaves and development images (never the test set).

    python -m ml.tools.gate_probe embed                          # cache BioCLIP image features once
    python -m ml.tools.gate_probe try prompts.yaml --label v1    # score a prompt set, both rules
    python -m ml.tools.gate_probe embed-train                     # features of training leaves
    python -m ml.tools.gate_probe linear --label linear          # linear probe, cross-validated

The image features are cached in `runs/gate_probe/embeddings.npz`, so a prompt set (text only) is
scored in seconds. Every attempt is kept in `runs/gate_probe/<label>/results.json`. Prompts and
rules are chosen on these numbers only; the test images are not read by this tool.

A prompt file has the groups `leaf`, `plant`, `other` and `medical`, each a list of prompts. Two
rules are compared. `leaf`: the leaf group's score reaches the cut-off. `margin`: the leaf group's
score minus the best other group's score reaches the cut-off. The cut-off keeps 99 % of the
validation leaves (as `gate_calibrate` does). A photo that is not accepted as a leaf gets the reply
of the best of the other groups: whole plant -> close photo, medical -> medical reply, other ->
not a leaf."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

from ml.tools.gate_images import ROOT, read_manifest

OUT = Path("runs/gate_probe")
EMB = OUT / "embeddings.npz"
GROUPS = ("leaf", "plant", "other", "medical")
KEEP = 0.99
MODEL = "hf-hub:imageomics/bioclip"
CACHE = "model_cache/hf/hub"
VAL = Path("runs/final/proto_aug_s1/split_val.csv")


def _model(device: str):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, cache_dir=CACHE)
    return model.to(device).eval(), preprocess, open_clip.get_tokenizer(MODEL, cache_dir=CACHE)


def development_items() -> list[tuple[str, str, str, str, str]]:
    """(path, kind, set, category, taxon or class) of the validation leaves and of every reviewed
    development image that was not dropped."""
    val = pd.read_csv(VAL)
    items = [(p, "val_leaf", "leaf", "", "") for p in val["src_path"]]
    for r in read_manifest().values():
        if r["split"] == "dev" and r["reviewed"] == "yes" and r["set"] != "drop":
            kind = {"non_plant": "dev_non_plant", "whole_plant": "dev_whole_plant",
                    "leaf": "dev_leaf"}[r["set"]]
            items.append(((ROOT / r["file"]).as_posix(), kind, r["set"], r["category"],
                          r["class_or_taxon"]))
    return items


def embed() -> None:
    """Image features of every validation leaf photo and every reviewed development image. Images
    already in the cache are kept; only new ones are encoded."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, _ = _model(device)
    items = development_items()
    cached: dict[str, np.ndarray] = {}
    if EMB.exists():
        old = np.load(EMB)
        # caches made before the model name was stored were all made with MODEL
        if "model" not in old.files or str(old["model"]) == MODEL:
            cached = dict(zip(old["path"], old["feats"], strict=True))
    feats = []
    with torch.no_grad():
        for n, (path, *_rest) in enumerate(items, 1):
            if path not in cached:
                with Image.open(path) as im:
                    x = preprocess(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0)
                f = model.encode_image(x.to(device)).float()
                cached[path] = (f / f.norm(dim=-1, keepdim=True))[0].cpu().numpy()
            feats.append(cached[path])
            if n % 500 == 0:
                print(f"{n}/{len(items)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(EMB, model=MODEL, feats=np.stack(feats), path=[i[0] for i in items],
             kind=[i[1] for i in items],
             set=[i[2] for i in items], category=[i[3] for i in items],
             group=[i[4] for i in items])
    print(f"{len(items)} images -> {EMB}")


def embed_train(per_class: int = 100) -> None:
    """Features of up to `per_class` original training photos of each species."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, _ = _model(device)
    t = pd.read_csv(VAL.with_name("split_train.csv"))
    t = t[t["kind"] == "original"]
    t = pd.concat([d.sample(min(len(d), per_class), random_state=0)
                   for _, d in t.groupby("species")])
    feats = []
    with torch.no_grad():
        for path in t["src_path"]:
            with Image.open(path) as im:
                x = preprocess(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0)
            f = model.encode_image(x.to(device)).float()
            feats.append((f / f.norm(dim=-1, keepdim=True))[0].cpu().numpy())
    np.savez(OUT / "train_embeddings.npz", feats=np.stack(feats), path=t["src_path"].to_numpy())
    print(f"{len(t)} training photos -> {OUT / 'train_embeddings.npz'}")


def linear(label: str, c: float = 10.0) -> dict:
    """A linear probe on the BioCLIP features: leaf (training photos) / whole plant / medical /
    other (development images). Every development category is judged by a model that never saw
    it (a held-out category) or, for the X-rays and whole plants, by 5-fold cross-validation. The
    cut-off keeps 99 % of the validation leaves."""
    from collections import Counter

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    z, tr = np.load(EMB), np.load(OUT / "train_embeddings.npz")
    feats, kind, cat = z["feats"], z["kind"], z["category"]
    val, leaves = feats[kind == "val_leaf"], feats[kind == "dev_leaf"]
    wp = feats[kind == "dev_whole_plant"]
    other = (kind == "dev_non_plant") & (cat != "xray")
    xr = feats[(kind == "dev_non_plant") & (cat == "xray")]
    cats = sorted(set(cat[other]))

    def fit(parts):
        x = np.vstack([p for p, _ in parts])
        y = np.concatenate([[name] * len(p) for p, name in parts])
        return LogisticRegression(C=c, max_iter=2000, class_weight="balanced").fit(x, y)

    def reply(m, x, t):
        p, classes = m.predict_proba(x), list(m.classes_)
        rest = [k for k in classes if k != "leaf"]
        best = np.array(rest)[p[:, [classes.index(k) for k in rest]].argmax(1)]
        return np.where(p[:, classes.index("leaf")] >= t, "leaf", best)

    def cut(m):
        return cutoff(m.predict_proba(val)[:, list(m.classes_).index("leaf")])

    def others(skip=None):
        return [(feats[other & (cat == d)], "other") for d in cats if d != skip]

    base = [(tr["feats"], "leaf")]
    result: dict = {"label": label, "C": c, "train_leaves": int(len(tr["feats"]))}
    show = {}
    for d in cats:
        m = fit(base + [(wp, "whole_plant"), (xr, "medical")] + others(d))
        show[f"{d} (held-out category)"] = reply(m, feats[other & (cat == d)], cut(m))
    m = fit(base + [(xr, "medical")] + others())
    show["whole plants (held out)"] = reply(m, wp, cut(m))
    show["iNaturalist leaves (7)"] = reply(m, leaves, cut(m))
    show["validation leaves"] = reply(m, val, cut(m))
    for name, x in (("X-rays (5-fold)", xr), ("whole plants (5-fold)", wp)):
        out = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(x, np.zeros(len(x))):
            parts = base + [(wp if x is xr else wp[a], "whole_plant"),
                            (xr if x is wp else xr[a], "medical")] + others()
            m = fit(parts)
            out += list(reply(m, x[b], cut(m)))
        show[name] = np.array(out)
    result["replies"] = {k: dict(Counter(map(str, v))) | {"n": int(len(v))}
                         for k, v in show.items()}
    run = OUT / label
    run.mkdir(parents=True, exist_ok=True)
    (run / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for k, v in result["replies"].items():
        print(f"  {k:32s} {v}")
    return result


def text_features(prompts: dict[str, list[str]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(text features, logit scale, group of each prompt)."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, tokenizer = _model(device)
    flat = [(p, g) for g in GROUPS for p in prompts[g]]
    with torch.no_grad():
        t = model.encode_text(tokenizer([p for p, _ in flat]).to(device)).float()
        t = t / t.norm(dim=-1, keepdim=True)
        scale = float(model.logit_scale.exp())
    return t.cpu().numpy(), np.array(scale), [g for _, g in flat]


def group_scores(feats: np.ndarray, text: np.ndarray, scale: np.ndarray,
                 groups: list[str]) -> dict[str, np.ndarray]:
    """Per image: the highest softmax probability among each group's prompts."""
    logits = scale * feats @ text.T
    e = np.exp(logits - logits.max(1, keepdims=True))
    probs = e / e.sum(1, keepdims=True)
    return {g: probs[:, [i for i, x in enumerate(groups) if x == g]].max(1) for g in GROUPS}


def cutoff(values: np.ndarray, keep: float = KEEP) -> float:
    """The highest value that at least `keep` of the values reach."""
    v = np.sort(values)
    return float(v[int(np.floor(v.size * (1 - keep) + 1e-9))])


def replies(s: dict[str, np.ndarray], rule: str, t: float) -> np.ndarray:
    """leaf | whole_plant | medical | not_leaf for every image."""
    others = np.stack([s["plant"], s["medical"], s["other"]])
    stat = s["leaf"] if rule == "leaf" else s["leaf"] - others.max(0)
    best = np.array(["whole_plant", "medical", "not_leaf"])[others.argmax(0)]
    return np.where(stat >= t, "leaf", best)


def evaluate(prompts: dict[str, list[str]]) -> dict:
    """Both rules on the cached images."""
    z = np.load(EMB)
    text, scale, groups = text_features(prompts)
    s = group_scores(z["feats"], text, scale, groups)
    kind, cat = z["kind"], z["category"]
    out = {}
    for rule in ("leaf", "margin"):
        stat = s["leaf"] if rule == "leaf" else s["leaf"] - np.stack(
            [s["plant"], s["medical"], s["other"]]).max(0)
        t = cutoff(stat[kind == "val_leaf"])
        r = replies(s, rule, t)
        val = r[kind == "val_leaf"]
        xray = r[(kind == "dev_non_plant") & (cat == "xray")]
        rest = (kind == "dev_non_plant") & (cat != "xray")
        out[rule] = {
            "t": t,
            "val_leaves": {"n": int(val.size), **{k: int((val == k).sum()) for k in
                                                   ("leaf", "whole_plant", "medical", "not_leaf")}},
            "dev_xray": {"n": int(xray.size), **{k: int((xray == k).sum()) for k in
                                                 ("leaf", "whole_plant", "medical", "not_leaf")}},
            "dev_other_non_plant": {"n": int(rest.sum()), **{k: int((r[rest] == k).sum()) for k in
                                    ("leaf", "whole_plant", "medical", "not_leaf")}},
            "dev_whole_plant": {"n": int((kind == "dev_whole_plant").sum()),
                                **{k: int((r[kind == "dev_whole_plant"] == k).sum()) for k in
                                   ("leaf", "whole_plant", "medical", "not_leaf")}},
            "dev_leaf": {"n": int((kind == "dev_leaf").sum()),
                         **{k: int((r[kind == "dev_leaf"] == k).sum()) for k in
                            ("leaf", "whole_plant", "medical", "not_leaf")}},
            "by_category": {c: {k: int((r[(rest) & (cat == c)] == k).sum()) for k in
                                ("leaf", "whole_plant", "medical", "not_leaf")}
                            for c in sorted(set(cat[rest]))},
        }
    return out


def main(argv: list[str] | None = None) -> None:
    """embed | try <prompts.yaml> --label NAME."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["embed", "embed-train", "try", "linear"])
    ap.add_argument("prompts", nargs="?", type=Path)
    ap.add_argument("--label", default="attempt")
    a = ap.parse_args(argv)
    if a.step == "embed":
        embed()
        return
    if a.step == "embed-train":
        embed_train()
        return
    if a.step == "linear":
        linear(a.label)
        return
    prompts = yaml.safe_load(a.prompts.read_text(encoding="utf-8"))["prompts"]
    result = {"label": a.label, "prompts": prompts, "rules": evaluate(prompts)}
    run = OUT / a.label
    run.mkdir(parents=True, exist_ok=True)
    (run / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for rule, v in result["rules"].items():
        print(f"[{rule}] cut-off {v['t']:.4f}")
        for k in ("val_leaves", "dev_xray", "dev_other_non_plant", "dev_whole_plant", "dev_leaf"):
            print(f"  {k:20s} {v[k]}")
        print("  by category:", v["by_category"])


if __name__ == "__main__":
    main()
