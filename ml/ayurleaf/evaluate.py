"""Test-set metrics and figures for one finished run.

Everything is computed from the per-image predictions saved by `train` (`test_predictions.npz`)
and the epoch log (`history.json`), so figures and `results.json` numbers come from the same
arrays. Figures are written at 300 dpi.

Colour: two-series curves use the validated categorical slots 1 and 2 (blue, orange); the
confusion matrices use one sequential hue; the 30 one-vs-rest ROC curves are thin neutral lines
with the macro average in the accent colour (a 30-hue categorical legend would be unreadable).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from .bootstrap import BOOT_N, group_bootstrap  # noqa: E402
from .leak import (  # noqa: E402
    CAVEAT_CLASSES,
    MIN_STRICT_PER_CLASS,
    STRICT_THRESHOLD,
    STRICT_THRESHOLD_2,
    dose_response,
)
from .metrics import closed_set  # noqa: E402

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
DPI = 300


def _present(y: np.ndarray) -> list[int]:
    return sorted(int(c) for c in np.unique(y))


def full_metrics(res: dict, class_names: list[str], source_names: list[str] | None = None) -> dict:
    """Accuracy, precision/recall/F1 (macro and weighted), report, confusion matrices, AUC.

    `res` needs `y`, `probs` (N x C) and optionally `source`. The prediction is the argmax of
    `probs`. Macro averages run over the classes present in `y` (on the fixed split that is
    every class). ``auc_macro_ovr`` is the mean one-vs-rest AUC over classes that have both
    positive and negative test images.
    """
    y, probs = np.asarray(res["y"]), np.asarray(res["probs"])
    pred = probs.argmax(1)
    out = closed_set({"y": y, "pred": pred}, class_names)
    labels = list(range(len(class_names)))
    present = _present(y)
    for avg, lab in (("macro", present), ("weighted", labels)):
        p, r, f, _ = precision_recall_fscore_support(
            y, pred, labels=lab, average=avg, zero_division=0)
        out[f"precision_{avg}"] = float(p)
        out[f"recall_{avg}"] = float(r)
        out[f"f1_{avg}"] = float(f)

    cm = np.array(out["confusion_matrix"], dtype=float)
    rows = cm.sum(1, keepdims=True)
    out["confusion_matrix_normalised"] = np.divide(
        cm, rows, out=np.zeros_like(cm), where=rows > 0).round(6).tolist()

    aucs = {}
    for c in present:
        pos = y == c
        if 0 < pos.sum() < len(y):
            aucs[class_names[c]] = float(roc_auc_score(pos, probs[:, c]))
    out["auc_per_class"] = aucs
    out["auc_macro_ovr"] = float(np.mean(list(aucs.values()))) if aucs else float("nan")

    if source_names is not None and "source" in res and len(res["source"]):
        src = np.asarray(res["source"])
        out["accuracy_per_source"] = {
            source_names[s]: {"n": int((src == s).sum()),
                              "accuracy": float((pred[src == s] == y[src == s]).mean())}
            for s in sorted(set(src.tolist())) if 0 <= s < len(source_names)
        }
    return out


def _ci(res: dict, n_boot: int) -> dict | None:
    """Group-bootstrap block for `res` (needs `group`); None when it cannot be computed."""
    if n_boot <= 0 or "group" not in res or len(res["y"]) == 0:
        return None
    b = group_bootstrap(res["y"], res["probs"], res["group"], n_boot)
    return {**b["ci95"], "n_groups": b["n_groups"], "n_boot": b["n_boot"], "seed": b["seed"]}


def strict_clean_metrics(res: dict, class_names: list[str],
                         threshold: float = STRICT_THRESHOLD,
                         min_per_class: int = MIN_STRICT_PER_CLASS, n_boot: int = 0) -> dict:
    """Accuracy, macro-F1 and AUC on the test images with `leak_sim` below `threshold`.

    `res` is the test prediction dict including `leak_sim` (similarity of each image to its
    nearest train image; NaN is an error). Macro averages run over the classes present in the
    subset, so the result also gives `n_per_class` and `same_classes`: the same three metrics on
    the whole test set restricted to those classes, for a like-for-like comparison.

    `per_class` holds accuracy (recall), precision and F1 only for classes with at least
    `min_per_class` images at this cut; the others are listed under `per_class_omitted` with
    their counts. Classes in `CAVEAT_CLASSES` carry their caveat. With `n_boot` > 0 and a
    `group` array in `res`, `ci95` gives group-bootstrap intervals over the subset's groups.
    """
    sim = np.asarray(res["leak_sim"], dtype=float)
    if np.isnan(sim).any():
        raise ValueError("leak_sim has NaN values; the split file must give every test image one")
    keep = sim < threshold
    out = {"threshold": threshold, "n": int(keep.sum()), "n_removed": int((~keep).sum()),
           "min_per_class": min_per_class}
    if not keep.any():
        nan = float("nan")
        return {**out, "classes_present": 0, "accuracy": nan, "macro_f1": nan,
                "auc_macro_ovr": nan, "n_per_class": {}, "same_classes": {}, "per_class": {},
                "per_class_omitted": {}, "ci95": None}
    sub = {k: np.asarray(v)[keep] for k, v in res.items() if len(v) == len(sim)}
    m = full_metrics(sub, class_names)
    present = _present(sub["y"])
    same = np.isin(np.asarray(res["y"]), present)
    full = full_metrics({k: np.asarray(v)[same] for k, v in res.items() if len(v) == len(sim)},
                        class_names)
    counts = {c: int((sub["y"] == c).sum()) for c in present}
    big = [c for c in present if counts[c] >= min_per_class]
    per_class: dict = {}
    if big:
        pred = sub["probs"].argmax(1)
        p, r, f, _ = precision_recall_fscore_support(
            sub["y"], pred, labels=big, average=None, zero_division=0)
        for c, pi, ri, fi in zip(big, p, r, f, strict=True):
            row = {"n": counts[c], "accuracy": float(ri), "precision": float(pi), "f1": float(fi)}
            if "group" in sub:                    # images of one group are not independent
                row["n_groups"] = int(len(np.unique(sub["group"][sub["y"] == c])))
            if class_names[c] in CAVEAT_CLASSES:
                row["caveat"] = CAVEAT_CLASSES[class_names[c]]
            per_class[class_names[c]] = row
    return {**out, "classes_present": len(present), "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"], "auc_macro_ovr": m["auc_macro_ovr"],
            "n_per_class": {class_names[c]: counts[c] for c in present},
            "same_classes": {"n": int(same.sum()), "accuracy": full["accuracy"],
                             "macro_f1": full["macro_f1"], "auc_macro_ovr": full["auc_macro_ovr"]},
            "per_class": per_class,
            "per_class_omitted": {class_names[c]: counts[c] for c in present
                                  if counts[c] < min_per_class},
            "ci95": _ci(sub, n_boot)}


def plot_similarity_curve(rows: list[dict], out_dir: Path) -> Path:
    """Accuracy by similarity to the nearest train image (clean test bins + dropped images)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    labels, vals, ns = [], [], []
    for r in rows:
        lo, hi = r["lo"], r["hi"]
        if lo == 0:
            labels.append(f"< {hi:g}")
        elif hi is None:
            labels.append("\n".join([f">= {lo:g}", "(dropped)"]))
        else:
            labels.append(f"{lo:g} - {hi:g}")
        vals.append(np.nan if r["accuracy"] is None else r["accuracy"])
        ns.append(r["n"])
    colours = [ORANGE if r["hi"] is None else BLUE for r in rows]
    bars = ax.bar(range(len(rows)), np.nan_to_num(vals), color=colours, edgecolor="white",
                  linewidth=1.5, width=0.7)
    for b, v, n in zip(bars, vals, ns, strict=True):
        txt = "no images" if np.isnan(v) else "\n".join([f"{v:.3f}", f"n = {n}"])
        ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + 0.01, txt,
                ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(rows)), labels, fontsize=9, color=INK)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Similarity to the nearest train image", color=INK)
    ax.set_ylabel("Accuracy", color=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    path = out_dir / "accuracy_by_similarity.png"
    _finish(fig, path)
    return path


def _finish(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_curves(history: list[dict], out_dir: Path) -> list[Path]:
    """Train vs validation accuracy and loss per epoch (two figures)."""
    ep = [h["epoch"] for h in history]
    made = []
    for name, tr, va, ylabel in (
        ("accuracy_curves", "train_acc", "val_acc", "Accuracy"),
        ("loss_curves", "train_loss", "val_loss", "Cross-entropy loss"),
    ):
        if not history or tr not in history[0] or va not in history[0]:
            continue
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        ax.plot(ep, [h[tr] for h in history], color=BLUE, lw=2, label="Train")
        ax.plot(ep, [h[va] for h in history], color=ORANGE, lw=2, label="Validation")
        ax.set_xlabel("Epoch", color=INK)
        ax.set_ylabel(ylabel, color=INK)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.text(0.01, -0.02, "Train: running average in training mode on resampled batches; "
                 "validation: deterministic evaluation.", fontsize=6.5, color=INK2)
        path = out_dir / f"{name}.png"
        _finish(fig, path)
        made.append(path)
    return made


def plot_confusion(cm: list[list[float]], class_names: list[str], out_dir: Path,
                   normalised: bool) -> Path:
    """Confusion matrix as a one-hue heat map; cells hold counts or row fractions."""
    m = np.array(cm, dtype=float)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1.0 if normalised else None)
    ax.set_xticks(range(n), class_names, rotation=90, fontsize=6.5)
    ax.set_yticks(range(n), class_names, fontsize=6.5)
    ax.set_xlabel("Predicted species", color=INK)
    ax.set_ylabel("True species", color=INK)
    for i in range(n):
        for j in range(n):
            v = m[i, j]
            if v > 0 and (not normalised or v >= 0.005):
                dark = v > (0.5 if normalised else m.max() / 2)
                ax.text(j, i, f"{v:.2f}" if normalised else f"{int(v)}", ha="center",
                        va="center", fontsize=4.5, color="white" if dark else INK)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02,
                 label="Fraction of true class" if normalised else "Images")
    path = out_dir / ("confusion_matrix_normalised.png" if normalised else "confusion_matrix.png")
    _finish(fig, path)
    return path


def plot_roc(y: np.ndarray, probs: np.ndarray, class_names: list[str], auc_macro: float,
             out_dir: Path) -> Path:
    """One-vs-rest ROC: thin grey line per class, macro average (interpolated) in blue."""
    grid = np.linspace(0, 1, 501)
    tprs = []
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for c in _present(y):
        pos = y == c
        if not 0 < pos.sum() < len(y):
            continue
        fpr, tpr, _ = roc_curve(pos, probs[:, c])
        tprs.append(np.interp(grid, fpr, tpr))
        ax.plot(fpr, tpr, color=GREY, lw=0.7, alpha=0.9)
    ax.plot(grid, np.mean(tprs, axis=0), color=BLUE, lw=2.4,
            label=f"Macro average (AUC = {auc_macro:.4f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
    ax.plot([], [], color=GREY, lw=0.9, label=f"{len(tprs)} one-vs-rest class curves")
    ax.set_xlabel("False positive rate", color=INK)
    ax.set_ylabel("True positive rate", color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(color="#eeeeee", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    path = out_dir / "roc_ovr.png"
    _finish(fig, path)
    return path


def evaluate_run(run_dir: str | Path, fig_root: str | Path = "reports/figures/phase3",
                 source_names: list[str] | None = None, figures: bool = True,
                 n_boot: int = BOOT_N) -> dict:
    """Compute test metrics for a finished run, update its `results.json`, draw the figures.

    Reads `test_predictions.npz`, `history.json` and `class_names.json` from `run_dir`.
    Figures go to `<fig_root>/<run dir name>/`. Returns the test metrics dict.

    When the predictions carry `group` ids, the headline metrics get group-bootstrap 95%
    intervals (`ci95`, `n_boot` replicates; 0 switches them off). When they carry `leak_sim`,
    the strict-clean results at 0.95 (`strict_clean`) and 0.97 (`strict_clean_097`) are added;
    both are co-primary with the full-test numbers.
    """
    run = Path(run_dir)
    npz = np.load(run / "test_predictions.npz")
    res = {k: npz[k] for k in npz.files}
    class_names = json.loads((run / "class_names.json").read_text(encoding="utf-8"))
    metrics = full_metrics(res, class_names, source_names)
    curve = None
    metrics["ci95"] = _ci(res, n_boot)
    metrics["caveats"] = {c: CAVEAT_CLASSES[c] for c in class_names if c in CAVEAT_CLASSES}
    if "leak_sim" in res:
        metrics["strict_clean"] = strict_clean_metrics(
            res, class_names, STRICT_THRESHOLD, n_boot=n_boot)
        metrics["strict_clean_097"] = strict_clean_metrics(
            res, class_names, STRICT_THRESHOLD_2, n_boot=n_boot)
        sim = np.asarray(res["leak_sim"], dtype=float)
        correct = res["probs"].argmax(1) == res["y"]
        leak_file = run / "leak_predictions.npz"
        if leak_file.exists():                   # the dropped images form the top bin
            lk = np.load(leak_file)
            if "leak_sim" in lk.files:
                sim = np.r_[sim, lk["leak_sim"]]
                correct = np.r_[correct, lk["pred"] == lk["y"]]
        curve = metrics["accuracy_by_similarity"] = dose_response(sim, correct)

    results_path = run / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    results["test"] = metrics
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if not figures:
        return metrics
    fig_dir = Path(fig_root) / run.name
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    plot_curves(history, fig_dir)
    plot_confusion(metrics["confusion_matrix"], class_names, fig_dir, normalised=False)
    plot_confusion(metrics["confusion_matrix_normalised"], class_names, fig_dir, normalised=True)
    plot_roc(res["y"], res["probs"], class_names, metrics["auc_macro_ovr"], fig_dir)
    if curve:
        plot_similarity_curve(curve, fig_dir)
    return metrics
