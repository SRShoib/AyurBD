"""Prediction collection, closed-set metrics and open-set metrics."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


@torch.no_grad()
def collect(model, loader, device, amp: bool = True) -> dict[str, np.ndarray]:
    """Run `model` over `loader` and return per-image arrays.

    Keys: ``y`` (label), ``pred`` (argmax of the logits), ``probs`` (softmax, N x C),
    ``maxcos`` (open-set score: max cosine similarity to a prototype for AyurLeaf-ProtoNet, max
    softmax probability for a linear baseline), ``energy`` (logsumexp of the logits, higher =
    more "known"), ``loss`` (mean cross-entropy without label smoothing) and ``source``.
    """
    model.eval()
    ys, preds, probs, maxcos, energy, srcs = [], [], [], [], [], []
    loss_sum, n = 0.0, 0
    for x, y, s in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out = model(x)
        logits = out["logits"].float()
        p = logits.softmax(1)
        score = out["cos"].float().max(1).values if out["cos"] is not None else p.max(1).values
        valid = y >= 0
        if valid.any():
            loss_sum += float(torch.nn.functional.cross_entropy(
                logits[valid.to(logits.device)], y[valid].to(logits.device), reduction="sum"))
            n += int(valid.sum())
        ys.append(y.numpy())
        srcs.append(s.numpy())
        preds.append(logits.argmax(1).cpu().numpy())
        probs.append(p.cpu().numpy())
        maxcos.append(score.cpu().numpy())
        energy.append(torch.logsumexp(logits, dim=1).cpu().numpy())
    if not ys:
        return {k: np.array([]) for k in
                ("y", "pred", "probs", "maxcos", "energy", "source", "loss")}
    return {"y": np.concatenate(ys), "pred": np.concatenate(preds),
            "probs": np.concatenate(probs), "maxcos": np.concatenate(maxcos),
            "energy": np.concatenate(energy), "source": np.concatenate(srcs),
            "loss": np.array(loss_sum / n if n else float("nan"))}


def quick_scores(res: dict) -> tuple[float, float]:
    """(accuracy, macro-F1 over the classes present) from `collect` output; cheap enough to run
    every epoch (no report, no confusion matrix)."""
    y, p = res["y"], res["pred"]
    if len(y) == 0:
        return float("nan"), float("nan")
    present = sorted(int(c) for c in np.unique(y))
    return (float(accuracy_score(y, p)),
            float(f1_score(y, p, average="macro", labels=present, zero_division=0)))


def subset_res(res: dict, mask: np.ndarray) -> dict:
    """Rows of a `collect` result selected by a boolean `mask` (scalars such as ``loss`` are
    dropped: they belong to the whole set)."""
    n = len(mask)
    return {k: v[mask] for k, v in res.items() if getattr(v, "ndim", 0) >= 1 and len(v) == n}


def closed_set(res: dict, class_names: list[str]) -> dict:
    """Accuracy, F1 and confusion matrix.

    ``macro_f1`` averages over the classes present in ``y`` only: a leave-one-dataset-out test
    set covers a few of the training classes, and absent classes would otherwise count as
    F1 = 0. ``macro_f1_all_classes`` (over every training class) is kept for reference. Wrong
    predictions into absent classes still lower the recall of the present classes.
    """
    y, p = res["y"], res["pred"]
    labels = list(range(len(class_names)))
    present = sorted(int(c) for c in np.unique(y))
    if not present:
        nan = float("nan")
        return {"n": 0, "accuracy": nan, "macro_f1": nan, "macro_f1_all_classes": nan,
                "classes_present": [], "weighted_f1": nan, "report": {},
                "confusion_matrix": []}
    report = classification_report(y, p, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    if "macro avg" in report:  # averages over all labels incl. absent ones: not `macro_f1`
        report["macro avg (all labels)"] = report.pop("macro avg")
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=present, zero_division=0)),
        "macro_f1_all_classes": float(
            f1_score(y, p, average="macro", labels=labels, zero_division=0)
        ),
        "classes_present": [class_names[c] for c in present],
        "weighted_f1": float(f1_score(y, p, average="weighted", labels=labels, zero_division=0)),
        "report": report,
        "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
    }


def pick_threshold(known_scores: np.ndarray, target_tpr: float = 0.95) -> float:
    """Score threshold that keeps `target_tpr` of known-class images accepted."""
    return float(np.quantile(known_scores, 1.0 - target_tpr))


def open_set(known_scores: np.ndarray, unknown_scores: np.ndarray, threshold: float) -> dict:
    labels = np.r_[np.ones_like(known_scores), np.zeros_like(unknown_scores)]
    scores = np.r_[known_scores, unknown_scores]
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "fpr_at_tpr": float((unknown_scores >= threshold).mean()),   # unknowns wrongly accepted
        "known_accept_rate": float((known_scores >= threshold).mean()),
        "unknown_reject_rate": float((unknown_scores < threshold).mean()),
        "threshold": threshold,
    }
