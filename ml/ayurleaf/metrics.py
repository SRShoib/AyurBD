"""Prediction collection, closed-set metrics and open-set metrics."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)


@torch.no_grad()
def collect(model, loader, device, amp: bool = True) -> dict[str, np.ndarray]:
    model.eval()
    ys, preds, maxcos, energy = [], [], [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out = model(x)
        cos = out["cos"].float()
        logits = out["logits"].float()
        ys.append(y.numpy())
        preds.append(cos.argmax(1).cpu().numpy())
        maxcos.append(cos.max(1).values.cpu().numpy())
        energy.append(torch.logsumexp(logits, dim=1).cpu().numpy())  # higher = more "known"
    if not ys:
        return {k: np.array([]) for k in ("y", "pred", "maxcos", "energy")}
    return {"y": np.concatenate(ys), "pred": np.concatenate(preds),
            "maxcos": np.concatenate(maxcos), "energy": np.concatenate(energy)}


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
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=present, zero_division=0)),
        "macro_f1_all_classes": float(
            f1_score(y, p, average="macro", labels=labels, zero_division=0)
        ),
        "classes_present": [class_names[c] for c in present],
        "weighted_f1": float(f1_score(y, p, average="weighted", labels=labels, zero_division=0)),
        "report": classification_report(y, p, labels=labels, target_names=class_names,
                                        output_dict=True, zero_division=0),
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
