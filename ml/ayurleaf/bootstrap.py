"""Group bootstrap 95% intervals for the headline test metrics.

Images of one near-duplicate group are resampled together, so the interval reflects the number of
independent groups, not the number of images. A replicate is a vector of per-image integer weights
(how often the image's group was drawn); every metric is computed from weighted counts, so a
replicate costs a few `bincount` calls and no image is copied.

Definitions match `evaluate.full_metrics`: macro-F1 averages over the classes present in the
(re-weighted) true labels, and the macro AUC is the mean one-vs-rest AUC over the classes that
have both positive and negative weight.

The interval says how much the metric moves when different groups are drawn from this test set.
It does not include split-to-split variance (one fixed split) or training-seed variance (reported
separately as the std over seeds).
"""
from __future__ import annotations

import numpy as np

BOOT_N = 1000
"""Default number of bootstrap replicates."""

BOOT_SEED = 0
"""Fixed bootstrap seed: the interval must not change with the training seed."""

METRICS = ("accuracy", "macro_f1", "auc_macro_ovr")


class _Auc:
    """Weighted one-vs-rest AUC for one class, with the score ordering computed once."""

    def __init__(self, score: np.ndarray, positive: np.ndarray) -> None:
        _, self.inverse = np.unique(score, return_inverse=True)
        self.n_bins = int(self.inverse.max()) + 1 if len(score) else 0
        self.positive = positive

    def __call__(self, w: np.ndarray) -> float:
        """AUC under image weights `w`; NaN when one side has no weight (ties count one half)."""
        pos = np.bincount(self.inverse, weights=w * self.positive, minlength=self.n_bins)
        neg = np.bincount(self.inverse, weights=w * ~self.positive, minlength=self.n_bins)
        wp, wn = pos.sum(), neg.sum()
        if wp <= 0 or wn <= 0:
            return float("nan")
        below = np.cumsum(neg) - neg
        return float((pos * (below + 0.5 * neg)).sum() / (wp * wn))


class WeightedMetrics:
    """Accuracy, macro-F1 and macro one-vs-rest AUC of fixed predictions under image weights."""

    def __init__(self, y: np.ndarray, probs: np.ndarray) -> None:
        self.y = np.asarray(y, dtype=int)
        self.pred = np.asarray(probs).argmax(1)
        self.n_classes = np.asarray(probs).shape[1]
        self.hit = self.pred == self.y
        self.aucs = {c: _Auc(probs[:, c], self.y == c) for c in np.unique(self.y)}

    def __call__(self, w: np.ndarray) -> dict[str, float]:
        """The three metrics for image weights `w` (all ones = the plain metrics)."""
        total = w.sum()
        if total <= 0:
            return dict.fromkeys(METRICS, float("nan"))
        k = self.n_classes
        true_w = np.bincount(self.y, weights=w, minlength=k)
        pred_w = np.bincount(self.pred, weights=w, minlength=k)
        tp = np.bincount(self.y, weights=w * self.hit, minlength=k)
        present = true_w > 0
        f1 = 2 * tp[present] / (true_w[present] + pred_w[present])
        auc = [a for c, f in self.aucs.items() if true_w[c] > 0 for a in [f(w)] if a == a]
        return {"accuracy": float((w * self.hit).sum() / total), "macro_f1": float(f1.mean()),
                "auc_macro_ovr": float(np.mean(auc)) if auc else float("nan")}


def group_bootstrap(y: np.ndarray, probs: np.ndarray, group: np.ndarray, n_boot: int = BOOT_N,
                    seed: int = BOOT_SEED) -> dict:
    """Point estimates and group-bootstrap 95% intervals (2.5 / 97.5 percentiles).

    `group` holds one id per image. Returns, per metric in `METRICS`, ``[low, high]`` under
    ``ci95``, plus the point estimates, the number of groups and the replicate count. Needs at
    least two groups; with fewer the intervals are NaN.
    """
    metrics = WeightedMetrics(y, probs)
    point = metrics(np.ones(len(metrics.y)))
    _, gidx = np.unique(np.asarray(group), return_inverse=True)
    n_groups = int(gidx.max()) + 1 if len(gidx) else 0
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in METRICS}
    if n_groups >= 2:
        for _ in range(n_boot):
            counts = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
            for m, v in metrics(counts[gidx].astype(float)).items():
                draws[m].append(v)
    nan = float("nan")
    ci = {m: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
          if v and not np.isnan(v).all() else [nan, nan] for m, v in draws.items()}
    return {"point": point, "ci95": ci, "n_groups": n_groups, "n_boot": n_boot, "seed": seed}
