"""Leakage sensitivity numbers for the final test evaluation (descriptive, never used to choose
anything).

Val/test images whose nearest train image is a near copy (cosine >= 0.98) are marked
`dropped_leak` and scored separately. Three views of what leakage would have done:

- `strict-clean` metrics (`evaluate.strict_clean_metrics`): accuracy, macro-F1 and AUC on the test
  images below `STRICT_THRESHOLD`.
- `dose_response`: accuracy of the clean test images by similarity to their nearest train image,
  plus the dropped images as the top bin.
- `matched_comparison`: accuracy on the dropped images against a reference test accuracy re-weighted
  to the same class mix (the dropped images come from a few classes), with group-bootstrap 95 %
  intervals (images of one near-duplicate group are resampled together).
- the clean test accuracy without the images that share a group with a dropped image (the
  per-group drop variant).
"""
from __future__ import annotations

import numpy as np

STRICT_THRESHOLD = 0.95
"""Strict-clean test set: test images whose nearest train image (symmetric, flips/rotations,
DINOv2) is below this similarity."""

STRICT_THRESHOLD_2 = 0.97
"""Second, looser strict cut reported next to `STRICT_THRESHOLD`."""

MIN_STRICT_PER_CLASS = 30
"""Per-class strict-clean results are reported only for classes with at least this many images
at that cut (smaller counts give accuracies that mean little)."""

CAVEAT_CLASSES = {
    "Eclipta prostrata": "unusually large test share (about 42% of its images are in test; train "
                         "98 / val 21 / test 88): few train groups, so read with caution",
    "Stephania japonica": "unusually large test share (about 25% of its images are in test): "
                          "read with caution",
}
"""Classes whose per-class results carry a caveat (documented split outliers)."""

EDGES = (0.0, 0.90, 0.95, 0.975, 0.98)
"""Lower bin edges of the similarity bins; the last bin starts at the drop threshold."""


def dose_response(sim: np.ndarray, correct: np.ndarray, edges: tuple[float, ...] = EDGES,
                  ) -> list[dict]:
    """Accuracy per similarity bin. Images with NaN similarity are ignored."""
    ok = ~np.isnan(sim)
    sim, correct = sim[ok], correct[ok].astype(float)
    hi = (*edges[1:], np.inf)
    rows = []
    for lo, up in zip(edges, hi, strict=True):
        m = (sim >= lo) & (sim < up)
        rows.append({"lo": lo, "hi": None if np.isinf(up) else up, "n": int(m.sum()),
                     "accuracy": float(correct[m].mean()) if m.any() else None})
    return rows


LEAK_BOOT_SEED = 0
"""Fixed bootstrap seed: the interval must not change with the training seed."""


def _group_table(index: np.ndarray, classes: np.ndarray, correct: np.ndarray, n_groups: int,
                 n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-group, per-class counts of correct predictions and of images: [G, C] each."""
    hit = np.zeros((n_groups, n_classes))
    tot = np.zeros_like(hit)
    np.add.at(hit, (index, classes), correct.astype(float))
    np.add.at(tot, (index, classes), 1.0)
    return hit, tot


def matched_comparison(leak: dict, clean: dict, n_classes: int, n_boot: int = 1000,
                       seed: int = LEAK_BOOT_SEED) -> dict:
    """Leak-image accuracy against the class-matched reference accuracy, with bootstrap CIs.

    `leak` and `clean` each hold arrays `y` (class index), `correct` (bool) and `group`. The
    matched reference accuracy weights each class's reference accuracy by that class's share among
    the leak images; leak images of a class with no reference image are left out of the match
    (reported as `leak_images_without_reference`). Groups are resampled with replacement from the
    union of both sets, so a group that holds both leak and reference images moves together.
    """
    groups = np.unique(np.r_[leak["group"], clean["group"]])
    lh, lt = _group_table(np.searchsorted(groups, leak["group"]), leak["y"], leak["correct"],
                          len(groups), n_classes)
    ch, ct = _group_table(np.searchsorted(groups, clean["group"]), clean["y"], clean["correct"],
                          len(groups), n_classes)

    def stat(sel: np.ndarray) -> tuple[float, float]:
        lhit, ltot = lh[sel].sum(axis=0), lt[sel].sum(axis=0)
        chit, ctot = ch[sel].sum(axis=0), ct[sel].sum(axis=0)
        acc_c = np.divide(chit, ctot, out=np.zeros_like(chit), where=ctot > 0)
        w = np.where(ctot > 0, ltot, 0.0)
        matched = float((w * acc_c).sum() / w.sum()) if w.sum() > 0 else float("nan")
        return (float(lhit.sum() / ltot.sum()) if ltot.sum() > 0 else float("nan")), matched

    everything = np.arange(len(groups))
    point = stat(everything)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.integers(0, len(groups), len(groups))) for _ in range(n_boot)])
    diff = boots[:, 0] - boots[:, 1]

    def q(a: np.ndarray) -> list[float]:
        return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]

    ltot_all, ctot_all = lt.sum(axis=0), ct.sum(axis=0)
    missing = ltot_all > 0
    missing &= ctot_all == 0
    return {"n_leak": int(len(leak["y"])), "n_leak_groups": int((lt.sum(axis=1) > 0).sum()),
            "n_reference": int(len(clean["y"])), "leak_accuracy": point[0],
            "leak_accuracy_ci95": q(boots[:, 0]), "reference_matched_accuracy": point[1],
            "reference_matched_accuracy_ci95": q(boots[:, 1]), "difference": point[0] - point[1],
            "difference_ci95": q(diff),
            "classes_without_reference": [int(c) for c in np.flatnonzero(missing)],
            "leak_images_without_reference": int(ltot_all[missing].sum()),
            "n_boot": n_boot, "seed": seed}
