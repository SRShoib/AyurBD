"""Max-softmax open-set results for finished AyurLeaf-ProtoNet runs.

`results.json` of a ProtoNet run holds the max-cosine and energy scores only. The baselines are
scored by max softmax, so a comparison with them needs the same score for the proposed model.
This reads the saved `val_`, `test_` and `unknown_predictions.npz` (`probs`) of each run and
writes `openset_softmax.json` next to its `results.json`. The threshold comes from the validation
images only. Nothing else in the run folder is changed; an `openset_softmax.json` left over from
an earlier run in the same folder is removed when the run no longer gets one.

Usage: python -m ml.tools.openset_softmax --runs runs/final
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ayurleaf.metrics import open_set, pick_threshold

OUT_NAME = "openset_softmax.json"
STATUS_MAIN = "second result, added after the test results were seen (PLAN.md, 2026-12-17)"
STATUS_ROTATION = "co-primary with max cosine, fixed before rotation results (PLAN.md, 2026-12-17)"
STATUS_LODO = "leave-one-dataset-out run: not a planned open-set result"


def max_softmax(path: Path) -> np.ndarray:
    """Highest class probability of every image in a saved prediction file."""
    with np.load(path) as npz:
        return npz["probs"].max(axis=1)


def score_run(run_dir: Path) -> dict | None:
    """Open-set metrics of one run by max softmax.

    Returns None for a run that needs no such file: a linear baseline (max softmax is already in
    its `results.json`), an unfinished run, or a run without unknown images.
    """
    results_path = run_dir / "results.json"
    files = [run_dir / f"{s}_predictions.npz" for s in ("val", "test", "unknown")]
    if not results_path.exists() or not all(f.exists() for f in files):
        return None
    results = json.loads(results_path.read_text(encoding="utf-8"))
    meta = results["meta"]
    if meta.get("arch") != "protonet":
        return None
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    val, test, unknown = (max_softmax(f) for f in files)
    threshold = pick_threshold(val, config["target_tpr"])
    split = str(config.get("split", ""))
    status = (STATUS_ROTATION if "rotation_" in split
              else STATUS_LODO if "lodo_" in split else STATUS_MAIN)
    # seed, best epoch and split hash tie the row to the run it was computed from
    return {"score": "max_softmax", "status": status, "seed": meta.get("seed"),
            "best_epoch": meta.get("best_epoch"),
            "split_sha256": meta.get("provenance", {}).get("split"),
            "n_val": len(val), "n_known": len(test), "n_unknown": len(unknown),
            "target_tpr": config["target_tpr"], **open_set(test, unknown, threshold)}


def main(argv: list[str] | None = None) -> None:
    """Write `openset_softmax.json` for every ProtoNet run found under `--runs`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", default=[Path("runs/final")],
                        help="folders that are searched for runs")
    args = parser.parse_args(argv)
    for root in args.runs:
        for results_path in sorted(root.rglob("results.json")):
            run_dir = results_path.parent
            row = score_run(run_dir)
            if row is None:
                (run_dir / OUT_NAME).unlink(missing_ok=True)   # would describe an older run
                continue
            (run_dir / OUT_NAME).write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"{run_dir.as_posix()}: AUROC {row['auroc']:.4f}, "
                  f"unknown rejected {row['unknown_reject_rate']:.4f}, "
                  f"known accepted {row['known_accept_rate']:.4f}")


if __name__ == "__main__":
    main()
