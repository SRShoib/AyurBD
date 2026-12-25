"""The gate and open-set test, run once with the frozen cut-off.

    python -m ml.tools.gate_eval --dry-run-dev   # the same path on development images, first
    python -m ml.tools.gate_eval                 # the test sets, once

Every image goes through the served identification steps (gate, preprocessing, coverage, model,
threshold; not the upload's file checks). Sets: non-plant images; leaves of plants outside the
model's classes and the knowledge base; whole-plant and flower photos; and the known-species
leaves of the main test split, without which a gate that rejects everything would score full
marks. Writes `runs/gate_eval/results.json` and `reports/tables/phase5/gate.md`."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from backend.app.plant.flow import Outcome, PlantService
from backend.app.plant.gate import GateConfig, frozen_path, load_gate
from backend.app.plant.preprocessing import Preprocessor
from backend.app.settings import Settings, load_settings
from ml.tools.gate_images import (
    ROOT,
    changed_files,
    load_sources,
    read_manifest,
    rows_sha256,
)

OUT = Path("runs/gate_eval")
DRY_OUT = Path("runs/gate_eval_dry")
STARTED = OUT / "STARTED"
TABLE = Path("reports/tables/phase5/gate.md")
STATUSES = ("close_photo", "not_leaf", "medical_image", "leaf_unclear", "unknown_plant",
            "identified")
IMAGE_SETS = ("non_plant", "leaf", "whole_plant")
SET_NAMES = {"non_plant": "not a plant", "leaf": "leaf of a plant the app does not know",
             "whole_plant": "whole plant or flower", "known": "known-species test leaf"}
BOOT_N = 1000


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of k out of n."""
    if n == 0:
        return (0.0, 1.0)
    p, z2 = k / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(k: int, n: int) -> dict:
    """A count with its share and interval."""
    low, high = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": [low, high]}


def group_interval(hit: Sequence[bool], group: Sequence, n_boot: int = BOOT_N,
                   seed: int = 0) -> list[float]:
    """95 % interval of a share when near-copy images are resampled together."""
    _, index = np.unique(np.asarray(group), return_inverse=True)
    hits = np.bincount(index, weights=np.asarray(hit, dtype=float))
    sizes = np.bincount(index).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(sizes), (n_boot, len(sizes)))
    shares = hits[draws].sum(1) / sizes[draws].sum(1)
    return [float(np.percentile(shares, 2.5)), float(np.percentile(shares, 97.5))]


def summarise(statuses: Sequence[str]) -> dict:
    """How many of a set got each reply, how many were stopped, and where."""
    counts, n = Counter(statuses), len(statuses)
    by_gate = (counts.get("close_photo", 0) + counts.get("not_leaf", 0)
               + counts.get("medical_image", 0))
    by_coverage = counts.get("leaf_unclear", 0)
    reached = n - by_gate - by_coverage
    return {"n": n, **{s: rate(counts.get(s, 0), n) for s in STATUSES},
            "stopped": rate(n - counts.get("identified", 0), n),
            "stages": {"gate": rate(by_gate, n),
                       "coverage_of_gate_passed": rate(by_coverage, n - by_gate),
                       "threshold_of_reached_model": rate(counts.get("unknown_plant", 0),
                                                          reached)}}


def by_category(predictions: Sequence[dict], category: dict[str, str]) -> dict:
    """The non-plant replies summarised per category of the manifest."""
    statuses: dict[str, list[str]] = {}
    for row in predictions:
        statuses.setdefault(category[row["file"]], []).append(row["status"])
    return {name: summarise(statuses[name]) for name in sorted(statuses)}


def xray_replies(statuses: Sequence[str]) -> dict:
    """What the X-rays and scans got: the right reply, another rejection, or through the gate."""
    n, c = len(statuses), Counter(statuses)
    gate = c.get("medical_image", 0) + c.get("not_leaf", 0) + c.get("close_photo", 0)
    return {"medical_reply": rate(c.get("medical_image", 0), n),
            "not_a_leaf": rate(c.get("not_leaf", 0), n),
            "close_photo": rate(c.get("close_photo", 0), n),
            "reached_species_model": rate(n - gate, n),
            "given_a_species": rate(c.get("identified", 0), n)}


def select_test(rows: list[dict], targets: dict, accept_shortfall: bool
                ) -> tuple[dict[str, list[dict]], dict]:
    """The reviewed test rows per set, and the counts against the targets. Refuses a set that
    is empty or partly reviewed, and one under its target unless that is accepted."""
    test = [r for r in rows if r["split"] == "test"]
    if unreviewed := [r["file"] for r in test if r.get("reviewed") != "yes"]:
        raise SystemExit(f"{len(unreviewed)} test images are not reviewed, e.g. {unreviewed[:3]}")
    sets = {name: [r for r in test if r["set"] == name] for name in IMAGE_SETS}
    counts = {name: {"n": len(v), "target": targets[name]} for name, v in sets.items()}
    if empty := [name for name, v in sets.items() if not v]:
        raise SystemExit(f"no test images for {empty}")
    short = {k: v for k, v in counts.items() if v["n"] < v["target"]}
    if short and not accept_shortfall:
        raise SystemExit(f"under target: {short}. Add images, or pass --accept-shortfall "
                         "(it is recorded in the results)")
    return sets, counts


def run_set(identify: Callable[[Image.Image], Outcome], files: Sequence[Path]) -> list[dict]:
    """One row per image: its reply, the gate's leaf score and the model's answer."""
    rows = []
    for n, file in enumerate(files, 1):
        with Image.open(file) as image:
            image.load()
            outcome = identify(image)
        prediction = outcome.prediction or {}
        top = (prediction.get("top_k") or [{}])[0]
        rows.append({"file": Path(file).as_posix(), "status": outcome.status,
                     "leaf_score": outcome.gate_scores["leaf"], "top1": top.get("species"),
                     "prob": prediction.get("score")})
        if n % 200 == 0:
            print(f"{n}/{len(files)}", flush=True)
    return rows


def table(results: dict) -> str:
    """The results as a Markdown table."""
    def cell(x: dict) -> str:
        if x["rate"] is None:
            return "none reached"
        return f"{x['rate']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}] ({x['k']}/{x['n']})"

    present = [(k, v) for k, v in SET_NAMES.items() if k in results["sets"]]
    lines = ["# Leaf gate and open-set test (run once, frozen cut-off)", "",
             f"Cut-off: leaf score >= {results['t_leaf']:.4f}; open-set: max softmax >= "
             f"{results['threshold']:.4f}. The app's open-set score, max softmax, was chosen "
             "after test results had been seen; max cosine remains the main score of the study.",
             "", "95 % intervals: Wilson; for the known-species leaves, a bootstrap over groups "
                 "of near-copies (a bootstrap share of 0 or 1 gets a "
                 "zero-width interval: read it as none or all seen, not as certain).", "",
             "| images | close photo asked | not a leaf | medical reply | leaf unclear | "
             "unknown plant | given a species | stopped in all |",
             "|---|---|---|---|---|---|---|---|"]
    for key, name in present:
        row = results["sets"][key]
        lines.append(f"| {name} | "
                     + " | ".join(cell(row[s]) for s in (*STATUSES, "stopped")) + " |")
    lines += ["", "| images | stopped by the gate | by coverage, of those the gate passed | by "
                  "the threshold, of those the model saw |", "|---|---|---|---|"]
    for key, name in present:
        stages = results["sets"][key]["stages"]
        lines.append(f"| {name} | " + " | ".join(cell(v) for v in stages.values()) + " |")
    if "known_correct" in results:
        lines += ["", f"Known-species test leaves given the right species: "
                      f"{cell(results['known_correct'])}."]
    if results.get("non_plant_by_category"):
        lines += ["", "Images that are not plants, by category (about 20 each, so the intervals "
                      "are wide):", "",
                  "| category | stopped by the gate | stopped in all | given a species |",
                  "|---|---|---|---|"]
        for name, row in results["non_plant_by_category"].items():
            lines.append(f"| {name} | {cell(row['stages']['gate'])} | {cell(row['stopped'])} | "
                         f"{cell(row['identified'])} |")
    if results.get("xray"):
        lines += ["", "X-rays and scans:", "", "| reply | share |", "|---|---|"]
        lines += [f"| {name.replace('_', ' ')} | {cell(value)} |"
                  for name, value in results["xray"].items()]
    lines += ["", "The known-species leaves are the main test split, which was already used to "
                  "evaluate the model and holds near-copies of training images: the share let "
                  "through is probably higher than for new users' photos.",
              "", "The unknown leaves and whole plants are field photos, while most training "
                  "leaves are on plain backgrounds: a rejection may come from the background, "
                  "not from the species."]
    return "\n".join(lines) + "\n"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def committed_clean(paths: Sequence[Path]) -> str:
    """The commit the working tree is on, if `paths` are tracked and unchanged since it. Exits
    otherwise: the frozen gate must be committed before it is scored on the test images."""
    status = subprocess.run(["git", "status", "--porcelain", "--", *map(str, paths)],
                            capture_output=True, text=True, check=True).stdout.strip()
    tracked = subprocess.run(["git", "ls-files", "--", *map(str, paths)], capture_output=True,
                             text=True, check=True).stdout.split()
    if len(tracked) != len(paths):
        raise SystemExit("gate_frozen.json and gate_head.npz must be committed (tracked by git) "
                         "before the test images are scored")
    if status:
        raise SystemExit("commit the frozen gate first (gate_frozen.json, gate_head.npz); git "
                         f"reports changes: {status}")
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def environment(settings: Settings, service: PlantService) -> dict:
    """What decided the numbers, besides the images."""
    config = GateConfig.load(settings.gate_config)
    revision = None
    if config.cache_dir:
        ref = (Path(config.cache_dir)
               / f"models--{config.model.removeprefix('hf-hub:').replace('/', '--')}"
               / "refs" / "main")
        revision = ref.read_text(encoding="utf-8").strip() if ref.exists() else None
    return {"preprocess_run_key": service.preprocessor.run_key,
            "device": service.identifier.device.type, "gate_model_revision": revision,
            "checkpoint_sha256": _sha256(settings.checkpoint_dir / "best.pt"),
            "openset_sha256": _sha256(settings.checkpoint_dir / settings.openset_file),
            "gate_head_sha256": _sha256(config.head_path),
            "gate_frozen_sha256": _sha256(frozen_path(settings.gate_config)),
            "libraries": {n: metadata.version(n) for n in ("torch", "open_clip_torch", "timm")}}


def main(argv: list[str] | None = None) -> None:
    """Score the test sets once, or rehearse on the development images."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run-dev", action="store_true",
                    help="development images and 100 validation leaves; writes to " + str(DRY_OUT))
    ap.add_argument("--accept-shortfall", action="store_true",
                    help="score although a set is under its target")
    a = ap.parse_args(argv)
    settings = load_settings()
    if not a.dry_run_dev and ((OUT / "results.json").exists() or TABLE.exists()):
        raise SystemExit(f"{OUT} or {TABLE} exists: the test set is scored once")
    manifest = list(read_manifest().values())
    if a.dry_run_dev:
        rows = [r for r in manifest if r["split"] == "dev" and r.get("reviewed") == "yes"]
        sets = {name: v for name in IMAGE_SETS if (v := [r for r in rows if r["set"] == name])}
        counts = {}
        known = pd.read_csv(settings.checkpoint_dir / "split_val.csv")
        known = known.sample(min(100, len(known)), random_state=0)
    else:
        sets, counts = select_test(manifest, load_sources()["targets"]["test"],
                                   a.accept_shortfall)
        known = pd.read_csv(settings.checkpoint_dir / "split_test.csv")
    from ml.tools.gate_calibrate import verify_frozen

    verify_frozen(settings.gate_config)  # the cut-off is the one the head and validation give
    commit = None
    if not a.dry_run_dev:
        config = GateConfig.load(settings.gate_config)
        commit = committed_clean([config.head_path, frozen_path(settings.gate_config)])
        if STARTED.exists():
            raise SystemExit(f"{STARTED} exists: a scoring run was started and did not finish; "
                             "look at why before deleting it")
    used = [r for v in sets.values() for r in v]
    if changed := changed_files(used):
        raise SystemExit(f"{len(changed)} listed images are missing or changed: {changed[:3]}")

    from ayurleaf.inference import PlantIdentifier

    gate = load_gate(settings.gate_config, settings.device)  # refuses an unfrozen gate
    identifier = PlantIdentifier(settings.checkpoint_dir / "best.pt", settings.device,
                                 settings.checkpoint_dir / settings.openset_file)
    service = PlantService(gate, Preprocessor(settings.preprocess_config,
                                              settings.preprocess_meta), identifier)
    if not a.dry_run_dev:  # from here on the test images are scored: once
        STARTED.parent.mkdir(parents=True, exist_ok=True)
        STARTED.write_text(json.dumps({"commit": commit, "started": datetime.now().isoformat()}),
                           encoding="utf-8")
    predictions = {name: run_set(service.identify, sorted(ROOT / r["file"] for r in v))
                   for name, v in sets.items()}
    predictions["known"] = run_set(service.identify, [Path(p) for p in known["src_path"]])
    summaries = {k: summarise([r["status"] for r in v]) for k, v in predictions.items()}
    category = {(ROOT / r["file"]).as_posix(): r["category"] for r in sets.get("non_plant", [])}
    for row in predictions.get("non_plant", []):
        row["category"] = category[row["file"]]
    per_category = by_category(predictions.get("non_plant", []), category)
    xray = [r["status"] for r in predictions.get("non_plant", []) if r["category"] == "xray"]
    statuses = [r["status"] for r in predictions["known"]]
    group = known["group"].to_numpy()
    for status in (*STATUSES, "stopped"):
        hit = [s != "identified" if status == "stopped" else s == status for s in statuses]
        summaries["known"][status]["ci95"] = group_interval(hit, group)
    correct = [r["status"] == "identified" and r["top1"] == species
               for r, species in zip(predictions["known"], known["species"], strict=True)]
    known_correct = {**rate(sum(correct), len(correct)), "ci95": group_interval(correct, group)}
    frozen = json.loads(frozen_path(settings.gate_config).read_text(encoding="utf-8"))
    results = {"dry_run_on_dev": a.dry_run_dev, "git_commit": commit, "t_leaf": gate.t_leaf,
               "threshold": identifier.threshold, "model": identifier.info, "gate": frozen,
               "counts_vs_targets": counts, "images_sha256": rows_sha256(used),
               "known_split_sha256": _sha256(settings.checkpoint_dir / (
                   "split_val.csv" if a.dry_run_dev else "split_test.csv")),
               "environment": environment(settings, service), "sets": summaries,
               "known_correct": known_correct, "non_plant_by_category": per_category,
               "xray": xray_replies(xray) if xray else None}
    out = DRY_OUT if a.dry_run_dev else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame([{"set": k, **r} for k, v in predictions.items() for r in v]).to_csv(
        out / "predictions.csv", index=False)
    text = table(results)
    if not a.dry_run_dev:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
