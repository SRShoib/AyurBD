"""Phase 3 result tables and McNemar tests, built from the run folders only.

Reads every `results.json` with test results under `--runs`, the `openset_softmax.json` of the
ProtoNet runs, the saved test predictions and, if present, the timing file of
`ml.tools.infer_time` and the background check of `ml.tools.shortcut_check`. Writes CSV and
LaTeX tables, one Markdown digest (`tables.md`) and the classification report (table and figure)
of the best `aug` seed. No number is typed by hand; a missing one is printed as TODO.

McNemar (per test image; exact binomial below 25 discordant images, else chi-square with
continuity correction), Holm-corrected within one test set, in two families:

* `best`: the proposed `aug` seed with the highest validation macro-F1 against every other model;
* `all`: each of the proposed `aug` seeds against every other model (the plan fixed 2026-12-15).

    python -m ml.tools.make_tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest, chi2  # noqa: E402

from ayurleaf.data import file_sha256  # noqa: E402
from ayurleaf.leak import CAVEAT_CLASSES  # noqa: E402
from ml.tools.baselines import BASELINES  # noqa: E402

PROPOSED = "AyurLeaf-ProtoNet"
NAMES = {"resnet50": "ResNet50", "densenet121": "DenseNet121",
         "efficientnetv2_s": "EfficientNetV2-S", "mobilenetv3_large": "MobileNetV3-Large",
         "convnext_t": "ConvNeXt-T", "vit_b16": "ViT-B/16", "swin_t": "Swin-T"}
VARIANTS = ("raw", "pre", "aug")
TEST_SETS = {"full test": None, "strict-clean 0.95": 0.95, "strict-clean 0.97": 0.97}
EXACT_BELOW = 25
TODO = "TODO"
BLOCKS = {"s95": "strict_clean", "s97": "strict_clean_097"}


def model_name(meta: dict) -> str:
    """Display name of the model of a run."""
    if meta["arch"] == "protonet":
        return PROPOSED
    if meta["arch"] == "bioclip_zeroshot":
        return "BioCLIP zero-shot"
    if meta["arch"] == "bioclip_linear":
        return "BioCLIP linear probe"
    by_tag = {tag: NAMES[key] for key, (tag, _) in BASELINES.items()}
    return by_tag[meta["backbone"]]


def load_runs(roots: list[Path]) -> list[dict]:
    """Every finished run under `roots`; refuses legacy splits and unfair epoch selection.

    A run that did not collapse but never reached the epoch from which the best epoch counts would
    be compared under easier conditions than the others (PLAN.md, 2026-12-16).
    """
    runs = []
    for root in roots:
        for file in sorted(Path(root).rglob("results.json")):
            results = json.loads(file.read_text(encoding="utf-8"))
            if "test" not in results:
                continue
            meta, run = results["meta"], file.parent
            if meta.get("legacy_split"):
                raise ValueError(f"{run}: made with the legacy split; it does not belong here")
            if meta.get("selection_window_reached") is False and not meta.get("collapsed"):
                raise ValueError(f"{run}: not collapsed but never reached the selection window")
            soft = run / "openset_softmax.json"
            runs.append({
                "dir": run, "model": model_name(meta), "variant": meta["variant"],
                "seed": meta["seed"], "results": results,
                "softmax": json.loads(soft.read_text(encoding="utf-8")) if soft.exists() else None})
    return runs


def metrics(run: dict) -> dict[str, float]:
    """The closed-set numbers of one run."""
    t = run["results"]["test"]
    out = {"accuracy": t["accuracy"], "macro_f1": t["macro_f1"],
           "weighted_f1": t["weighted_f1"], "macro_auc": t["auc_macro_ovr"]}
    for key, block in (("s95", t["strict_clean"]), ("s97", t["strict_clean_097"])):
        out.update({f"{key}_accuracy": block["accuracy"], f"{key}_macro_f1": block["macro_f1"],
                    f"{key}_macro_auc": block["auc_macro_ovr"]})
    return out


def fmt(values: list[float]) -> str:
    """`mean ± sample std` for several seeds, the plain number for one."""
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}"


def select(runs: list[dict], model: str, variant: str) -> list[dict]:
    """The runs of one model and data variant, by seed."""
    return sorted((r for r in runs if r["model"] == model and r["variant"] == variant),
                  key=lambda r: r["seed"])


def rows_in_order(runs: list[dict]) -> list[tuple[str, str, list[dict]]]:
    """(label, variant, runs): the proposed variants, then the baselines, then BioCLIP."""
    out = [(f"{PROPOSED} ({v})", v, select(runs, PROPOSED, v)) for v in VARIANTS]
    others = [*NAMES.values(), "BioCLIP zero-shot", "BioCLIP linear probe"]
    out += [(m, "aug", select(runs, m, "aug")) for m in others]
    return [row for row in out if row[2]]


def check_complete(runs: list[dict]) -> None:
    """The planned set, or nothing: a missing run would shrink the Holm family unnoticed."""
    seeds = [r["seed"] for r in select(runs, PROPOSED, "aug")]
    problems = [] if seeds == [1, 2, 3] else [f"proposed aug seeds are {seeds}, not 1 2 3"]
    for name in (*NAMES.values(), "BioCLIP zero-shot", "BioCLIP linear probe"):
        n = len(select(runs, name, "aug"))
        if n != 1:
            problems.append(f"{name}: {n} runs, expected 1")
    if problems:
        raise ValueError("; ".join(problems) + " (--allow-partial for a draft)")


def per_run_table(runs: list[dict]) -> pd.DataFrame:
    """One row per run, with what decides whether it can be compared."""
    rows = []
    for r in runs:
        meta = r["results"]["meta"]
        rows.append({
            "run": r["dir"].as_posix(), "model": r["model"], "variant": r["variant"],
            "seed": r["seed"], "best_epoch": meta.get("best_epoch"),
            "epochs_run": meta.get("epochs_run"),
            "selection_window_reached": meta.get("selection_window_reached"),
            "collapsed": meta.get("collapsed", False),
            "optimizer_steps": meta.get("optimizer_steps"),
            "steps_per_epoch": meta.get("steps_per_epoch"), "sampler": meta.get("sampler"),
            "val_macro_f1": r["results"]["val"]["macro_f1"], **metrics(r)})
    return pd.DataFrame(rows)


def main_table(runs: list[dict]) -> pd.DataFrame:
    """Proposed model on the three data variants, mean ± std over seeds."""
    columns = {"accuracy": "accuracy", "macro_f1": "macro-F1", "weighted_f1": "weighted-F1",
               "macro_auc": "macro AUC"}
    rows = []
    for v in VARIANTS:
        group = select(runs, PROPOSED, v)
        if group:
            values = [metrics(r) for r in group]
            rows.append({"variant": v, "seeds": len(group),
                         **{name: fmt([m[k] for m in values]) for k, name in columns.items()}})
    return pd.DataFrame(rows)


def comparison_table(runs: list[dict], times: dict) -> pd.DataFrame:
    """Proposed `aug` against the other models on the full test set."""
    rows = []
    for label, variant, group in rows_in_order(runs):
        if variant != "aug":
            continue
        values = [metrics(r) for r in group]
        meta, test = group[0]["results"]["meta"], group[0]["results"]["test"]
        ci = test.get("ci95") if len(group) == 1 else None
        ms = times.get(group[0]["model"])
        rows.append({
            "model": label, "seeds": len(group),
            "accuracy": fmt([m["accuracy"] for m in values]),
            "macro-F1": fmt([m["macro_f1"] for m in values]),
            "macro-F1 95% CI (1 seed)": "-" if ci is None else
            f"{ci['macro_f1'][0]:.4f} to {ci['macro_f1'][1]:.4f}",
            "groups in CI": "-" if ci is None else str(ci.get("n_groups", TODO)),
            "macro AUC": fmt([m["macro_auc"] for m in values]),
            "parameters (M)": f"{meta['params'] / 1e6:.1f}",
            "ms / image": TODO if ms is None else f"{ms:.1f}"})
    return pd.DataFrame(rows)


def strict_table(runs: list[dict]) -> pd.DataFrame:
    """Strict-clean rows: test images below the similarity cut to their nearest train image."""
    rows = []
    for label, _, group in rows_in_order(runs):
        values = [metrics(r) for r in group]
        t = group[0]["results"]["test"]
        row = {"model": label, "seeds": len(group)}
        for key, block, cut in (("s95", t["strict_clean"], "0.95"),
                                ("s97", t["strict_clean_097"], "0.97")):
            row[f"accuracy < {cut}"] = fmt([m[f"{key}_accuracy"] for m in values])
            row[f"macro-F1 < {cut}"] = fmt([m[f"{key}_macro_f1"] for m in values])
            row[f"macro AUC < {cut}"] = fmt([m[f"{key}_macro_auc"] for m in values])
            same = [r["results"]["test"][block_name].get("same_classes", {}).get("macro_f1")
                    for r in group for block_name in [BLOCKS[key]]]
            row[f"full test, same classes, macro-F1 ({cut})"] = (
                TODO if None in same else fmt(same))
            row[f"images / classes < {cut}"] = f"{block['n']} / {block['classes_present']}"
        rows.append(row)
    return pd.DataFrame(rows)


def leak_table(runs: list[dict]) -> pd.DataFrame:
    """Accuracy on the images dropped as too close to train, next to the clean test accuracy."""
    rows = []
    for label, _, group in rows_in_order(runs):
        blocks = [r["results"].get("leak_sensitivity") for r in group]
        row = {"model": label, "seeds": len(group)}
        if any(b is None for b in blocks):
            rows.append({**row, "dropped images": TODO, "accuracy on dropped": TODO,
                         "clean test accuracy": TODO, "matched difference": TODO})
            continue
        rows.append({**row, "dropped images": blocks[0]["n"],
                     "accuracy on dropped": fmt([b["accuracy"] for b in blocks]),
                     "clean test accuracy": fmt([b["clean_test_accuracy"] for b in blocks]),
                     "matched difference": fmt([b["matched"]["difference"] for b in blocks])})
    return pd.DataFrame(rows)


def openset_proposed_table(runs: list[dict]) -> pd.DataFrame:
    """Gustavia open-set of the proposed model, every score with the status decided for it."""
    scores = (("max cosine (main score, fixed in advance)", "open_set_maxcos"),
              ("max softmax (second result, added after seeing test results)", None),
              ("energy (secondary)", "open_set_energy"))
    rows = []
    for v in VARIANTS:
        group = select(runs, PROPOSED, v)
        if not group:
            continue
        for label, key in scores:
            blocks = [r["softmax"] if key is None else r["results"][key] for r in group]
            have = all(b is not None for b in blocks)
            rows.append({
                "variant": v, "seeds": len(group), "score": label,
                "AUROC": fmt([b["auroc"] for b in blocks]) if have else TODO,
                "FPR at 95% TPR": fmt([b["fpr_at_tpr"] for b in blocks]) if have else TODO,
                "unknown rejected": fmt([b["unknown_reject_rate"] for b in blocks]) if have
                else TODO})
    return pd.DataFrame(rows)


def openset_comparison_table(runs: list[dict]) -> pd.DataFrame:
    """Proposed `aug` against the other models, all by max softmax (their score)."""
    rows = []
    for label, variant, group in rows_in_order(runs):
        if variant != "aug":
            continue
        proposed = group[0]["model"] == PROPOSED
        blocks = [r["softmax"] if proposed else r["results"]["open_set_maxcos"] for r in group]
        have = all(b is not None for b in blocks)
        rows.append({
            "model": label, "seeds": len(group),
            "score": "max softmax (second score, added after seeing its test results)"
            if proposed else "max softmax (its own score)",
            "AUROC": fmt([b["auroc"] for b in blocks]) if have else TODO,
            "FPR at 95% TPR": fmt([b["fpr_at_tpr"] for b in blocks]) if have else TODO,
            "unknown rejected": fmt([b["unknown_reject_rate"] for b in blocks]) if have else TODO})
    return pd.DataFrame(rows)


SHORTCUT_COLUMNS = {
    "cutout": "cut-out", "crop_background": "cut-out, background put back",
    "crop_leaf_greyed": "same crop, leaf greyed", "original": "original photo",
    "leaf_only": "photo, background greyed", "background_only": "photo, leaf greyed",
    "box_removed": "photo, leaf box greyed"}
REMOVAL = ("crop_leaf_greyed", "background_only", "box_removed")


def check_shortcut(runs: list[dict], shortcut: dict) -> None:
    """Refuse a background check made from other checkpoints or from another split."""
    done = {(e["model"], e["variant"], e["seed"]): e for e in shortcut["runs"]}
    for r in runs:
        entry = done.get((r["model"], r["variant"], r["seed"]))
        if entry is None:
            continue
        checkpoint, record = r["dir"] / "best.pt", r["dir"] / "provenance.json"
        if checkpoint.exists() and file_sha256(checkpoint) != entry["checkpoint_sha256"]:
            raise ValueError(f"{r['dir']}: the background check used another checkpoint")
        if record.exists() and (json.loads(record.read_text(encoding="utf-8"))["split"]
                                != shortcut["meta"]["split_sha256"]):
            raise ValueError(f"{r['dir']}: the background check used another split")


def shortcut_entries(runs: list[dict], shortcut: dict) -> list[tuple[str, int, list]]:
    """(row label, seeds, check entries or None) per model; BioCLIP is not part of the check."""
    done = {(e["model"], e["variant"], e["seed"]): e for e in shortcut["runs"]}
    out = []
    for label, _, group in rows_in_order(runs):
        if not group[0]["model"].startswith("BioCLIP"):
            found = [done.get((r["model"], r["variant"], r["seed"])) for r in group]
            out.append((label, len(group), None if None in found else found))
    return out


def _todo_table(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([dict.fromkeys(columns, TODO)])


def shortcut_table(runs: list[dict], shortcut: dict | None, metric: str) -> pd.DataFrame:
    """One metric per model and test-image version, plus the image-free references."""
    if shortcut is None:
        return _todo_table(["model", "seeds", *SHORTCUT_COLUMNS.values()])
    rows = []
    for label, seeds, found in shortcut_entries(runs, shortcut):
        rows.append({"model": label, "seeds": seeds, **{
            name: TODO if found is None else fmt([f["conditions"][key][metric] for f in found])
            for key, name in SHORTCUT_COLUMNS.items()}})
    for name, block in shortcut["reference"].items():
        value = "-" if block[metric] is None else f"{block[metric]:.4f}"
        rows.append({"model": f"no image: {name}", "seeds": "-",
                     **dict.fromkeys(SHORTCUT_COLUMNS.values(), value)})
    return pd.DataFrame(rows)


def shortcut_source_table(runs: list[dict], shortcut: dict | None) -> pd.DataFrame:
    """Accuracy per source dataset on the versions without the leaf."""
    if shortcut is None:
        return _todo_table(["model", "version"])
    sources = sorted(next(iter(shortcut["reference"].values()))["per_source_accuracy"])
    rows = []
    for label, _, found in shortcut_entries(runs, shortcut):
        for key in REMOVAL:
            rows.append({"model": label, "version": SHORTCUT_COLUMNS[key], **{
                s: TODO if found is None else
                fmt([f["conditions"][key]["per_source_accuracy"][s] for f in found])
                for s in sources}})
    for name, block in shortcut["reference"].items():
        rows.append({"model": f"no image: {name}", "version": "-",
                     **{s: f"{block['per_source_accuracy'][s]:.4f}" for s in sources}})
    return pd.DataFrame(rows)


def shortcut_visible_table(runs: list[dict], shortcut: dict | None) -> pd.DataFrame:
    """The versions without the leaf, only on images that keep enough of the picture."""
    if shortcut is None:
        return _todo_table(["model", "seeds"])
    seen = shortcut["meta"]["visible_background"]
    names = {key: f"{SHORTCUT_COLUMNS[key]} (n = {seen[key]['images_at_least_min']})"
             for key in REMOVAL}
    rows = []
    for label, seeds, found in shortcut_entries(runs, shortcut):
        row = {"model": label, "seeds": seeds}
        for key, name in names.items():
            for metric, short in (("accuracy", "accuracy"), ("macro_f1", "macro-F1")):
                row[f"{name}, {short}"] = TODO if found is None else fmt(
                    [f["conditions"][key]["visible"][metric] for f in found])
        rows.append(row)
    return pd.DataFrame(rows)


def shortcut_note(shortcut: dict | None) -> str:
    """What the versions are and what limits the reading, with the numbers of this check."""
    text = (
        "Added after seeing test results; inference only. The first three columns keep the crop "
        "and enhancement of the pre images, which the pre and aug models were trained on; the "
        "last four use the whole photo, which the raw models were trained on. Compare columns "
        "within one geometry: across the two, leaf size and enhancement change as well. Grey is "
        "the preprocessing fill colour. The pre and aug models were trained with the background "
        "removed (all but a few images with a failed mask), so a visible background is "
        "unfamiliar input to them and this check cannot show a background shortcut learned by "
        "them. A greyed leaf still leaves its outline (not when the box is greyed), the box's "
        "size and place, cast shadows and the photo's shape, so accuracy above chance does not "
        "prove that the background is used, and accuracy below a reference does not rule out a "
        "weak cue. BioCLIP is not included: the probe's head was not saved, and the zero-shot "
        "model was not trained on this data.")
    if shortcut is None:
        return text
    meta = shortcut["meta"]
    parts = ", ".join(f"{SHORTCUT_COLUMNS[k]}: {meta['visible_background'][k]['median']:.0%}"
                      for k in REMOVAL)
    return (f"{text} {meta['images']} test images, {meta['left_out_no_mask']} left out. Median "
            f"share of the picture still visible: {parts}.")


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int, float]:
    """(images only A gets right, images only B gets right, two-sided p)."""
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    if n < EXACT_BELOW:
        return only_a, only_b, float(binomtest(min(only_a, only_b), n, 0.5).pvalue)
    return only_a, only_b, float(chi2.sf((abs(only_a - only_b) - 1) ** 2 / n, 1))


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the order given."""
    order = np.argsort(p, kind="stable")
    out, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(1.0, running)
    return out.tolist()


def load_test(run: dict) -> dict:
    """Per-image test outcome of a run: path, label, correct, similarity to train."""
    with np.load(run["dir"] / "test_predictions.npz") as z:
        return {"path": z["path"], "y": z["y"], "correct": z["pred"] == z["y"],
                "leak_sim": z["leak_sim"]}


def best_by_validation(group: list[dict]) -> dict:
    """The run with the highest validation macro-F1 (lowest seed on a tie). Test is not read."""
    return min(group, key=lambda r: (-r["results"]["val"]["macro_f1"], r["seed"]))


def mcnemar_table(proposed: list[dict], others: list[dict]) -> pd.DataFrame:
    """Every proposed run against every other run, Holm over the comparisons of one test set."""
    tests = {r["dir"]: load_test(r) for r in (*proposed, *others)}
    ref = tests[proposed[0]["dir"]]
    for run, t in tests.items():
        if not (np.array_equal(t["path"], ref["path"]) and np.array_equal(t["y"], ref["y"])):
            raise ValueError(f"{run}: test images are not those of the proposed runs")
    rows = []
    for set_name, cut in TEST_SETS.items():
        keep = np.ones(len(ref["y"]), bool) if cut is None else ref["leak_sim"] < cut
        block = []
        for a in proposed:
            for b in others:
                ca = tests[a["dir"]]["correct"][keep]
                cb = tests[b["dir"]]["correct"][keep]
                only_a, only_b, p = mcnemar(ca, cb)
                block.append({"test set": set_name, "images": int(keep.sum()),
                              "proposed seed": a["seed"], "compared with": b["model"],
                              "errors (proposed)": int((~ca).sum()),
                              "errors (other)": int((~cb).sum()),
                              "only proposed right": only_a, "only other right": only_b, "p": p})
        for row, adjusted in zip(block, holm([r["p"] for r in block]), strict=True):
            row["p (Holm)"] = adjusted
        rows += block
    out = pd.DataFrame(rows)
    for col in ("p", "p (Holm)"):
        out[col] = out[col].map(lambda v: "<1e-300" if v < 1e-300 else f"{v:.3g}")
    return out


def report_table(run: dict) -> pd.DataFrame:
    """Per-class precision, recall, F1 and support, with the two averages."""
    t = run["results"]["test"]
    classes = t["classes_present"]
    rows = [{"species": c, "precision": t["report"][c]["precision"],
             "recall": t["report"][c]["recall"], "F1": t["report"][c]["f1-score"],
             "test images": int(t["report"][c]["support"]),
             "note": CAVEAT_CLASSES.get(c, "")} for c in classes]
    total = sum(r["test images"] for r in rows)
    for label, avg in (("macro average", "macro"), ("weighted average", "weighted")):
        rows.append({"species": label, "precision": t[f"precision_{avg}"],
                     "recall": t[f"recall_{avg}"], "F1": t[f"f1_{avg}"], "test images": total,
                     "note": ""})
    return pd.DataFrame(rows)


def plot_report(table: pd.DataFrame, path: Path) -> None:
    """The classification report as a figure; a cell is shaded by how far it is below 1."""
    cols = ["precision", "recall", "F1", "test images"]
    cells = [[f"{r[c]:.3f}" if c != "test images" else f"{r[c]:d}" for c in cols]
             for r in table.to_dict("records")]
    blues = plt.get_cmap("Blues")
    colours = [[blues(min(0.6, (1 - r[c]) * 8)) if c != "test images" else "white" for c in cols]
               for r in table.to_dict("records")]
    fig, ax = plt.subplots(figsize=(7.5, 0.26 * len(table) + 0.6))
    ax.axis("off")
    labels = [f"{r['species']} \u2020" if r["note"] else r["species"]
              for r in table.to_dict("records")]
    grid = ax.table(cellText=cells, rowLabels=labels, colLabels=cols,
                    cellColours=colours, cellLoc="right", bbox=[0, 0, 1, 1])
    grid.auto_set_font_size(False)
    grid.set_fontsize(8)
    for cell in grid.get_celld().values():
        cell.set_edgecolor("#dddddd")
    if any(table["note"]):
        fig.text(0.02, 0.06, "\u2020 unusually large share of this species is in test: "
                 "read with caution", fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def to_latex(table: pd.DataFrame) -> str:
    """A plain `tabular`; no extra LaTeX or Python packages."""
    def esc(v: object) -> str:
        text = f"{v:.4f}" if isinstance(v, float) else str(v)
        for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                         ("#", r"\#"), ("±", r"$\pm$"), ("<", r"$<$"), ("*", r"$^{*}$")):
            text = text.replace(old, new)
        return text

    lines = [r"\begin{tabular}{" + "l" * len(table.columns) + "}", r"\hline",
             " & ".join(esc(c) for c in table.columns) + r" \\", r"\hline"]
    lines += [" & ".join(esc(v) for v in row) + r" \\"
              for row in table.itertuples(index=False, name=None)]
    return "\n".join([*lines, r"\hline", r"\end{tabular}", ""])


def to_markdown(table: pd.DataFrame) -> str:
    """A Markdown table (pandas needs an extra package for this)."""
    def cell(v: object) -> str:
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    head = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |"
            for row in table.itertuples(index=False, name=None)]
    return "\n".join([head, rule, *body])


NOTES = {
    "main": "Standard split, 2,911 test images. Mean ± sample std over the seeds.",
    "comparison": "Baselines and BioCLIP: 1 seed, no std; 95% CI from resampling near-copy "
                  "groups. ms / image: model forward only, batch 1, GPU with AMP; image loading "
                  "and preprocessing are not included.",
    "strict": "Macro averages run over the classes present in the subset. Several have very few "
              "images, so single errors move macro-F1 strongly.",
    "openset_proposed": "Unknown set: one species (Gustavia) from one source. Threshold from "
                        "validation images at 95% TPR.",
    "openset_comparison": "The proposed model is never compared by max cosine. BioCLIP was "
                          "pretrained on organism images captioned with taxon names, which "
                          "likely include these species: an outside reference, not an "
                          "equal-footing baseline.",
    "leak": "Images dropped from val/test as too close to a train image. Matched difference: "
            "dropped minus class-re-weighted test accuracy.",
    "mcnemar_best": "Proposed seed chosen by validation macro-F1. Holm over the comparisons of "
                    "one test set. Images of one near-copy group are not independent, so p-values "
                    "are likely too small.",
    "mcnemar_all": "Every proposed aug seed; Holm over all comparisons of one test set.",
}
TITLES = {
    "main": "Proposed model by data variant", "comparison": "Comparison, full test set (aug)",
    "strict": "Strict-clean test subsets", "openset_proposed": "Open set, proposed model",
    "openset_comparison": "Open set, comparison (max softmax)",
    "leak": "Leak sensitivity",
    "shortcut_accuracy": "Background shortcut check, accuracy",
    "shortcut_macro_f1": "Background shortcut check, macro-F1",
    "shortcut_by_source": "Background shortcut check, accuracy per source dataset",
    "shortcut_visible": "Background shortcut check, images with visible background only",
    "mcnemar_best": "McNemar, best proposed seed by validation",
    "mcnemar_all": "McNemar, all proposed seeds",
}


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, nargs="+",
                    default=[Path("runs/final"), Path("runs/baselines"), Path("runs/bioclip")])
    ap.add_argument("--times", type=Path, default=Path("runs/benchmark/inference/results.json"))
    ap.add_argument("--shortcut", type=Path, default=Path("runs/shortcut/results.json"))
    ap.add_argument("--out", type=Path, default=Path("reports/tables/phase3"))
    ap.add_argument("--fig-root", type=Path, default=Path("reports/figures/phase3"))
    ap.add_argument("--allow-partial", action="store_true", help="draft with missing runs")
    a = ap.parse_args(argv)

    runs = load_runs(a.runs)
    if not a.allow_partial:
        check_complete(runs)
    times = json.loads(a.times.read_text(encoding="utf-8"))["ms_per_image"] if a.times.exists() \
        else {}
    proposed = select(runs, PROPOSED, "aug")
    others = [g[0] for label, v, g in rows_in_order(runs) if v == "aug" and g[0]["model"]
              != PROPOSED]
    best = best_by_validation(proposed)
    shortcut = json.loads(a.shortcut.read_text(encoding="utf-8")) if a.shortcut.exists() else None
    notes = dict(NOTES)
    notes["shortcut_accuracy"] = shortcut_note(shortcut)
    notes["shortcut_macro_f1"] = ("Macro average over the 30 species; same images and limits "
                                  "as the accuracy table above.")
    notes["shortcut_by_source"] = (
        "A cue that only identifies the source dataset would show here as accuracy above "
        "'chance within source'. Same limits as the accuracy table.")
    notes["shortcut_visible"] = (
        "Only images where at least 20% of the picture is still visible after greying "
        "(threshold fixed before scoring). Species and sources differ from the full test set.")
    if shortcut is not None:
        check_shortcut(runs, shortcut)
    tables = {
        "main": main_table(runs), "comparison": comparison_table(runs, times),
        "strict": strict_table(runs), "leak": leak_table(runs),
        "openset_proposed": openset_proposed_table(runs),
        "openset_comparison": openset_comparison_table(runs),
        "mcnemar_best": mcnemar_table([best], others),
        "mcnemar_all": mcnemar_table(proposed, others),
        "shortcut_accuracy": shortcut_table(runs, shortcut, "accuracy"),
        "shortcut_macro_f1": shortcut_table(runs, shortcut, "macro_f1"),
        "shortcut_by_source": shortcut_source_table(runs, shortcut),
        "shortcut_visible": shortcut_visible_table(runs, shortcut)}

    a.out.mkdir(parents=True, exist_ok=True)
    digest = [f"Best proposed aug seed by validation macro-F1: seed {best['seed']}."]
    for name, table in tables.items():
        table.to_csv(a.out / f"{name}.csv", index=False, lineterminator="\n")
        (a.out / f"{name}.tex").write_text(to_latex(table), encoding="utf-8")
        digest += [f"## {TITLES[name]}", notes[name], to_markdown(table)]
    per_run_table(runs).to_csv(a.out / "runs.csv", index=False, lineterminator="\n")
    report = report_table(best)
    report.to_csv(a.out / "classification_report.csv", index=False, lineterminator="\n")
    (a.out / "classification_report.tex").write_text(to_latex(report), encoding="utf-8")
    plot_report(report, a.fig_root / best["dir"].name / "classification_report.png")
    (a.out / "tables.md").write_text("\n\n".join(digest) + "\n", encoding="utf-8")
    print(f"{len(runs)} runs; best proposed aug seed {best['seed']}; tables -> {a.out}")


if __name__ == "__main__":
    main()
