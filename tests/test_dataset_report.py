"""Tests for ml/tools/dataset_report.py on the synthetic tree from conftest."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from ml.tools import build_manifest as bm
from ml.tools import dataset_report as dr


def test_report_files_and_counts(tree: Path) -> None:
    bm.build_manifest(tree / "datasets.yaml", tree, workers=1)
    out = dr.make_report(tree / "datasets.yaml", tree, min_groups=4)

    for name in ("counts_by_species.csv", "counts_by_source.csv", "duplicates_summary.json",
                 "class_imbalance.png", "duplicate_samples.jpg", "report.md"):
        assert (out / name).stat().st_size > 0, name

    sp = pd.read_csv(out / "counts_by_species.csv").set_index("species")
    one = sp.loc["Species one"]
    # a1, a1_small, a2, a3 (DsA) + c1, c2 (DsB); a1~a1_small and a2~c1 merge
    assert (one.images_DsA, one.images_DsB, one.images, one.groups) == (4, 2, 6, 4)
    assert one.n_sources == 2 and bool(one.meets_min)
    assert not bool(sp.loc["Genus sp."].meets_min)  # unknown_test never counts as a class
    assert sp.loc["Species two"].groups == 3 and not bool(sp.loc["Species two"].meets_min)

    src = pd.read_csv(out / "counts_by_source.csv").set_index("source")
    assert (src.loc["DsA", "images"], src.loc["DsB", "images"]) == (7, 3)
    assert (src.loc["DsA", "skipped"], src.loc["DsB", "skipped"]) == (0, 2)

    summ = json.loads((out / "duplicates_summary.json").read_text(encoding="utf-8"))
    assert summ["pairs_total"] == 3 and summ["pairs_merged"] == 2
    assert summ["pairs_cross_species_not_merged"] == 1
    assert summ["mixed_species_groups"] == []

    prop = yaml.safe_load((out / "classes_proposed.yaml").read_text(encoding="utf-8"))
    assert [c["species"] for c in prop["classes"]] == ["Species one"]
    assert [c["species"] for c in prop["below_min"]] == ["Species two"]
    assert [c["species"] for c in prop["unknown_test"]] == ["Genus sp."]
