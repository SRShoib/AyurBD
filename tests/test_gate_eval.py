"""The gate's cut-off rule, the test set's refusals, the intervals and the table."""

from __future__ import annotations

import numpy as np
import pytest

from ml.tools import gate_calibrate as C
from ml.tools import gate_eval as E


def test_the_cutoff_keeps_at_least_the_target_share():
    scores = [i / 100 for i in range(1, 201)]
    t = C.cutoff(scores, 0.99)
    assert t == 0.03 and sum(s >= t for s in scores) / len(scores) >= 0.99
    assert C.cutoff([0.5, 0.7], 0.99) == 0.5


def clusters(tmp_path, n=40):
    """Cached features of five separable kinds of image in 8 dimensions."""
    rng = np.random.default_rng(0)
    centre = {k: np.eye(8)[i] * 4 for i, k in enumerate(
        ("paper", "natural", "whole", "xray", "toy"))}

    def blob(name, count):
        return rng.normal(0, 0.3, (count, 8)) + centre[name]

    kinds, cats, groups, feats = [], [], [], []
    for name, kind, cat in (("paper", "val_leaf", ""), ("natural", "dev_leaf", "natural_leaf"),
                            ("whole", "dev_whole_plant", "plant"),
                            ("xray", "dev_non_plant", "xray"), ("toy", "dev_non_plant", "toys"),
                            ("toy", "dev_non_plant", "books")):
        feats.append(blob(name, n))
        kinds += [kind] * n
        cats += [cat] * n
        groups += [f"taxon{i % 5}" for i in range(n)]
    np.savez(tmp_path / "e.npz", feats=np.vstack(feats), kind=kinds, category=cats, group=groups,
             set=kinds, path=[str(i) for i in range(len(kinds))])
    np.savez(tmp_path / "t.npz", feats=blob("paper", n), path=[str(i) for i in range(n)])
    return C.Data(tmp_path / "e.npz", tmp_path / "t.npz")


def test_the_head_learns_the_four_classes_and_each_class_weighs_the_same(tmp_path):
    data = clusters(tmp_path)
    x, y, w = data.training()
    totals = {c: w[y == c].sum() for c in set(y)}
    assert max(totals.values()) == pytest.approx(min(totals.values()))
    leaf = w[y == "leaf"]  # half the leaf weight on paper leaves, half on natural-background ones
    assert leaf[:40].sum() == pytest.approx(leaf[40:80].sum())
    head = C.fit(x, y, w)
    t = C.leaf_cutoff(head, data)
    assert C.replies(head, data.val, t).count("leaf") / len(data.val) >= 0.99
    assert set(C.replies(head, data.medical, t)) == {"medical"}
    assert set(C.replies(head, data.whole, t)) == {"whole_plant"}


def test_cross_validation_judges_images_the_head_did_not_see(tmp_path):
    data = clusters(tmp_path)
    out, each = C.cross_validated(data)
    assert {"other: toys (category held out)", "other: books (category held out)",
            "X-rays and scans (5-fold, source category held out)",
            "whole plants (5-fold, taxa held out)",
            "natural-background leaves (5-fold, taxa held out)"} == set(out)
    assert out["X-rays and scans (5-fold, source category held out)"]["medical"] == 40
    assert out["natural-background leaves (5-fold, taxa held out)"]["leaf"] >= 36
    # a held-out category the head has never seen is stopped (never sent to the species model)
    assert out["other: toys (category held out)"]["leaf"] == 0
    assert {k: len(v) for k, v in each.items()} == {"other": 80, "medical": 40, "whole": 40,
                                                      "natural": 40}
    assert all(r for v in each.values() for r in v)  # every image has a reply


def test_plant_folds_leave_out_both_kinds_of_image_of_the_held_out_taxa(tmp_path, monkeypatch):
    data = clusters(tmp_path)
    seen = []
    real = data.training

    def spy(**kw):
        seen.append({k: len(v) for k, v in kw.items() if k in ("whole", "natural", "medical")})
        return real(**kw)

    monkeypatch.setattr(data, "training", spy)
    C.cross_validated(data)
    # 5 taxa of 8 images each: every plant fold trains on 4 taxa of both plant kinds
    assert {"whole": 32, "natural": 32} in seen
    assert {"medical": 32} in seen  # X-rays: the held-out source category is out of training


def test_a_heavier_natural_weight_changes_only_the_natural_leaf_share(tmp_path):
    data = clusters(tmp_path)
    x, y, w = data.training(natural_weight=4.0)
    leaf = w[y == "leaf"]
    assert leaf[40:80].sum() == pytest.approx(4 * leaf[:40].sum())
    for c in ("whole_plant", "medical", "other"):
        assert w[y == c].sum() == pytest.approx(w[y == "whole_plant"].sum())


def test_end_to_end_counts_only_what_reaches_and_passes_the_model(tmp_path):
    data = clusters(tmp_path)
    each = {"other": ["leaf"] * 3 + ["not_leaf"] * 77, "medical": ["medical"] * 40,
            "whole": ["leaf", "leaf"] + ["whole_plant"] * 38, "natural": ["leaf"] * 40}
    species = {str(p): (False, 0.5) for p in (*data.natural_path, *data.whole_path,
                                              *data.medical_path, *data.other_path)}
    species[str(data.other_path[0])] = (False, 0.99)   # shown
    species[str(data.other_path[1])] = (True, 0.99)    # the leaf is not clearly visible
    species[str(data.other_path[2])] = (False, 0.94)   # under the threshold: unknown plant
    out = C.end_to_end(data, each, species, 0.9441)
    assert out["other"] == {"n": 80, "reach": 3, "unclear": 1, "shown": 1}
    assert out["medical"]["reach"] == 0 and out["natural"]["reach"] == 40


def test_the_rule_for_choosing_a_weight():
    ok = {"other": {"n": 312, "reach": 5, "unclear": 1, "shown": 3},
          "medical": {"n": 53, "reach": 0, "unclear": 0, "shown": 0}}
    assert all(C.passes(ok).values())
    assert not all(C.passes({**ok, "other": {**ok["other"], "shown": 4}}).values())  # 1.28%
    assert not all(C.passes({**ok, "medical": {**ok["medical"], "reach": 1}}).values())


def row(split, name, reviewed="yes", file=None):
    return {"split": split, "set": name, "reviewed": reviewed, "file": file or f"{split}/{name}",
            "sha256": "x"}


def test_a_cutoff_cannot_hide_a_leaf_probability_equal_to_it():
    assert C.tally(["leaf", "medical", "not_leaf", "not_leaf"]) == {
        "n": 4, "leaf": 1, "whole_plant": 0, "medical": 1, "not_leaf": 2}


def test_calibration_stops_once_test_images_are_listed():
    C.refuse_after_test([], listed=[row("dev", "leaf")])
    with pytest.raises(SystemExit, match="listed"):
        C.refuse_after_test([], listed=[row("dev", "leaf"), row("test", "leaf")])


def test_nothing_is_frozen_after_the_test_or_without_an_attempt(tmp_path):
    scored = tmp_path / "gate.md"
    C.refuse_after_test([scored], listed=[])
    scored.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        C.refuse_after_test([scored], listed=[])
    for name, sha in (("1", "old"), ("2", "new"), ("3", "old")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text(f'{{"gate_sha256": "{sha}", "n": {name}}}',
                                                      encoding="utf-8")
    assert C.latest_attempt("old", tmp_path)["n"] == 3
    with pytest.raises(SystemExit):
        C.latest_attempt("other", tmp_path)


TARGETS = {"non_plant": 1, "leaf": 1, "whole_plant": 2}


def test_the_test_sets_must_be_complete():
    rows = [row("test", "non_plant"), row("test", "leaf"), row("test", "whole_plant"),
            row("test", "drop"), row("dev", "whole_plant")]
    with pytest.raises(SystemExit, match="under target"):
        E.select_test(rows, TARGETS, False)
    sets, counts = E.select_test(rows, TARGETS, True)
    assert [len(v) for v in sets.values()] == [1, 1, 1]
    assert counts["whole_plant"] == {"n": 1, "target": 2}
    with pytest.raises(SystemExit, match="not reviewed"):
        E.select_test([*rows, row("test", "candidate", reviewed="")], TARGETS, True)
    with pytest.raises(SystemExit, match="no test images"):
        E.select_test(rows[:1], TARGETS, True)


def test_a_scored_test_set_is_not_scored_again(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "OUT", tmp_path)
    monkeypatch.setattr(E, "TABLE", tmp_path / "gate.md")
    (tmp_path / "gate.md").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="once"):
        E.main([])


def test_intervals():
    low, high = E.wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)
    assert E.wilson(0, 0) == (0.0, 1.0) and E.rate(0, 0)["rate"] is None
    # ten copies of two photos say no more than two photos
    low, high = E.group_interval([True] * 10 + [False] * 10, [1] * 10 + [2] * 10)
    assert low == 0.0 and high == 1.0


def test_rates_are_given_per_stage_and_the_table_shows_them():
    out = E.summarise(["not_leaf", "close_photo", "leaf_unclear", "unknown_plant", "identified"])
    assert out["stages"]["gate"]["k"] == 2
    assert (out["stages"]["coverage_of_gate_passed"]["k"],
            out["stages"]["coverage_of_gate_passed"]["n"]) == (1, 3)
    assert out["stages"]["threshold_of_reached_model"]["n"] == 2
    assert out["stopped"]["k"] == 4
    text = E.table({"t_leaf": 0.1, "threshold": 0.94, "sets": {"non_plant": out, "known": out},
                    "known_correct": E.rate(1, 2)})
    assert "not a plant" in text and "stopped in all" in text and "after test results" in text
    assert "(1/2)" in text


def test_non_plant_replies_are_given_per_category_and_x_rays_by_reply():
    rows = [{"file": "a", "status": "medical_image"}, {"file": "b", "status": "not_leaf"},
            {"file": "c", "status": "identified"}]
    per = E.by_category(rows, {"a": "xray", "b": "xray", "c": "food"})
    assert per["xray"]["stages"]["gate"]["k"] == 2 and per["food"]["identified"]["k"] == 1
    xray = E.xray_replies(["medical_image", "medical_image", "not_leaf", "unknown_plant"])
    assert (xray["medical_reply"]["k"], xray["not_a_leaf"]["k"]) == (2, 1)
    assert xray["reached_species_model"]["k"] == 1 and xray["given_a_species"]["k"] == 0
    out = E.summarise(["medical_image", "identified"])
    text = E.table({"t_leaf": 0.1, "threshold": 0.94, "sets": {"non_plant": out},
                    "non_plant_by_category": per, "xray": xray})
    main_table = [line for line in text.splitlines() if line.startswith("|")][:3]
    assert len({line.count("|") for line in main_table}) == 1  # as many headers as columns
    assert "| food |" in text and "| medical reply |" in text
