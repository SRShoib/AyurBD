"""Cross-pair rule (default remove both, label vote for classes that would lose > 3 %) and
the leakage audit (nearest train image of every val/test image)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from ml.tools import cross_pair_rule as cp
from ml.tools import leakage_audit as la
from ml.tools.review_cross_pairs import decisions_to_excludes


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def world(n_a: int = 40, n_b: int = 40, n_c: int = 100):
    """Three species in one source; species A and B are small so a pair costs them > 3 %."""
    rng = np.random.default_rng(0)
    centres = {"A": rng.normal(size=16), "B": rng.normal(size=16), "C": rng.normal(size=16)}
    rows, vecs = [], []
    for sp, n in (("A", n_a), ("B", n_b), ("C", n_c)):
        for i in range(n):
            rows.append({"path": f"{sp}/{i}.jpg", "species": sp, "source": "S", "role": "class",
                         "group": f"{sp}/{i}.jpg"})
            vecs.append(centres[sp] * 5 + rng.normal(size=16) * 0.3)
    return pd.DataFrame(rows), unit(np.array(vecs, dtype=np.float32))


def pair(a: str, b: str, sa: str, sb: str) -> dict:
    return {"path_a": a, "path_b": b, "species_a": sa, "species_b": sb}


def test_default_is_remove_both_when_no_class_loses_more_than_three_percent() -> None:
    m, emb = world()
    pairs = pd.DataFrame([pair("C/0.jpg", "C/1.jpg", "C", "C")])   # 2 of 100 = 2 %, below 3 %
    dec, loss = cp.decide(pairs, m, emb)
    assert dec["decision"].tolist() == ["remove_both"]
    assert not dec["exception"].any() and not loss["protected"].any()


def test_vote_keeps_the_image_whose_label_the_neighbours_share() -> None:
    m, emb = world()
    # two pairs cost A 2 of 40 images (5 %), so both go to the vote
    pairs = pd.DataFrame([pair("A/0.jpg", "B/0.jpg", "A", "B"),
                          pair("A/1.jpg", "C/1.jpg", "A", "C")])
    dec, loss = cp.decide(pairs, m, emb)
    assert loss.loc["A", "protected"]
    assert dec["exception"].all()
    # both images sit in their own species' cluster: each votes for its own label -> conflict
    assert dec["decision"].tolist() == ["remove_both", "remove_both"]


def test_vote_keeps_the_correctly_labelled_copy() -> None:
    m, emb = world()
    emb = emb.copy()
    i_b, i_a = m.index[m.path == "B/0.jpg"][0], m.index[m.path == "A/0.jpg"][0]
    emb[i_b] = emb[i_a]                                  # B/0 is really an A photo
    pairs = pd.DataFrame([pair("A/0.jpg", "B/0.jpg", "A", "B"),
                          pair("A/1.jpg", "C/1.jpg", "A", "C")])
    dec, _ = cp.decide(pairs, m, emb)
    # both images look like A: A is the only voted label, keep A/0, remove the B-labelled copy
    assert dec.loc[0, "decision"] == "remove_b"
    assert cp.removed_images(dec.iloc[:1]) == {"B/0.jpg": "B"}


def test_vote_needs_enough_votes_and_third_labels_remove_both() -> None:
    weak_a, weak_b = Counter({"A": 7, "B": 3}), Counter({"B": 7, "A": 3})
    assert cp.vote_decision("A", "B", weak_a, weak_b, 8)[0] == "remove_both"
    assert cp.vote_decision("A", "B", Counter({"A": 9}), Counter(), 8)[0] == "remove_b"
    assert cp.vote_decision("A", "B", Counter(), Counter({"B": 8}), 8)[0] == "remove_a"
    assert cp.vote_decision("A", "B", Counter({"C": 10}), Counter(), 8)[0] == "remove_both"
    assert cp.vote_decision("A", "B", Counter({"A": 10}), Counter({"B": 10}), 8)[0] == "remove_both"


def test_neighbours_are_same_source_and_exclude_the_pair() -> None:
    m, emb = world()
    m.loc[m.species == "C", "source"] = "T"
    v = cp.neighbour_votes("A/0.jpg", "B/0.jpg", emb, m, {p: i for i, p in enumerate(m.path)}, 10)
    assert sum(v.values()) == 10 and "C" not in v


def test_exclude_list_keeps_the_rule_as_decider() -> None:
    d = pd.DataFrame([{**pair("x.jpg", "y.jpg", "A", "B"), "decision": "remove_b",
                       "reason": "r", "decided_by": "rule"}])
    ex = decisions_to_excludes(d, today="2026-12-07")
    assert ex["path"].tolist() == ["y.jpg"] and ex["decided_by"].tolist() == ["rule"]


def test_nearest_train_finds_a_mirrored_copy_through_the_variants() -> None:
    rng = np.random.default_rng(1)
    base = unit(rng.normal(size=(5, 16))).astype(np.float32)
    emb = np.stack([base] * 8)
    emb[0, 4] = unit(rng.normal(size=16))          # image 4 (a val image): its own view
    emb[5, 1] = emb[0, 4]                           # train image 1 seen in variant 5 equals it
    split = pd.DataFrame({"path": [f"p{i}" for i in range(5)],
                          "split": ["train", "train", "train", "train", "val"],
                          "species": "A", "source": "S", "group": [f"g{i}" for i in range(5)]})
    out = la.audit(split, split["path"].tolist(), emb)
    assert len(out) == 1 and out.loc[0, "nearest_train"] == "p1"
    assert out.loc[0, "similarity"] > 0.999 and out.loc[0, "transform"] == "flipH+rot90"
