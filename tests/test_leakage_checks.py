"""Leakage checks: file numbers, adjacent pairs, burst cliques, capped merging details."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.tools import leakage_checks as lc
from ml.tools import make_split as ms


def frame(names: list[str], folder: str = "d/Neem") -> pd.DataFrame:
    return pd.DataFrame({"path": [f"{folder}/{n}.jpg" for n in names],
                         "species": "S", "source": "X", "role": "class"})


def test_file_keys_use_the_last_number_and_the_folder() -> None:
    k = lc.file_keys(pd.Series(["a/b/Neem (Basak) (334).jpg", "a/c/royna_45.jpg", "a/c/(7).jpg",
                                "a/c/nonumber.jpg"]))
    assert k["num"].tolist() == [334, 45, 7, -1]
    assert k["dir"].tolist() == ["a/b", "a/c", "a/c", "a/c"]


def test_adjacent_pairs_stay_inside_a_folder_and_within_the_window() -> None:
    df = pd.concat([frame(["x_1", "x_2", "x_4", "x_9"]), frame(["x_3"], folder="d/Other")],
                   ignore_index=True)
    got = {(df.loc[i, "path"], df.loc[j, "path"]) for i, j in
           lc.adjacent_pairs(df, 3).itertuples(index=False)}
    assert ("d/Neem/x_1.jpg", "d/Neem/x_2.jpg") in got
    assert ("d/Neem/x_1.jpg", "d/Neem/x_4.jpg") in got          # difference 3
    assert not any("x_9" in a or "x_9" in b for a, b in got)    # too far
    assert not any("Other" in a or "Other" in b for a, b in got)


def test_burst_cliques_do_not_chain_and_carry_the_similarity() -> None:
    df = frame(["x_1", "x_2", "x_3"])
    pairs = pd.DataFrame({"i": [0, 1], "j": [1, 2], "sim": [0.99, 0.96]})   # (0,2) is not similar
    links = lc.burst_links(pairs, df, 0.95)
    members = set(links["path_a"]) | set(links["path_b"])
    assert len(links) == 1 and len(members) == 2                # only the closest pair is joined
    assert links["sim"].iloc[0] == pytest.approx(0.99)
    full = lc.burst_links(pd.DataFrame({"i": [0, 1, 0], "j": [1, 2, 2], "sim": [.99, .96, .97]}),
                          df, 0.95)
    assert len(full) == 2 and set(full["path_a"]) == {df.loc[0, "path"]}   # one clique of 3
    assert lc.burst_links(pairs, df, 0.995).empty


def test_pair_similarity_is_symmetric_best_view() -> None:
    from ml.tools.near_copy_audit import normalise

    rng = np.random.default_rng(0)
    emb = normalise(rng.normal(size=(8, 4, 16)))
    emb[5, 1] = emb[0, 3]
    s1 = lc.pair_similarity(emb, np.array([1]), np.array([3]))
    s2 = lc.pair_similarity(emb, np.array([3]), np.array([1]))
    assert s1[0] > 0.999 and s1[0] == pytest.approx(s2[0])


def test_cap_ignores_cross_species_links_and_never_grows_an_oversized_group() -> None:
    rows = []
    for sp, n in (("A", 40), ("B", 40)):
        rows += [dict(path=f"{sp}/{i}.jpg", species=sp, group=f"{sp}{i // 10}") for i in range(n)]
    df = pd.DataFrame(rows)             # A: 4 groups of 10 (25 % each), B the same
    links = [("A/0.jpg", "B/0.jpg"), ("A/0.jpg", "A/10.jpg")]
    out, skipped = ms._capped_link_groups(df, links, 0.30)
    g = out.set_index("path")["group"]
    assert g["A/0.jpg"] != g["B/0.jpg"]
    assert skipped == 1                 # 10 + 10 = 20 > 0.30 * 40 = 12: the merge is refused
    out2, skipped2 = ms._capped_link_groups(df, [("A/0.jpg", "A/10.jpg")], 0.60)
    assert skipped2 == 0 and out2[out2["species"] == "A"].groupby("group").size().max() == 20


def test_burst_links_are_ordered_globally_and_stale_paths_are_an_error(tmp_path) -> None:
    pd.DataFrame({"path_a": ["a"], "path_b": ["b"], "sim": [0.96]}).to_csv(tmp_path / "1.csv",
                                                                          index=False)
    pd.DataFrame({"path_a": ["c"], "path_b": ["d"], "sim": [0.99]}).to_csv(tmp_path / "2.csv",
                                                                          index=False)
    assert ms.load_burst_links([tmp_path / "1.csv", tmp_path / "2.csv"]) == [("c", "d"), ("a", "b")]
    df = pd.DataFrame({"path": ["a", "b"], "species": "S", "group": ["g1", "g2"]})
    with pytest.raises(ValueError, match="not in the split frame"):
        ms._capped_link_groups(df, [("a", "gone")], 0.5)
