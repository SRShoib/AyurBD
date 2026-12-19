"""Fixed split, exclude list and cross-pair decisions (synthetic data)."""
from __future__ import annotations

import pandas as pd
import pytest

from ml.tools import make_split as ms
from ml.tools.review_cross_pairs import decisions_to_excludes

SPECIES = [f"Sp {i}" for i in range(4)]


def manifest(n_per: int = 120) -> pd.DataFrame:
    rows = []
    for s, name in enumerate(SPECIES):
        for i in range(n_per):
            rows.append(dict(path=f"raw/{s}/{i}.jpg", species=name, source=f"D{i % 2}",
                             group=f"g{s}_{i // 3}", role="class"))
    for i in range(10):
        rows.append(dict(path=f"raw/u/{i}.jpg", species="Gen sp.", source="D0",
                         group=f"u{i // 2}", role="unknown_test"))
    return pd.DataFrame(rows)


def test_groups_never_cross_splits_and_every_class_in_every_split() -> None:
    df = ms.fixed_split(manifest(), SPECIES, set(), split_seed=1)
    assert (df.groupby("group")["split"].nunique() == 1).all()
    for s in ("train", "val", "test"):
        assert set(df[df["split"] == s]["species"]) == set(SPECIES)
    assert set(df[df["split"] == "unknown"]["role"]) == {"unknown_test"}
    assert (df[df["role"] == "unknown_test"]["split"] == "unknown").all()


def test_proportions_are_close_to_70_15_15() -> None:
    df = ms.fixed_split(manifest(), SPECIES, set(), split_seed=1)
    known = df[df["split"] != "unknown"]
    frac = known["split"].value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.70, abs=0.06)
    assert frac["val"] == pytest.approx(0.15, abs=0.05)
    assert frac["test"] == pytest.approx(0.15, abs=0.05)


def test_split_is_reproducible_and_depends_on_seed_only() -> None:
    a = ms.fixed_split(manifest(), SPECIES, set(), 7)
    b = ms.fixed_split(manifest().sample(frac=1, random_state=3), SPECIES, set(), 7)
    assert a.equals(b)
    assert not a["split"].equals(ms.fixed_split(manifest(), SPECIES, set(), 8)["split"])


def test_excluded_paths_are_absent() -> None:
    gone = {"raw/0/0.jpg", "raw/1/5.jpg", "raw/u/0.jpg"}
    df = ms.fixed_split(manifest(), SPECIES, gone, 1)
    assert not gone & set(df["path"]) and len(df) == len(manifest()) - 3


def test_class_set_must_match_classes_yaml() -> None:
    with pytest.raises(ValueError, match="differ"):
        ms.fixed_split(manifest(), SPECIES[:3], set(), 1)
    with pytest.raises(ValueError, match="differ"):
        ms.fixed_split(manifest(), SPECIES + ["Extra x"], set(), 1)


def test_check_split_detects_group_leak_and_missing_class() -> None:
    df = ms.fixed_split(manifest(), SPECIES, set(), 1)
    leak = df.copy()
    g = leak.loc[leak["split"] == "train", "group"].iloc[0]
    leak.loc[(leak["group"] == g).idxmax(), "split"] = "test"
    with pytest.raises(ValueError, match="more than one split"):
        ms.check_split(leak, SPECIES)
    thin = df[~((df["split"] == "val") & (df["species"] == "Sp 0"))]
    with pytest.raises(ValueError, match="missing from val"):
        ms.check_split(thin, SPECIES)


def test_report_lists_real_percentages() -> None:
    text = ms.report(ms.fixed_split(manifest(), SPECIES, set(), 1))
    assert "% of known" in text and "Sp 0" in text and "unknown" in text


def test_decisions_to_excludes() -> None:
    def pair(a, b, decision):
        return dict(path_a=a, path_b=b, species_a="X", species_b="Y", distance=2,
                    decision=decision)

    d = pd.DataFrame([pair("a1", "b1", "remove_a"), pair("a2", "b2", "remove_both"),
                      pair("a3", "b3", "keep_both"), pair("a4", "b2", "remove_b")])
    ex = decisions_to_excludes(d, today="2026-12-07")
    assert list(ex["path"]) == ["a1", "a2", "b2"]          # b2 once, even though two pairs
    assert set(ex["decided_by"]) == {"researcher"} and ex["date"].iloc[0] == "2026-12-07"
    d.loc[2, "decision"] = "unsure"
    with pytest.raises(ValueError, match="undecided or unsure"):
        decisions_to_excludes(d)
    d.loc[2, "decision"] = float("nan")
    with pytest.raises(ValueError, match="undecided or unsure"):
        decisions_to_excludes(d)


def test_excluded_path_not_in_manifest_is_an_error() -> None:
    with pytest.raises(ValueError, match="not in the manifest"):
        ms.fixed_split(manifest(), SPECIES, {"raw/0/0.jpg", "raw\\0\\1.jpg"}, 1)


def test_missing_exclude_file_is_an_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="--no-exclude"):
        ms.load_excluded(tmp_path / "exclude_images.csv")


def test_kept_cross_species_pairs_are_forced_into_one_split() -> None:
    m = manifest()
    pairs = [(f"raw/0/{i}.jpg", f"raw/1/{i * 2}.jpg") for i in range(0, 60, 3)]
    df = ms.fixed_split(m, SPECIES, set(), 3, pairs)
    split_of = dict(zip(df["path"], df["split"], strict=True))
    assert all(split_of[a] == split_of[b] for a, b in pairs)
    assert (df.groupby("group")["split"].nunique() == 1).all()


def test_load_linked_pairs_reads_only_keep_both(tmp_path) -> None:
    p = tmp_path / "d.csv"
    pd.DataFrame([dict(path_a="a", path_b="b", decision="keep_both"),
                  dict(path_a="c", path_b="d", decision="remove_a")]).to_csv(p, index=False)
    assert ms.load_linked_pairs(p) == [("a", "b")]
    with pytest.raises(FileNotFoundError):
        ms.load_linked_pairs(tmp_path / "none.csv")


def test_report_lists_largest_group_per_class() -> None:
    text = ms.report(ms.fixed_split(manifest(), SPECIES, set(), 1))
    assert "Largest near-duplicate group" in text


def test_load_linked_pairs_reads_links_files_without_a_decision_column(tmp_path) -> None:
    links = tmp_path / "links.csv"
    pd.DataFrame([dict(path_a="a", path_b="b", sim=0.97)]).to_csv(links, index=False)
    dec = tmp_path / "dec.csv"
    pd.DataFrame([dict(path_a="c", path_b="d", decision="keep_both"),
                  dict(path_a="e", path_b="f", decision="remove_b")]).to_csv(dec, index=False)
    got = ms.load_linked_pairs([links, dec])
    assert got == [("a", "b"), ("c", "d")]


# ---- cross-split near copies dropped as `dropped_leak` ------------------------------------------

def _leak_world():
    import numpy as np

    m = manifest()
    df = ms.fixed_split(m, SPECIES, set(), split_seed=1)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(len(m), 16)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    return m, df, np.stack([base] * 8)


def test_mark_leaks_drops_only_val_test_images_with_a_train_copy() -> None:
    import numpy as np

    m, df, emb = _leak_world()
    idx = {p: i for i, p in enumerate(m["path"])}
    val = df[df["split"] == "val"]["path"].iloc[0]
    test = df[df["split"] == "test"]["path"].iloc[0]
    train = df[df["split"] == "train"]["path"].iloc[0]
    emb[0, idx[val]] = emb[0, idx[train]]                        # an exact copy of a train image
    mirrored = np.array(emb[0, idx[train]])
    emb[5, idx[train]] = mirrored                               # train image's variant 5 ...
    emb[0, idx[test]] = mirrored                                 # ... equals this test image
    out = ms.mark_leaks(df, m["path"].tolist(), emb, 0.98)
    dropped = out[out["split"] == "dropped_leak"]
    assert {val, test} <= set(dropped["path"])
    assert set(dropped["orig_split"]) <= {"val", "test"}
    # train and unknown never change, and orig_split records where each image came from
    assert (out[out["orig_split"] == "train"]["split"] == "train").all()
    assert (out[out["orig_split"] == "unknown"]["split"] == "unknown").all()
    assert out["leak_sim"][out["orig_split"] == "train"].isna().all()
    assert dropped["leak_sim"].min() >= 0.98


def test_load_split_excludes_dropped_images_and_checks_them(tmp_path) -> None:
    from ayurleaf.data import load_split

    m, df, emb = _leak_world()
    idx = {p: i for i, p in enumerate(m["path"])}
    val = df[df["split"] == "val"]["path"].iloc[0]
    train = df[df["split"] == "train"]["path"].iloc[0]
    emb[0, idx[val]] = emb[0, idx[train]]
    out = ms.mark_leaks(df, m["path"].tolist(), emb, 0.98)
    out.to_csv(tmp_path / "s.csv", index=False)
    s = load_split(tmp_path / "s.csv")
    assert val not in set(s["val"]["path"]) and val in set(s["leak"]["path"])
    assert len(s["train"]) == (df["split"] == "train").sum()
    bad = out.copy()                                  # a dropped image whose group is in train
    bad.loc[bad["path"] == val, "orig_split"] = "train"
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="val or test"):
        load_split(tmp_path / "bad.csv")
    grp = bad.copy()
    grp.loc[grp["path"] == val, "group"] = df[df["split"] == "train"]["group"].iloc[0]
    grp.loc[grp["path"] == val, "orig_split"] = "val"
    grp.to_csv(tmp_path / "grp.csv", index=False)
    with pytest.raises(ValueError, match="several splits"):
        load_split(tmp_path / "grp.csv")


def test_report_lists_dropped_images_and_classes_outside_the_band() -> None:
    m, df, emb = _leak_world()
    idx = {p: i for i, p in enumerate(m["path"])}
    val = df[df["split"] == "val"]["path"].iloc[0]
    train = df[df["split"] == "train"]["path"].iloc[0]
    emb[0, idx[val]] = emb[0, idx[train]]
    text = ms.report(ms.mark_leaks(df, m["path"].tolist(), emb, 0.98))
    assert "dropped_leak" in text and "dropped as cross-split near copies: 1" in text
    assert "outside 10-20 %" in text


def test_leakage_audit_band_page_and_before_after_histogram(tmp_path) -> None:
    from ml.tools import leakage_audit as la

    m, df, emb = _leak_world()
    idx = {p: i for i, p in enumerate(m["path"])}
    val = df[df["split"] == "val"]["path"].iloc[0]
    train = df[df["split"] == "train"]["path"].iloc[0]
    emb[0, idx[val]] = emb[0, idx[train]]
    marked = ms.mark_leaks(df, m["path"].tolist(), emb, 0.98)
    table = la.audit(marked, m["path"].tolist(), emb)
    assert table["dropped"].sum() == 1 and set(table["split"]) == {"val", "test"}
    assert len(table) == (df["split"].isin(["val", "test"])).sum()    # dropped ones still audited
    la.histogram(table, tmp_path / "h.png", 0.98)
    assert (tmp_path / "h.png").stat().st_size > 0
    lo = float(table["similarity"].quantile(0.4))
    hi = float(table["similarity"].quantile(0.6))
    from PIL import Image

    for path in m["path"]:                       # tiny real files for the page thumbnails
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "green").save(f)
    page = la.band_page(table, lo, hi, 5, 0, tmp_path)
    assert "random pairs" in page and page.count("<section>") == 5


# ---- review findings: excluded hub, boundary, chunking, symmetric similarity ---------------------

def test_links_survive_when_the_cluster_hub_was_excluded() -> None:
    m = manifest()
    a, b, c = "raw/0/0.jpg", "raw/0/50.jpg", "raw/0/100.jpg"      # three different groups
    links = [(a, b), (a, c)]                                    # star around hub `a`
    df = ms.fixed_split(m, SPECIES, {a}, split_seed=1, linked_pairs=links)
    assert a not in set(df["path"])
    g = df.set_index("path")["group"]
    assert g[b] == g[c]                                         # still one group, one split
    assert df.set_index("path").loc[[b, c], "split"].nunique() == 1


def test_a_missing_embeddings_alignment_is_an_error(tmp_path) -> None:
    import numpy as np

    from ml.tools.leakage_audit import load_embeddings

    np.savez(tmp_path / "e.npz", emb=np.ones((8, 2, 4), dtype=np.float16),
             paths=np.array(["a", "b"]))
    with pytest.raises(SystemExit):
        load_embeddings(tmp_path / "e.npz", ["a", "c"])
    emb = load_embeddings(tmp_path / "e.npz", ["a", "b"])
    assert emb.dtype == np.float32 and np.allclose(np.linalg.norm(emb, axis=-1), 1.0)


def test_drop_is_inclusive_at_the_threshold_and_validate_final_rejects_empty_class() -> None:
    import numpy as np

    m, df, emb = _leak_world()
    idx = {p: i for i, p in enumerate(m["path"])}
    val = df[df["split"] == "val"]["path"].iloc[0]
    train = df[df["split"] == "train"]["path"].iloc[0]
    v = emb[0, idx[train]].copy()
    ortho = np.linalg.svd(np.vstack([v, np.eye(16)]))[2][1]       # unit vector orthogonal to v
    emb[0, idx[val]] = 0.98 * v + np.sqrt(1 - 0.98 ** 2) * ortho
    for t in range(1, 8):
        emb[t, idx[val]] = emb[0, idx[val]]
    sims = ms.audit(df, m["path"].tolist(), emb).set_index("path")["similarity"]
    thr = float(sims[val])                                        # exactly this image's similarity
    out = ms.mark_leaks(df, m["path"].tolist(), emb, thr)
    assert out.set_index("path").loc[val, "split"] == "dropped_leak"
    gone = out.copy()                                             # every val image of Sp 0 dropped
    sel = (gone["species"] == "Sp 0") & (gone["orig_split"] == "val")
    gone.loc[sel, "split"] = "dropped_leak"
    with pytest.raises(ValueError, match="missing from val"):
        ms.validate_final(gone, SPECIES)
    ms.validate_final(out, SPECIES)


def test_group_leak_flags_kept_images_sharing_a_group_with_a_dropped_one() -> None:
    m, df, emb = _leak_world()
    idx = {p: i for i, p in enumerate(m["path"])}
    val = df[df["split"] == "val"]["path"].iloc[0]
    train = df[df["split"] == "train"]["path"].iloc[0]
    emb[0, idx[val]] = emb[0, idx[train]]
    out = ms.mark_leaks(df, m["path"].tolist(), emb, 0.98)
    g = out.set_index("path").loc[val, "group"]
    mates = out[(out["group"] == g) & (out["path"] != val)]
    assert len(mates) and mates["group_leak"].all()
    assert not out.loc[out["split"] == "dropped_leak", "group_leak"].any()
    assert not out.loc[out["orig_split"] == "train", "group_leak"].any()


def test_nearest_train_is_symmetric_and_chunk_size_does_not_matter() -> None:
    import numpy as np

    from ml.tools import leakage_audit as la
    from ml.tools.near_copy_audit import normalise

    rng = np.random.default_rng(3)
    emb = normalise(rng.normal(size=(8, 12, 16)))
    emb[3, 11] = emb[0, 2]                      # a rotated view of the query equals the train image
    q, tr = np.array([11, 10, 9, 8, 7]), np.arange(0, 6)
    b1, a1, v1 = la.nearest_train(emb, q, tr, chunk=2)
    b2, a2, v2 = la.nearest_train(emb, q, tr, chunk=512)
    assert np.array_equal(a1, a2) and np.allclose(b1, b2) and np.array_equal(v1, v2)
    assert b1[0] > 0.999 and a1[0] == 2 and la.view_name(int(v1[0])) == "query:rot270"
    pair = la.pair_similarity(emb, np.array([11]), np.array([2]))
    assert pair[0] > 0.999


def test_capped_burst_links_skip_links_that_would_exceed_the_class_share() -> None:
    m = manifest()
    # 120 images per class, groups of 3: a chain of 10 groups would be 30 images = 25 % of the class
    chain = [(f"raw/0/{3 * k}.jpg", f"raw/0/{3 * k + 3}.jpg") for k in range(9)]
    df, skipped = ms._capped_link_groups(m, chain, 0.15)
    sizes = df[df["species"] == "Sp 0"].groupby("group").size()
    assert sizes.max() <= 0.15 * 120 and skipped > 0
    free, none_skipped = ms._capped_link_groups(m, chain, 1.0)
    assert free[free["species"] == "Sp 0"].groupby("group").size().max() == 30 and not none_skipped


def test_burst_links_are_applied_in_similarity_order_and_files_are_required(tmp_path) -> None:
    f = tmp_path / "b.csv"
    pd.DataFrame({"path_a": ["a", "c"], "path_b": ["b", "d"], "sim": [0.96, 0.99]}).to_csv(
        f, index=False)
    assert ms.load_burst_links([f]) == [("c", "d"), ("a", "b")]
    with pytest.raises(FileNotFoundError):
        ms.load_burst_links([tmp_path / "none.csv"])


def test_fixed_split_with_burst_links_keeps_groups_together_and_reports_skips() -> None:
    m = manifest()
    pairs = [("raw/1/0.jpg", "raw/1/60.jpg"), ("raw/1/60.jpg", "raw/1/90.jpg")]
    df = ms.fixed_split(m, SPECIES, set(), split_seed=1, capped_pairs=pairs, max_group_share=0.15)
    g = df.set_index("path")["group"]
    assert g["raw/1/0.jpg"] == g["raw/1/60.jpg"] == g["raw/1/90.jpg"]
    assert df.set_index("path").loc[["raw/1/0.jpg", "raw/1/60.jpg", "raw/1/90.jpg"],
                                    "split"].nunique() == 1
    assert df.attrs["burst_links_skipped"] == 0
    tight = ms.fixed_split(m, SPECIES, set(), split_seed=1, capped_pairs=pairs,
                           max_group_share=0.04)       # 4.8 images: even two groups (6) exceed it
    assert tight.attrs["burst_links_skipped"] == 2
    assert tight.set_index("path").loc["raw/1/0.jpg", "group"] != tight.set_index(
        "path").loc["raw/1/60.jpg", "group"]
