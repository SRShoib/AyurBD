"""End-to-end CPU tests of the Phase 3 training pipeline on a tiny synthetic dataset."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

import ayurleaf.train as train_mod
from ayurleaf.config import Config
from ayurleaf.data import (
    Letterbox,
    build_transforms,
    file_sha256,
    load_split,
    make_splits,
    resolve_variant,
)
from ayurleaf.evaluate import full_metrics
from ayurleaf.train import load_text_prototypes, train

SPECIES = ["Alpha a", "Beta b", "Gamma c", "Delta d"]
COLOURS = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40)]


@pytest.fixture()
def dataset(tmp_path):
    """4 species x 20 images (2 sources, groups of 2) + 4 unknown; returns the split path."""
    rng = np.random.default_rng(0)
    rows = []
    for s, (name, col) in enumerate(zip(SPECIES, COLOURS, strict=True)):
        for i in range(20):
            path = tmp_path / "img" / f"s{s}_{i}.png"
            path.parent.mkdir(exist_ok=True, parents=True)
            arr = np.clip(np.array(col) + rng.normal(0, 25, (30, 40, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(path)
            split = "train" if i < 12 else ("val" if i < 16 else "test")
            rows.append(dict(path=path.as_posix(), species=name, source=f"D{i % 2}",
                             group=f"g{s}_{i // 2}", role="class", split=split))
    for i in range(4):
        path = tmp_path / "img" / f"u{i}.png"
        Image.fromarray(rng.integers(0, 255, (30, 40, 3), dtype=np.uint8)).save(path)
        rows.append(dict(path=path.as_posix(), species="Unk u", source="D0", group=f"u{i}",
                         role="unknown_test", split="unknown"))
    out = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def tiny_cfg(tmp_path, split, **kw) -> Config:
    base = dict(split=str(split), variant="orig", backbone="resnet18", pretrained=False,
                img_size=32, epochs=2, batch_size=8, num_workers=0, amp=False, patience=5,
                arch="linear", out_dir=str(tmp_path / "runs" / "run_a"),
                fig_root=str(tmp_path / "figs"), use_text_prototypes=False)
    base.update(kw)
    return Config(**base)


@pytest.mark.parametrize("arch", ["linear", "protonet"])
def test_run_writes_all_outputs(tmp_path, dataset, arch) -> None:
    cfg = tiny_cfg(tmp_path, dataset, arch=arch, embed_dim=16,
                   out_dir=str(tmp_path / "runs" / f"run_{arch}"))
    res = train(cfg, evaluate_test=True)
    run = tmp_path / "runs" / f"run_{arch}"
    for name in ("history.json", "best.pt", "results.json", "test_predictions.npz",
                 "config.json", "provenance.json", "class_names.json"):
        assert (run / name).exists(), name
    hist = json.loads((run / "history.json").read_text())
    assert {"train_acc", "train_loss", "val_acc", "val_loss", "val_macro_f1"} <= set(hist[0])
    assert "test" in res and "auc_macro_ovr" in res["test"]
    assert "open_set_maxcos" in res
    figs = tmp_path / "figs" / f"run_{arch}"
    for name in ("accuracy_curves.png", "loss_curves.png", "confusion_matrix.png",
                 "confusion_matrix_normalised.png", "roc_ovr.png"):
        assert (figs / name).stat().st_size > 1000, name
    with Image.open(figs / "roc_ovr.png") as im:
        assert im.info.get("dpi", (0, 0))[0] == pytest.approx(300, abs=1)
    saved = json.loads((run / "results.json").read_text())
    assert saved["test"]["accuracy"] == res["test"]["accuracy"]
    assert saved["meta"]["provenance"]["split"] == file_sha256(dataset)


@pytest.mark.parametrize("variant, sampler", [("orig", "class_balanced"), ("aug", "shuffle")])
def test_aug_runs_shuffle_and_every_run_records_its_steps(
    tmp_path, dataset, monkeypatch, variant, sampler
) -> None:
    built: list[int] = []
    real = train_mod.balanced_sampler
    monkeypatch.setattr(train_mod, "balanced_sampler",
                        lambda *a, **k: built.append(1) or real(*a, **k))
    monkeypatch.setattr(train_mod, "resolve_variant", lambda splits, cfg: splits)
    res = train(tiny_cfg(tmp_path, dataset, variant=variant), evaluate_test=False)
    meta = res["meta"]
    assert meta["sampler"] == sampler and bool(built) == (sampler == "class_balanced")
    assert meta["steps_per_epoch"] == 6 and meta["batch_size"] == 8        # 48 train images
    assert meta["optimizer_steps"] == meta["steps_per_epoch"] * meta["epochs_run"] == 12


def test_tuning_mode_never_touches_test_or_unknown(tmp_path, dataset, monkeypatch) -> None:
    seen: list[list[str]] = []
    real = train_mod.LeafDataset

    def spy(df, *a, **k):
        seen.append(df["path"].tolist())
        return real(df, *a, **k)

    monkeypatch.setattr(train_mod, "LeafDataset", spy)
    res = train(tiny_cfg(tmp_path, dataset), evaluate_test=False)
    split = pd.read_csv(dataset)
    forbidden = set(split[split["split"].isin(["test", "unknown"])]["path"])
    assert seen and not forbidden & {p for paths in seen for p in paths}
    assert "test" not in res and "open_set_maxcos" not in res
    assert not (tmp_path / "runs" / "run_a" / "test_predictions.npz").exists()
    assert not (tmp_path / "runs" / "run_a" / "split_test.csv").exists()


def test_schedule_ends_at_schedule_epochs_and_then_holds_the_floor() -> None:
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = train_mod.make_scheduler(opt, warmup_steps=2, decay_steps=10, floor=0.01)
    rates = []
    for _ in range(30):
        rates.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert rates[:2] == [0.5, 1.0] and rates[2] == pytest.approx(1.0)
    assert rates[6] == pytest.approx(0.505) and rates[10] == pytest.approx(0.01)
    assert all(r == pytest.approx(0.01) for r in rates[10:])
    assert all(a >= b for a, b in zip(rates[2:], rates[3:], strict=False))


def test_transform_is_deterministic_and_keeps_aspect_ratio() -> None:
    img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (30, 60, 3), dtype=np.uint8))
    tf = build_transforms(64, [0.5] * 3, [0.25] * 3)
    a, b = tf(img), tf(img)
    assert torch.equal(a, b) and a.shape == (3, 64, 64)
    boxed = Letterbox(64, (10, 20, 30))(img)
    arr = np.array(boxed)
    assert tuple(arr[0, 0]) == (10, 20, 30)            # padding rows at top
    assert not np.array_equal(arr[32], np.full_like(arr[32], 10))  # image in the middle
    assert tuple(arr[15, 5]) == (10, 20, 30) and tuple(arr[32, 5]) != (10, 20, 30)


def test_full_metrics_match_sklearn() -> None:
    y = np.array([0, 0, 1, 1, 2, 2, 2, 1])
    probs = np.array([[.8, .1, .1], [.2, .7, .1], [.1, .8, .1], [.1, .2, .7],
                      [.1, .1, .8], [.3, .3, .4], [.6, .2, .2], [.2, .6, .2]])
    m = full_metrics({"y": y, "probs": probs, "source": np.array([0, 1] * 4)},
                     ["a", "b", "c"], ["s0", "s1"])
    pred = probs.argmax(1)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert m["f1_macro"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert m["f1_weighted"] == pytest.approx(f1_score(y, pred, average="weighted"))
    assert np.allclose(np.array(m["confusion_matrix_normalised"]).sum(1), 1.0)
    assert 0 <= m["auc_macro_ovr"] <= 1
    assert set(m["accuracy_per_source"]) == {"s0", "s1"}


def test_load_text_prototypes_fails_on_missing_class(tmp_path) -> None:
    path = tmp_path / "tp.pt"
    torch.save({"species": ["A a", "B b"], "embeddings": torch.eye(2)}, path)
    assert load_text_prototypes(str(path), ["B b", "A a"]).shape == (2, 2)
    with pytest.raises(ValueError, match="C c"):
        load_text_prototypes(str(path), ["A a", "C c"])


def _variant_files(tmp_path, split_path):
    split = pd.read_csv(split_path)
    pre = split[["path"]].rename(columns={"path": "src_path"})
    pre["path"] = pre["src_path"].str.replace("/img/", "/pre/")
    pre.to_csv(tmp_path / "pre.csv", index=False)
    return split, tmp_path / "pre.csv"


def _aug_manifest(tmp_path, split, n=5):
    tr = split[split["split"] == "train"].head(n)
    aug = tr[["path", "species", "source", "group"]].copy()
    aug["src_path"] = aug["path"]
    aug["path"] = aug["path"] + ".aug.png"
    return aug


def _aug_cfg(tmp_path, pre_csv, aug):
    aug.to_csv(tmp_path / "aug.csv", index=False)
    return Config(variant="aug", pre_manifest=str(pre_csv), aug_manifest=str(tmp_path / "aug.csv"))


def test_resolve_variant_aug_accepts_train_children_and_maps_val_to_pre(tmp_path, dataset) -> None:
    split, pre_csv = _variant_files(tmp_path, dataset)
    cfg = _aug_cfg(tmp_path, pre_csv, _aug_manifest(tmp_path, split))
    out = resolve_variant(load_split(dataset), cfg)
    assert len(out["train"]) == 5 and out["val"]["path"].str.contains("/pre/").all()


@pytest.mark.parametrize("breakage, message", [
    ("parent_in_test", "parent that is not a train image"),
    ("group", "group differs"),
    ("species", "species differs"),
    ("collision", "collides"),
])
def test_resolve_variant_aug_rejects_bad_manifests(tmp_path, dataset, breakage, message) -> None:
    split, pre_csv = _variant_files(tmp_path, dataset)
    aug = _aug_manifest(tmp_path, split)
    test_row = split[split["split"] == "test"].iloc[0]
    if breakage == "parent_in_test":
        aug.loc[aug.index[0], ["src_path", "group", "species", "source"]] = [
            test_row["path"], test_row["group"], test_row["species"], test_row["source"]]
    elif breakage == "group":
        aug.loc[aug.index[0], "group"] = test_row["group"]
    elif breakage == "species":
        aug.loc[aug.index[0], "species"] = "Other o"
    else:
        aug.loc[aug.index[0], "path"] = test_row["path"].replace("/img/", "/pre/")
    with pytest.raises(ValueError, match=message):
        resolve_variant(load_split(dataset), _aug_cfg(tmp_path, pre_csv, aug))


def test_load_split_validates_and_returns_only_requested_frames(tmp_path, dataset) -> None:
    only = load_split(dataset, ("train", "val"))
    assert len(only["train"]) and len(only["val"])
    assert len(only["test"]) == 0 and len(only["unknown"]) == 0
    df = pd.read_csv(dataset)
    leak = df.copy()
    gid = leak[leak["split"] == "test"]["group"].iloc[0]
    leak.loc[(leak["group"] == gid).idxmax(), "split"] = "val"
    leak.to_csv(tmp_path / "leaky.csv", index=False)
    with pytest.raises(ValueError, match="more than one split"):
        load_split(tmp_path / "leaky.csv")
    dup = pd.concat([df, df.iloc[:1]])
    dup.to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ValueError, match="more than once"):
        load_split(tmp_path / "dup.csv")


def test_get_splits_in_tuning_mode_has_no_test_or_unknown_frames(tmp_path, dataset) -> None:
    sp = train_mod.get_splits(tiny_cfg(tmp_path, dataset), evaluate_test=False)
    assert len(sp["train"]) and len(sp["val"]) and len(sp["test"]) == 0 and len(sp["unknown"]) == 0
    sp = train_mod.get_splits(tiny_cfg(tmp_path, dataset), evaluate_test=True)
    assert len(sp["test"]) and len(sp["unknown"])


def test_existing_run_directory_is_refused_unless_overwrite(tmp_path, dataset) -> None:
    cfg = tiny_cfg(tmp_path, dataset, epochs=1)
    train(cfg, evaluate_test=False)
    with pytest.raises(FileExistsError, match="already holds"):
        train(cfg, evaluate_test=False)
    train(cfg, evaluate_test=True, overwrite=True)
    assert (tmp_path / "runs" / "run_a" / "test_predictions.npz").exists()


def test_best_epoch_is_the_first_validation_f1_maximum(tmp_path, dataset) -> None:
    res = train(tiny_cfg(tmp_path, dataset, epochs=4, patience=10), evaluate_test=False)
    hist = json.loads((tmp_path / "runs" / "run_a" / "history.json").read_text())
    f1 = [h["val_macro_f1"] for h in hist]
    assert res["meta"]["best_epoch"] == f1.index(max(f1)) + 1
    ckpt = torch.load(tmp_path / "runs" / "run_a" / "best.pt", map_location="cpu")
    assert ckpt["best_epoch"] == res["meta"]["best_epoch"]


def test_open_set_direction_and_threshold_come_from_validation() -> None:
    from ayurleaf.metrics import open_set, pick_threshold

    val_known = np.linspace(0.6, 1.0, 200)
    thr = pick_threshold(val_known, 0.95)
    assert thr == pytest.approx(np.quantile(val_known, 0.05))
    test_known = np.linspace(0.65, 1.0, 100)
    unknown = np.linspace(0.0, 0.7, 100)
    r = open_set(test_known, unknown, thr)
    assert r["auroc"] > 0.9 and 0 <= r["fpr_at_tpr"] < 0.5 and r["threshold"] == thr
    assert open_set(unknown, test_known, thr)["auroc"] < 0.1     # swapped roles flips AUROC


def test_legacy_split_uses_split_seed_not_training_seed(tmp_path, dataset) -> None:
    from ayurleaf.data import load_manifest

    manifest = tmp_path / "manifest.csv"
    pd.read_csv(dataset).drop(columns="split").to_csv(manifest, index=False)
    a = make_splits(load_manifest(str(manifest)), Config(seed=1, split_seed=5))
    b = make_splits(load_manifest(str(manifest)), Config(seed=2, split_seed=5))
    c = make_splits(load_manifest(str(manifest)), Config(seed=1, split_seed=6))
    assert a["test"]["path"].tolist() == b["test"]["path"].tolist()
    assert a["test"]["path"].tolist() != c["test"]["path"].tolist()


def test_aug_variant_with_a_legacy_split_fails_closed(tmp_path, dataset) -> None:
    split, pre_csv = _variant_files(tmp_path, dataset)
    manifest = tmp_path / "manifest.csv"
    split.drop(columns="split").to_csv(manifest, index=False)
    aug = _aug_manifest(tmp_path, split, n=len(split))     # includes val/test/unknown parents
    cfg = _aug_cfg(tmp_path, pre_csv, aug)
    cfg.manifest, cfg.split, cfg.holdout_source = str(manifest), "", "D1"
    with pytest.raises(ValueError):
        train_mod.get_splits(cfg)


def test_full_metrics_with_an_absent_class_averages_over_present_classes() -> None:
    y = np.array([0, 0, 1, 1])
    probs = np.array([[.9, .05, .05], [.2, .7, .1], [.1, .8, .1], [.1, .8, .1]])
    m = full_metrics({"y": y, "probs": probs}, ["a", "b", "c"])
    assert m["f1_macro"] == pytest.approx(f1_score(y, probs.argmax(1), average="macro",
                                                   labels=[0, 1]))
    assert "macro avg (all labels)" in m["report"] and "macro avg" not in m["report"]
    assert set(m["auc_per_class"]) == {"a", "b"}


def test_resolve_variant_reports_missing_manifest(tmp_path, dataset) -> None:
    cfg = Config(variant="raw", raw_manifest=str(tmp_path / "nope.csv"))
    with pytest.raises(FileNotFoundError, match="preprocessing"):
        resolve_variant(load_split(dataset), cfg)


@pytest.mark.parametrize("size", [224, 384])
def test_vit_and_swin_build_at_both_input_sizes(size) -> None:
    from ayurleaf.model import build_backbone

    for name in ("vit_base_patch16_224", "swin_tiny_patch4_window7_224"):
        net = build_backbone(name, pretrained=False, img_size=size).eval()
        with torch.no_grad():
            assert net(torch.zeros(1, 3, size, size)).shape[0] == 1


def _with_leak_rows(tmp_path, dataset):
    """Copy of the split where two test images became `dropped_leak` (leak_sim 0.99)."""
    df = pd.read_csv(dataset)
    df["orig_split"] = df["split"]
    df["leak_sim"] = np.where(df["split"].isin(["val", "test"]), 0.6, np.nan)
    df["group_leak"] = False
    pick = df[df["split"] == "test"].groupby("species").head(1).index[:2]
    df.loc[pick, "split"] = "dropped_leak"
    df.loc[pick, "leak_sim"] = 0.99
    df.loc[df[df["split"] == "test"].index[0], "group_leak"] = True
    out = tmp_path / "split_leak.csv"
    df.to_csv(out, index=False)
    return out, set(df.loc[pick, "path"])


def test_leak_images_are_scored_separately_and_never_seen_in_tuning(
        tmp_path, dataset, monkeypatch) -> None:
    path, leak = _with_leak_rows(tmp_path, dataset)
    seen: list[str] = []
    real = train_mod.LeafDataset

    def spy(df, *a, **k):
        seen.extend(df["path"].tolist())
        return real(df, *a, **k)

    monkeypatch.setattr(train_mod, "LeafDataset", spy)
    tune = train(tiny_cfg(tmp_path, path, out_dir=str(tmp_path / "runs" / "tune")),
                 evaluate_test=False)
    assert not leak & set(seen) and "leak_sensitivity" not in tune
    seen.clear()
    res = train(tiny_cfg(tmp_path, path, out_dir=str(tmp_path / "runs" / "final")),
                evaluate_test=True)
    run = tmp_path / "runs" / "final"
    assert leak <= set(seen)                                  # evaluated ...
    test_paths = set(pd.read_csv(run / "split_test.csv")["path"])
    assert not leak & test_paths                              # ... but not in the clean test set
    s = res["leak_sensitivity"]
    assert s["n"] == len(leak) and 0.0 <= s["accuracy"] <= 1.0
    assert s["difference"] == pytest.approx(s["accuracy"] - s["clean_test_accuracy"])
    saved = np.load(run / "leak_predictions.npz")
    assert saved["leak_sim"].tolist() == [0.99, 0.99]
    assert set(np.load(run / "test_predictions.npz")["leak_sim"]) == {0.6}
    m = s["matched"]
    assert m["n_leak"] == 2 and len(m["difference_ci95"]) == 2
    assert m["difference_ci95"][0] <= m["difference"] <= m["difference_ci95"][1]
    bins = {r["lo"]: r for r in res["test"]["accuracy_by_similarity"]}
    assert bins[0.98]["n"] == 2 and bins[0.0]["n"] == 14 and sum(r["n"] for r in bins.values()) == (
        len(pd.read_csv(run / "split_test.csv")) + 2)
    strict = res["test"]["strict_clean"]                  # all clean test images have leak_sim 0.6
    assert strict["threshold"] == 0.95 and strict["n"] == 14 and strict["n_removed"] == 0
    assert strict["accuracy"] == res["test"]["accuracy"]
    assert (tmp_path / "figs" / "final" / "accuracy_by_similarity.png").stat().st_size > 1000
    assert s["n_removed_by_group_drop"] == 1 and 0.0 <= s["test_accuracy_without_group_leak"] <= 1.0


def test_val_strict_metrics_are_logged_but_do_not_drive_selection(tmp_path, dataset) -> None:
    df = pd.read_csv(dataset)
    df["orig_split"], df["group_leak"] = df["split"], False
    val = df["split"] == "val"
    df["leak_sim"] = np.where(df["split"].isin(["val", "test"]), 0.6, np.nan)
    df.loc[df[val].index[::2], "leak_sim"] = 0.96          # half of val is above the 0.95 cut
    path = tmp_path / "split_val_strict.csv"
    df.to_csv(path, index=False)
    res = train(tiny_cfg(tmp_path, path, bootstrap_n=50), evaluate_test=True)
    run = tmp_path / "runs" / "run_a"
    hist = json.loads((run / "history.json").read_text(encoding="utf-8"))
    assert all({"val_strict_acc", "val_strict_macro_f1"} <= h.keys() for h in hist)
    best = max(hist, key=lambda h: h["val_macro_f1"])["epoch"]       # early stopping is on full val
    assert res["meta"]["best_epoch"] == best
    vs = res["val_strict"]                                # at the best checkpoint
    assert (vs["n"], vs["threshold"]) == (8, 0.95)
    assert vs["f1_macro"] == pytest.approx(hist[best - 1]["val_strict_macro_f1"])
    row = res["open_set_maxcos_val_strict"]
    assert row["n_val"] == 16 and row["n_val_strict"] == 8
    assert row["threshold_full_val"] == pytest.approx(res["open_set_maxcos"]["threshold"])
    assert res["test"]["strict_clean_097"]["threshold"] == 0.97
    assert res["test"]["ci95"]["accuracy"][0] <= res["test"]["accuracy"] <= (
        res["test"]["ci95"]["accuracy"][1])
    assert "group" in np.load(run / "test_predictions.npz").files


def fake_val_f1(monkeypatch, scores: list[float]) -> None:
    """Make the validation macro-F1 of epoch i be `scores[i]` (the dataset has no strict rows)."""
    seq = iter(scores)
    monkeypatch.setattr(train_mod, "quick_scores", lambda res: (0.0, next(seq)))


def test_best_epoch_and_patience_count_only_from_best_from_epoch(
    tmp_path, dataset, monkeypatch
) -> None:
    fake_val_f1(monkeypatch, [1.0, 0.9, 0.4, 0.6, 0.6, 0.6, 0.9, 0.9])   # overall peak: epoch 1
    res = train(tiny_cfg(tmp_path, dataset, epochs=8, best_from_epoch=3, patience=2,
                         collapse_loss_frac=1e9), evaluate_test=False)
    meta = res["meta"]
    assert meta["best_epoch"] == 4 and meta["selection_window_reached"] is True
    assert meta["best_from_epoch"] == 3 and meta["epochs_run"] == 6    # epochs 5 and 6: patience
    ckpt = torch.load(tmp_path / "runs" / "run_a" / "best.pt", map_location="cpu")
    assert ckpt["best_epoch"] == 4


def test_patience_does_not_run_before_the_window(tmp_path, dataset, monkeypatch) -> None:
    fake_val_f1(monkeypatch, [1.0, 0.5, 0.5, 0.5, 0.5, 0.5])
    res = train(tiny_cfg(tmp_path, dataset, epochs=6, best_from_epoch=4, patience=1,
                         collapse_loss_frac=1e9), evaluate_test=False)
    assert res["meta"]["best_epoch"] == 4 and res["meta"]["epochs_run"] == 5


def test_a_run_ending_before_the_window_keeps_its_best_epoch_and_says_so(
    tmp_path, dataset, monkeypatch, capsys
) -> None:
    fake_val_f1(monkeypatch, [0.5, 0.8, 0.7])
    res = train(tiny_cfg(tmp_path, dataset, epochs=3, patience=1), evaluate_test=False)
    meta = res["meta"]
    assert meta["best_epoch"] == 2 and meta["selection_window_reached"] is False
    assert meta["epochs_run"] == 3 and "no healthy epoch from 20 on" in capsys.readouterr().out


def test_a_collapse_as_the_window_opens_keeps_the_healthy_earlier_epoch(
    tmp_path, dataset, monkeypatch
) -> None:
    fake_val_f1(monkeypatch, [0.9, 0.95, 0.1, 0.1])
    seen = iter([False, False, True, True])                            # dead from epoch 3
    monkeypatch.setattr(train_mod, "is_dead_epoch", lambda *a, **k: next(seen))
    res = train(tiny_cfg(tmp_path, dataset, epochs=6, best_from_epoch=3, collapse_epochs=2),
                evaluate_test=False)
    meta = res["meta"]
    assert meta["collapsed"] is True and meta["collapse_epoch"] == 3
    assert meta["best_epoch"] == 2 and meta["selection_window_reached"] is False


def test_best_from_epoch_defaults_to_20_for_every_final_run(tmp_path) -> None:
    from ml.tools.baselines import BASELINES, baseline_config

    assert train_mod.parse_args([])[0].best_from_epoch == 20
    assert train_mod.parse_args(["--no-domain"])[0].best_from_epoch == 20
    assert train_mod.parse_args(["--best-from-epoch", "5"])[0].best_from_epoch == 5
    for name in BASELINES:
        cfg = baseline_config(name, 1, "aug", tmp_path)
        assert (cfg.best_from_epoch, cfg.patience, cfg.epochs) == (20, 20, 200)


def test_config_file_is_loaded_and_flags_win(tmp_path) -> None:
    path = tmp_path / "best_config.yaml"
    path.write_text("lr_backbone: 2.5e-05\nbatch_size: 16\nimg_size: 224\n"
                    "use_domain: false\nbootstrap_n: 7\n", encoding="utf-8")
    cfg, _, _ = train_mod.parse_args(["--config", str(path), "--batch-size", "48"])
    assert (cfg.lr_backbone, cfg.batch_size, cfg.use_domain) == (2.5e-05, 48, False)
    assert (cfg.bootstrap_n, cfg.epochs, cfg.use_text_prototypes) == (7, 200, True)
    assert train_mod.parse_args([])[0].batch_size == 32
    path.write_text("not_a_field: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not_a_field"):
        train_mod.parse_args(["--config", str(path)])


def test_strict_mask_rejects_missing_similarity() -> None:
    frame = pd.DataFrame({"leak_sim": [0.5, np.nan]})
    with pytest.raises(ValueError, match="NaN"):
        train_mod.strict_mask(frame)
    assert train_mod.strict_mask(pd.DataFrame({"a": [1]})) is None


def test_val_strict_peak_does_not_change_the_selected_epoch(tmp_path, dataset, monkeypatch) -> None:
    df = pd.read_csv(dataset)
    df["orig_split"], df["group_leak"] = df["split"], False
    df["leak_sim"] = np.where(df["split"].isin(["val", "test"]), 0.6, np.nan)
    df.loc[df[df["split"] == "val"].index[::2], "leak_sim"] = 0.96
    path = tmp_path / "split_sel.csv"
    df.to_csv(path, index=False)
    epoch = {"n": 0}

    def fake(res):                     # full val (16 images) peaks at epoch 1, strict val at 2
        if len(res["y"]) == 16:
            epoch["n"] += 1
            return 0.0, 1.0 - 0.1 * epoch["n"]
        return 0.0, 0.1 * epoch["n"]

    monkeypatch.setattr(train_mod, "quick_scores", fake)
    res = train(tiny_cfg(tmp_path, path, bootstrap_n=0), evaluate_test=False)
    assert res["meta"]["best_epoch"] == 1


def test_saved_test_arrays_follow_the_split_rows(tmp_path, dataset) -> None:
    df = pd.read_csv(dataset)
    df["orig_split"], df["group_leak"] = df["split"], False
    test = df["split"] == "test"
    df["leak_sim"] = np.where(df["split"].isin(["val", "test"]), 0.5, np.nan)
    df.loc[test, "leak_sim"] = 0.5 + 0.001 * np.arange(int(test.sum()))
    path = tmp_path / "split_align.csv"
    df.to_csv(path, index=False)
    train(tiny_cfg(tmp_path, path, bootstrap_n=20), evaluate_test=True)
    run = tmp_path / "runs" / "run_a"
    frame = pd.read_csv(run / "split_test.csv")
    npz = np.load(run / "test_predictions.npz")
    assert npz["path"].tolist() == frame["path"].tolist()
    assert npz["leak_sim"].tolist() == pytest.approx(frame["leak_sim"].tolist())
    assert npz["group"].tolist() == pd.factorize(frame["group"])[0].tolist()


def test_overwrite_removes_every_derived_file(tmp_path, dataset) -> None:
    cfg = tiny_cfg(tmp_path, dataset, bootstrap_n=0)
    train(cfg, evaluate_test=False)
    run = tmp_path / "runs" / "run_a"
    (run / "leak_predictions.npz").write_bytes(b"stale")
    train(cfg, evaluate_test=False, overwrite=True)
    assert not (run / "leak_predictions.npz").exists()


def test_a_lodo_split_trains_and_its_results_name_the_protocol(tmp_path, dataset) -> None:
    df = pd.read_csv(dataset).assign(group=lambda d: d["path"])     # groups within a source
    held = df["source"].eq("D1") & df["role"].eq("class")
    lodo = pd.concat([df[~held & df["split"].isin(["train", "val"])],
                      df[held & df["species"].isin(SPECIES[:2])].assign(split="test")])
    lodo.assign(protocol="lodo", leak_sim=0.5).to_csv(tmp_path / "lodo.csv", index=False)
    (tmp_path / "split_meta.json").write_text(
        json.dumps({"protocol": "lodo", "held_out_source": "D1"}), encoding="utf-8")
    res = train(tiny_cfg(tmp_path, tmp_path / "lodo.csv", arch="protonet", embed_dim=16,
                         epochs=1), evaluate_test=True, make_figures=False)
    assert res["meta"]["held_out_source"] == "D1" and res["meta"]["protocol"] == "lodo"
    assert len(res["test"]["classes_present"]) == 2 and res["meta"]["classes"] == 4
    assert res["test"]["strict_clean"]["n"] == res["test"]["n"]
    assert "open_set_maxcos" not in res                      # this split has no unknown images


def test_collapse_guard_stops_the_run_and_marks_it(tmp_path, dataset) -> None:
    """A run whose train loss stays at chance level is stopped after `collapse_epochs`."""
    cfg = tiny_cfg(tmp_path, dataset, epochs=6, bootstrap_n=0, collapse_epochs=2,
                   collapse_loss_frac=0.0, warmup_epochs=1)  # every loss counts as "at chance"
    res = train(cfg, evaluate_test=False, make_figures=False)
    # epoch 1 is warm-up and does not count; epochs 2 and 3 are the streak
    assert res["meta"]["collapsed"] is True and res["meta"]["collapse_epoch"] == 2
    assert res["meta"]["epochs_run"] == 3
    assert len(json.loads((tmp_path / "runs" / "run_a" / "history.json").read_text())) == 3


def test_collapse_guard_ignores_warmup_epochs_and_is_still_evaluated_and_flagged(
    tmp_path, dataset, capsys
) -> None:
    cfg = tiny_cfg(tmp_path, dataset, epochs=6, bootstrap_n=0, collapse_epochs=2,
                   collapse_loss_frac=0.0, warmup_epochs=2)
    res = train(cfg, evaluate_test=True, make_figures=False)
    assert res["meta"]["collapse_epoch"] == 3 and res["meta"]["epochs_run"] == 4
    assert "test" in res and "COLLAPSED" in capsys.readouterr().out    # reported, not dropped


def test_final_protonet_runs_also_keep_the_last_epoch_for_the_source_probe(
    tmp_path, dataset
) -> None:
    kw = dict(arch="protonet", embed_dim=16, epochs=3, bootstrap_n=0,
              warmup_epochs=1, schedule_epochs=3)
    final = tmp_path / "runs" / "final"
    res = train(tiny_cfg(tmp_path, dataset, out_dir=str(final), **kw), evaluate_test=True,
                make_figures=False)
    last = torch.load(final / "last.pt", map_location="cpu")
    best = torch.load(final / "best.pt", map_location="cpu")
    assert last["epoch"] == res["meta"]["epochs_run"] == 3
    assert last["source_names"] == best["source_names"] == ["D0", "D1"]
    assert set(last["state_dict"]) == set(best["state_dict"])
    history = json.loads((final / "history.json").read_text())
    assert history[0]["grl"] == 0.0 and last["grl"] == history[-1]["grl"] > 0
    assert res["meta"]["grl_at_best_epoch"] == history[res["meta"]["best_epoch"] - 1]["grl"]
    tune = tmp_path / "runs" / "tune"                      # tuning trials keep best.pt only
    train(tiny_cfg(tmp_path, dataset, out_dir=str(tune), **kw), evaluate_test=False)
    assert (tune / "best.pt").exists() and not (tune / "last.pt").exists()


def test_dead_epoch_rule() -> None:
    from ayurleaf.train import is_dead_epoch
    chance = math.log(30)
    assert is_dead_epoch(3.4, chance, 0.9) and not is_dead_epoch(2.0, chance, 0.9)
    assert not is_dead_epoch(3.4, chance, 0.9, check_level=False)      # warm-up: level is ignored
    assert is_dead_epoch(float("nan"), chance, 0.9, check_level=False)  # NaN always counts
    assert is_dead_epoch(float("inf"), chance, 0.9)


def test_a_healthy_run_and_a_disabled_guard_are_not_marked(tmp_path, dataset) -> None:
    healthy = train(tiny_cfg(tmp_path, dataset, epochs=3, bootstrap_n=0), evaluate_test=False,
                    make_figures=False)
    assert healthy["meta"]["collapsed"] is False and healthy["meta"]["collapse_epoch"] is None
    assert healthy["meta"]["epochs_run"] == 3
    off = train(tiny_cfg(tmp_path, dataset, epochs=3, bootstrap_n=0, collapse_epochs=0,
                         collapse_loss_frac=0.0, out_dir=str(tmp_path / "runs" / "run_b")),
                evaluate_test=False, make_figures=False)
    assert off["meta"]["collapsed"] is False and off["meta"]["epochs_run"] == 3
