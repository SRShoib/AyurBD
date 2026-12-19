"""Baseline registry and config builder."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import timm
import torch
import yaml

from ml.tools import baselines as bl


def test_registry_has_the_seven_baselines_with_real_timm_tags() -> None:
    assert set(bl.BASELINES) == {"resnet50", "densenet121", "efficientnetv2_s",
                                 "mobilenetv3_large", "convnext_t", "vit_b16", "swin_t"}
    for tag, _ in bl.BASELINES.values():
        assert tag in timm.list_pretrained(tag), tag


@pytest.mark.parametrize("name", sorted(bl.BASELINES))
def test_every_baseline_builds_and_runs_at_224(name: str) -> None:
    from ayurleaf.model import LinearClassifier

    model = LinearClassifier(bl.BASELINES[name][0], 30, pretrained=False, img_size=224).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224))["logits"].shape == (1, 30)


def test_config_is_linear_head_without_prototypes_or_domain(tmp_path) -> None:
    cfg = bl.baseline_config("resnet50", 2, "aug", tmp_path, {"img_size": 224, "batch_size": 32},
                             lr_backbone=3e-4)
    assert (cfg.arch, cfg.use_text_prototypes, cfg.use_domain) == ("linear", False, False)
    assert cfg.seed == 2 and cfg.variant == "aug" and cfg.lr_backbone == 3e-4
    assert cfg.out_dir.endswith("resnet50_aug_s2")
    with pytest.raises(KeyError):
        bl.baseline_config("alexnet", 1, "aug", tmp_path)


def test_unknown_or_proposed_model_tuned_keys_are_errors(tmp_path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"img_size": 224, "not_a_field": 1}))
    with pytest.raises(ValueError, match="not_a_field"):
        bl.load_overrides(p)
    p.write_text(yaml.safe_dump({"weight_decay": 0.01}))
    with pytest.raises(ValueError, match="tuned for the proposed model"):
        bl.load_overrides(p)
    p.write_text(yaml.safe_dump({"img_size": 384, "patience": 20}))
    assert bl.load_overrides(p) == {"img_size": 384, "patience": 20}


def _trials(val: list[float], strict: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"lr_backbone": list(bl.LR_SWEEP), "val_macro_f1": val,
                         "val_strict_macro_f1": strict})


@pytest.mark.parametrize("val, strict, lr, rule", [
    # clear winner on val: strict-clean is not looked at
    ([0.90, 0.97, 0.96], [0.99, 0.50, 0.99], 1e-4, "val macro-F1"),
    # within 0.5 points (the boundary counts): strict-clean decides among the tied rates only
    ([0.990, 0.995, 0.900], [0.80, 0.70, 0.99], 3e-5, "strict-clean val macro-F1"),
    ([0.991, 0.992, 0.993], [0.70, 0.90, 0.80], 1e-4, "strict-clean val macro-F1"),
    # exact strict-clean tie: the lower rate
    ([0.991, 0.993, 0.993], [0.50, 0.80, 0.80], 1e-4, "strict-clean val macro-F1"),
    ([0.993, 0.993, 0.993], [0.80, 0.80, 0.80], 3e-5, "strict-clean val macro-F1"),
])
def test_best_rate_rule(val, strict, lr, rule) -> None:
    row, why = bl.best_rate(_trials(val, strict))
    assert (row["lr_backbone"], why) == (lr, rule)


def test_best_rate_needs_strict_scores_only_to_break_a_tie() -> None:
    nan = [float("nan")] * 3
    assert bl.best_rate(_trials([0.5, 0.9, 0.6], nan))[0]["lr_backbone"] == 1e-4
    with pytest.raises(ValueError, match="strict-clean"):
        bl.best_rate(_trials([0.9, 0.9, 0.6], nan))


@pytest.mark.parametrize("argv, variant", [
    (["--sweep"], "raw"), (["--sweep", "--variant", "pre"], "pre"), ([], "aug")])
def test_sweep_defaults_to_raw_and_final_runs_to_aug(monkeypatch, argv, variant) -> None:
    seen = []
    monkeypatch.setattr(bl, "run_sweep", lambda names, v, *a: seen.append(v) or pd.DataFrame())
    monkeypatch.setattr(bl, "swept_rates", lambda lr_file, names: {})
    monkeypatch.setattr(bl, "run_all", lambda names, seeds, v, *a: seen.append(v))
    bl.main(argv)
    assert seen == [variant]


def test_sweep_refuses_lr_file() -> None:
    with pytest.raises(SystemExit):
        bl.main(["--sweep", "--lr-file", "x.yaml"])


def test_an_unfinished_model_gets_no_rate(tmp_path) -> None:
    def fake(cfg, evaluate_test, make_figures, overwrite):
        if cfg.lr_backbone == 3e-4 and "swin" in cfg.out_dir:
            raise KeyboardInterrupt
        return {"meta": {"best_epoch": 1, "optimizer_steps": 1, "mean_seconds_per_epoch": 1.0},
                "val": {"f1_macro": cfg.lr_backbone * 1000, "accuracy": 0.5}}

    best, out = tmp_path / "lr.yaml", str(tmp_path / "sweep")
    best.write_text(yaml.safe_dump({"vit_b16": {"lr_backbone": 1.0}}))     # from an older sweep
    with pytest.raises(KeyboardInterrupt):
        bl.run_sweep(["swin_t"], "raw", out, {"img_size": 224}, best, fake)
    bl.run_sweep(["resnet50"], "raw", out, {"img_size": 224}, best, fake)
    assert list(yaml.safe_load(best.read_text())) == ["resnet50"]   # swin_t has 2 of 3 rates


def test_sweep_uses_three_rates_never_tests_and_writes_the_best(tmp_path) -> None:
    calls = []

    def fake(cfg, evaluate_test, make_figures, overwrite):
        calls.append((cfg, evaluate_test))
        score = {3e-5: 0.1, 1e-4: 0.9, 3e-4: 0.5}[cfg.lr_backbone]
        if "swin" in cfg.out_dir:                             # two rates within 0.5 points
            score = {3e-5: 0.1, 1e-4: 0.899, 3e-4: 0.9}[cfg.lr_backbone]
        strict = {3e-5: 0.99, 1e-4: 0.8, 3e-4: 0.7}[cfg.lr_backbone]
        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        result = {"meta": {"best_epoch": 2, "optimizer_steps": 10, "mean_seconds_per_epoch": 1.0},
                  "val": {"f1_macro": score, "accuracy": score},
                  "val_strict": {"f1_macro": strict, "n": 5}}
        cfg.save(out / "config.json")
        (out / "results.json").write_text(json.dumps(result))
        return result

    best = tmp_path / "lr.yaml"
    args = (["resnet50", "swin_t"], "raw", str(tmp_path / "sweep"), {"img_size": 224}, best, fake)
    table = bl.run_sweep(*args)
    assert all(c.best_from_epoch == 1 for c, *_ in calls)      # the recorded sweep's rule
    assert len(table) == 6 and all(test is False and c.epochs == 20 and c.seed == 1
                                   and c.lr_head == 10 * c.lr_backbone for c, test in calls)
    chosen = yaml.safe_load(best.read_text())
    assert chosen["swin_t"] == {"lr_backbone": 1e-4, "lr_head": 1e-3}   # by strict-clean
    assert "swin_t: lr_backbone 0.0001, decided by strict-clean" in best.read_text()
    bl.run_sweep(*args)
    assert len(calls) == 6                                   # resumed, nothing run twice
    bl.run_sweep(["resnet50"], *args[1:])                    # one model keeps the others' rows
    assert len(pd.read_csv(tmp_path / "sweep" / "trials.csv")) == 6
    assert bl.swept_rates(best, ["resnet50", "swin_t"])["swin_t"]["lr_head"] == 1e-3
    with pytest.raises(SystemExit, match="vit_b16"):
        bl.swept_rates(best, ["vit_b16"])


def test_a_run_interrupted_before_its_results_is_started_again(tmp_path, monkeypatch) -> None:
    import ayurleaf.train as tr

    seen = []
    monkeypatch.setattr(tr, "train", lambda cfg, evaluate_test=True, overwrite=False:
                        seen.append(overwrite))
    run = tmp_path / "resnet50_aug_s1"
    run.mkdir()
    (run / "best.pt").write_bytes(b"cut off")          # no results.json: the run never finished
    bl.run_all(["resnet50"], [1], "aug", str(tmp_path), {})
    assert seen == [True]


def test_finished_runs_are_skipped(tmp_path, monkeypatch) -> None:
    import ayurleaf.train as tr

    calls = []
    monkeypatch.setattr(tr, "train", lambda cfg, evaluate_test=True, overwrite=False:
                        calls.append(cfg.out_dir))
    cfg1 = bl.baseline_config("resnet50", 1, "aug", tmp_path, {})
    done = tmp_path / "resnet50_aug_s1"
    done.mkdir()
    (done / "results.json").write_text(json.dumps({"test": {}}))
    cfg1.save(done / "config.json")
    bl.run_all(["resnet50"], [1, 2], "aug", str(tmp_path), {})
    assert len(calls) == 1 and calls[0].endswith("resnet50_aug_s2")
    (done / "results.json").write_text(json.dumps({"val": {}}))      # crashed before test
    bl.run_all(["resnet50"], [1], "aug", str(tmp_path), {})
    assert calls[-1].endswith("resnet50_aug_s1") and len(calls) == 2
    (done / "results.json").write_text(json.dumps({"test": {}}))
    # a finished run made with a different config is an error, not silently reused
    with pytest.raises(RuntimeError, match="different config"):
        bl.run_all(["resnet50"], [1], "aug", str(tmp_path), {"img_size": 384})


def test_a_tagged_run_on_a_derived_split_gets_its_own_folder(tmp_path):
    plain = bl.baseline_config("convnext_t", 1, "aug", tmp_path, {})
    tagged = bl.baseline_config("convnext_t", 1, "aug", tmp_path, {"split": "x/split.csv"},
                                "lodo_Mymensingh")
    assert Path(plain.out_dir).name == "convnext_t_aug_s1"
    assert Path(tagged.out_dir).name == "lodo_Mymensingh_convnext_t_aug_s1"
    assert tagged.split == "x/split.csv"


def test_a_derived_split_without_a_tag_is_refused(monkeypatch):
    monkeypatch.setattr(bl, "run_all", lambda *a: pytest.fail("must not run"))
    with pytest.raises(SystemExit):
        bl.main(["--model", "convnext_t", "--split", "x/split.csv"])
