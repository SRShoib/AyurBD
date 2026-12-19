"""Experiment configuration for AyurLeaf-ProtoNet."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Data
    manifest: str = "data/processed/manifest.csv"  # path, species, source[, group, role]
    split: str = "data/processed/split.csv"        # fixed 70/15/15 split; "" = legacy make_splits
    variant: str = "raw"                           # orig | raw | pre | aug (data.resolve_variant)
    raw_manifest: str = "data/processed/raw512_manifest.csv"
    pre_manifest: str = "data/processed/preprocessed_manifest.csv"
    aug_manifest: str = "data/processed/augmented_manifest.csv"
    prototypes: str = "artifacts/text_prototypes.pt"
    out_dir: str = "runs/exp"                    # use a unique last folder name per run
    fig_root: str = "reports/figures/phase3"     # figures go to <fig_root>/<last folder of out_dir>
    holdout_source: str | None = None            # leave-one-dataset-out: unseen source
    unknown_species: list[str] = field(default_factory=list)  # held out for open-set tests
    val_frac: float = 0.15                       # legacy make_splits only (LODO etc.)
    split_seed: int = 42                         # legacy make_splits only; never the training seed
    test_frac: float = 0.15

    # Model
    arch: str = "protonet"                       # protonet | linear (baselines: plain linear head)
    backbone: str = "convnext_tiny.fb_in22k"
    pretrained: bool = True
    img_size: int = 224
    embed_dim: int = 512
    use_text_prototypes: bool = True             # ablation: False = learnable prototypes
    use_domain: bool = True                      # ablation: False = no source-invariance

    # Optimisation
    epochs: int = 200
    batch_size: int = 32
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    schedule_epochs: int = 20   # cosine decay and source-invariance ramp end here, in every run
    lr_floor: float = 0.01      # share of the peak learning rate held after schedule_epochs
    label_smoothing: float = 0.1
    lambda_domain: float = 0.3
    grl_max: float = 0.5        # cap of the GRL strength (0 in warm-up, then linear)
    lambda_offset: float = 1e-3
    balanced_sampling: bool = True
    patience: int = 20                           # early stopping on validation macro-F1
    best_from_epoch: int = 20   # best epoch and patience count from here on (GRL at its cap)
    collapse_epochs: int = 2          # epochs at chance before stop + mark (0 = off)
    collapse_loss_frac: float = 0.9   # at chance = train CE above this x ln(classes)
    amp: bool = True
    num_workers: int = 4
    seed: int = 42
    pad_fill: tuple[int, int, int] = (124, 116, 104)

    # Open-set
    target_tpr: float = 0.95                     # known-class recall kept at the reject threshold

    # Reporting (never used for selection)
    bootstrap_n: int = 1000                      # group-bootstrap replicates for test 95% CIs

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Config:
        data = json.loads(Path(path).read_text())
        if "pad_fill" in data:
            data["pad_fill"] = tuple(data["pad_fill"])
        return cls(**data)
