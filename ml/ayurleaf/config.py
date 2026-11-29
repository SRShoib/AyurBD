"""Experiment configuration for AyurLeaf-ProtoNet."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass
class Config:
    # Data
    manifest: str = "data/manifest.csv"          # columns: path, species, source[, group]
    prototypes: str = "artifacts/text_prototypes.pt"
    out_dir: str = "runs/exp"
    holdout_source: str | None = None            # leave-one-dataset-out: name of the unseen source
    unknown_species: list[str] = field(default_factory=list)  # held out entirely for open-set tests
    val_frac: float = 0.15
    test_frac: float = 0.15

    # Model
    backbone: str = "convnext_tiny.fb_in22k"
    pretrained: bool = True
    img_size: int = 224
    embed_dim: int = 512
    use_text_prototypes: bool = True             # ablation: False = learnable prototypes
    use_domain: bool = True                      # ablation: False = no source-invariance

    # Optimisation
    epochs: int = 40
    batch_size: int = 32
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    label_smoothing: float = 0.1
    lambda_domain: float = 0.3
    lambda_offset: float = 1e-3
    balanced_sampling: bool = True
    patience: int = 8
    amp: bool = True
    num_workers: int = 4
    seed: int = 42

    # Open-set
    target_tpr: float = 0.95                     # known-class recall kept when picking the reject threshold

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**json.loads(Path(path).read_text()))
