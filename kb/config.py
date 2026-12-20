"""Load `kb/config/sources.yaml` and resolve its repo-relative paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from kb.schema import source_origin

DEFAULT_CONFIG = Path("kb/config/sources.yaml")


@dataclass(frozen=True)
class SourceSpec:
    """One raw KB source: its id, file path, kind and (for PDFs) printed-page offset."""

    source_id: str
    path: Path
    kind: str
    page_offset: int | None = None


@dataclass(frozen=True)
class KBConfig:
    """Resolved KB paths and the source table."""

    root: Path
    raw_dir: Path
    processed_dir: Path
    reports_dir: Path
    registry: Path
    label_map: Path
    classes: Path
    sources: dict[str, SourceSpec] = field(default_factory=dict)

    @property
    def private_dir(self) -> Path:
        """Ignored folder for files that repeat source rows or page text."""
        return self.processed_dir / "reports"

    def source(self, source_id: str) -> SourceSpec:
        """Return the spec for `source_id`; raise KeyError if it is not configured."""
        return self.sources[source_id]


def load_config(path: Path | str = DEFAULT_CONFIG, root: Path | str = ".") -> KBConfig:
    """Read the YAML config; every path in it is resolved against `root`."""
    root = Path(root)
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw_dir = root / raw["raw_dir"]
    sources = {}
    for sid, spec in raw["sources"].items():
        source_origin(sid)  # fail early on an id the schema does not know
        sources[sid] = SourceSpec(sid, raw_dir / spec["file"], spec["kind"],
                                  spec.get("page_offset"))
    return KBConfig(
        root=root,
        raw_dir=raw_dir,
        processed_dir=root / raw["processed_dir"],
        reports_dir=root / raw["reports_dir"],
        registry=root / raw["registry"],
        label_map=root / raw["label_map"],
        classes=root / raw["classes"],
        sources=sources,
    )
