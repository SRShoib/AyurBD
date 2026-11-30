"""Species lookup from the user-curated `data/label_map.csv` and `ml/configs/classes.yaml`.

Only explicit mappings are used: a name maps to a canonical (POWO-accepted) scientific name
when it equals the label map's `scientific_name` or its `bd_name` (genus + epithet match).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from kb.textnorm import species_key


@dataclass(frozen=True)
class LabelEntry:
    """One label-map species: canonical name and the user-checked Bangla names."""

    scientific_name: str
    bangla_name: str | None
    bangla_name_bn: str | None
    common_name: str | None


def _str(v: object) -> str | None:
    return v.strip() if isinstance(v, str) and v.strip() else None


def load_label_lookup(label_map: Path) -> dict[str, LabelEntry]:
    """Map species_key(scientific_name or bd_name) -> LabelEntry."""
    df = pd.read_csv(label_map)
    out: dict[str, LabelEntry] = {}
    for _, r in df.iterrows():
        entry = LabelEntry(r["scientific_name"], _str(r.get("bangla_name")),
                           _str(r.get("bangla_name_bn")), _str(r.get("common_name")))
        for name in (r["scientific_name"], r.get("bd_name")):
            if isinstance(name, str) and name.strip():
                key = species_key(name)
                if key in out and out[key].scientific_name != entry.scientific_name:
                    raise ValueError(f"label map maps {key!r} to two species")
                out[key] = entry
    return out


def load_classes(classes_yaml: Path) -> list[str]:
    """The approved image-model class list."""
    data = yaml.safe_load(classes_yaml.read_text(encoding="utf-8"))
    if not data.get("approved"):
        raise ValueError(f"{classes_yaml} is not approved")
    return list(data["classes"])


def canonical_genus_species(name: str) -> str:
    """'Terminalia CHEBULA Retz.' -> 'Terminalia chebula'."""
    key = species_key(name)
    return key[:1].upper() + key[1:]
