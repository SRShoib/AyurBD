"""Small synthetic KB source tree for ingest tests (never touches data/raw)."""

from __future__ import annotations

from pathlib import Path

import yaml

LABEL_MAP = (
    "source,raw_label,scientific_name,bd_name,bangla_name,bangla_name_bn,bangla_synonyms_bn,"
    "common_name,role,notes\n"
    "DsA,Curry,Bergera koenigii,Murraya koenigii,Kari pata,কারি পাতা,,Curry leaf,class,\n"
    "DsA,Neem,Azadirachta indica,,Neem,নিম,,Neem,class,\n"
)
CLASSES = {"approved": True, "min_groups": 40,
           "classes": ["Bergera koenigii", "Azadirachta indica"]}


def make_kb_tree(root: Path, files: dict[str, str | bytes]) -> Path:
    """Write raw files under root/raw, plus label map, classes and config; return config path."""
    sources = {
        "MPBD": {"file": "mpbd.csv", "kind": "csv"},
        "KOSHA": {"file": "kosha.json", "kind": "json"},
        "GRAYU": {"file": "grayu.docx", "kind": "docx"},
        "BD_TG": {"file": "tg.pdf", "kind": "pdf", "page_offset": 1},
    }
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        p = raw / name
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    (root / "label_map.csv").write_text(LABEL_MAP, encoding="utf-8")
    (root / "classes.yaml").write_text(yaml.safe_dump(CLASSES), encoding="utf-8")
    cfg = {"raw_dir": "raw", "processed_dir": "processed", "reports_dir": "reports",
           "registry": "ids.csv", "label_map": "label_map.csv", "classes": "classes.yaml",
           "sources": sources}
    path = root / "sources.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def dose_ctx(**kw):
    """A full DoseContext for tests: everything off unless given."""
    from kb.safety.dose_display import DoseContext

    base = {"toxic": False, "heavy_metal": False, "practitioner_only": False,
            "dose_dependent_quotes": (), "red_flags": frozenset(), "cautions": frozenset(),
            "red_flag_diseases": frozenset(), "external_type": False, "composition_unknown": False,
            "mineral": False, "patient_incomplete": False}
    base.update({k: frozenset(v) if isinstance(v, set) else v for k, v in kw.items()})
    return DoseContext(**base)
