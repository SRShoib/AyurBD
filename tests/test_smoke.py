"""Packaging and dependency smoke tests for the ayurleaf package."""
import importlib

import pytest

MODULES = [
    "ayurleaf.config",
    "ayurleaf.data",
    "ayurleaf.model",
    "ayurleaf.metrics",
    "ayurleaf.train",
    "ayurleaf.inference",
    "ayurleaf.text_prototypes",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    """Every ayurleaf module imports without error."""
    importlib.import_module(name)


def test_config_roundtrip(tmp_path) -> None:
    """Config builds with defaults and survives a save/load round trip."""
    from ayurleaf.config import Config

    cfg = Config()
    assert cfg.batch_size == 32 and cfg.img_size == 224
    path = tmp_path / "config.json"
    cfg.save(path)
    assert Config.load(path) == cfg
