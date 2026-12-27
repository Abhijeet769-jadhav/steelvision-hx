"""Tests for DatasetRegistry validation and lookup."""

from __future__ import annotations

from pathlib import Path

import pytest

from steelvision.config.loader import ConfigError
from steelvision.data.registry import DatasetRegistry, DatasetSpec


def test_load_repo_registry(repo_root: Path) -> None:
    registry = DatasetRegistry.from_dir(repo_root / "configs" / "datasets")
    assert "severstal" in registry
    assert "gc10_det" in registry
    assert "neu_det" in registry
    assert "sd_saliency" in registry

    enabled_ids = [s.id for s in registry.list(enabled_only=True)]
    assert "severstal" in enabled_ids
    assert "sd_saliency" not in enabled_ids

    severstal = registry.get("severstal")
    assert severstal.requires_authentication is True
    assert severstal.commercial_use_status == "requires_verification"


def test_missing_required_field_raises() -> None:
    with pytest.raises(ConfigError):
        DatasetSpec.from_dict({"id": "broken"})


def test_unknown_dataset_raises(repo_root: Path) -> None:
    registry = DatasetRegistry.from_dir(repo_root / "configs" / "datasets")
    with pytest.raises(KeyError):
        registry.get("nonexistent_dataset")
