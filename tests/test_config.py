"""Tests for YAML config loading and environment variable overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from steelvision.config.loader import ConfigError, load_project_config, load_storage_config


def test_load_project_config(repo_root: Path) -> None:
    cfg = load_project_config(repo_root=repo_root, env={})
    assert cfg.name == "steelvision-hx"
    assert cfg.phase == 1
    assert cfg.seed == 42
    assert ".jpg" in cfg.supported_image_extensions


def test_storage_profile_local_and_colab(repo_root: Path) -> None:
    local_cfg = load_storage_config(profile="local", repo_root=repo_root, env={})
    assert local_cfg.profile == "local"
    assert local_cfg.raw_data_root == (repo_root / "data" / "raw").resolve()

    colab_cfg = load_storage_config(profile="colab", repo_root=repo_root, env={})
    assert colab_cfg.profile == "colab"
    assert "SteelVision-HX" in str(colab_cfg.raw_data_root)
    assert colab_cfg.runtime_work_root is not None


def test_storage_env_overrides(tmp_path: Path, repo_root: Path) -> None:
    custom_data = tmp_path / "custom_data"
    custom_raw = tmp_path / "custom_raw"
    cfg = load_storage_config(
        repo_root=repo_root,
        env={
            "STEELVISION_PROFILE": "local",
            "DATA_ROOT": str(custom_data),
            "RAW_DATA_ROOT": str(custom_raw),
        },
    )
    assert cfg.data_root == custom_data
    assert cfg.raw_data_root == custom_raw


def test_unknown_profile_raises(repo_root: Path) -> None:
    with pytest.raises(ConfigError):
        load_storage_config(profile="does_not_exist", repo_root=repo_root, env={})
