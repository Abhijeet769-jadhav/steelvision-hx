"""Cross-platform storage path, placeholder, traversal, and dry-run safety tests."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

import pytest

from steelvision.config.loader import ConfigError, load_storage_config
from steelvision.data.download import AcquisitionError, AcquisitionStatus, acquire_dataset
from steelvision.data.registry import DatasetRegistry
from steelvision.utils.paths import dataset_subdir


def test_colab_runtime_preserves_posix_paths(repo_root: Path) -> None:
    cfg = load_storage_config(profile="colab_runtime", repo_root=repo_root, env={})
    assert cfg.path_flavor == "posix"
    assert cfg.data_root.as_posix() == "/content/steelvision-data"
    assert str(cfg.raw_data_root) == "/content/steelvision-data/raw"
    assert not str(cfg.raw_data_root).startswith("C:")
    assert str(dataset_subdir(cfg.raw_data_root, "neu_det", "roboflow-v1")) == (
        "/content/steelvision-data/raw/neu_det/roboflow-v1"
    )
    if os.name == "nt":
        assert isinstance(cfg.raw_data_root, PurePosixPath)
        assert not cfg.is_host_compatible
        with pytest.raises(ConfigError, match="Refusing to create directories"):
            cfg.ensure_directories()


def test_local_windows_uses_d_drive(repo_root: Path) -> None:
    cfg = load_storage_config(profile="local_windows", repo_root=repo_root, env={})
    assert cfg.path_flavor == "windows"
    assert str(cfg.data_root).replace("\\", "/").startswith("D:/steelvision-data")


def test_colab_drive_requires_workspace_env_var(repo_root: Path) -> None:
    with pytest.raises(ConfigError, match="STEELVISION_WORKSPACE"):
        load_storage_config(profile="colab_drive", repo_root=repo_root, env={})

    cfg = load_storage_config(
        profile="colab_drive",
        repo_root=repo_root,
        env={"STEELVISION_WORKSPACE": "/content/drive/MyDrive/SteelVision-HX/workspace/repo"},
    )
    assert cfg.data_root.as_posix() == "/content/drive/MyDrive/SteelVision-HX/data"


def test_storage_env_traversal_rejected(repo_root: Path) -> None:
    with pytest.raises(ConfigError, match="traversal"):
        load_storage_config(
            profile="local",
            repo_root=repo_root,
            env={"DATA_ROOT": "data/../../escape"},
        )


def test_acquisition_status_dry_run_outcomes(tmp_path: Path, repo_root: Path) -> None:
    reg = DatasetRegistry.from_dir(repo_root / "configs" / "datasets")

    # Disabled dataset -> BLOCKED_LICENSE_ACCEPTANCE
    sd_rep = acquire_dataset(
        reg.get("sd_saliency"),
        raw_root=tmp_path / "raw",
        extracted_root=tmp_path / "ext",
        dry_run=True,
    )
    assert sd_rep.acquisition_status == AcquisitionStatus.BLOCKED_LICENSE_ACCEPTANCE.value
    assert not (tmp_path / "raw").exists()

    # Existing local archive -> AVAILABLE_ARCHIVE
    fake_zip = tmp_path / "sample.zip"
    fake_zip.write_bytes(b"PK")
    local_rep = acquire_dataset(
        reg.get("gc10_det"),
        raw_root=tmp_path / "raw",
        extracted_root=tmp_path / "ext",
        local_archive=fake_zip,
        dry_run=True,
    )
    assert local_rep.acquisition_status == AcquisitionStatus.AVAILABLE_ARCHIVE.value

    # Foreign POSIX path on Windows -> never reports local C: free space or writes
    if os.name == "nt":
        colab_cfg = load_storage_config(profile="colab_runtime", repo_root=repo_root, env={})
        dry_colab = acquire_dataset(
            reg.get("neu_det"),
            raw_root=colab_cfg.raw_data_root,
            extracted_root=colab_cfg.extracted_data_root,
            dry_run=True,
        )
        assert dry_colab.raw_dir == "/content/steelvision-data/raw/neu_det/roboflow-v1"
        assert "foreign_os_not_probed" in dry_colab.notes
        with pytest.raises(AcquisitionError, match="foreign-OS"):
            acquire_dataset(
                reg.get("neu_det"),
                raw_root=colab_cfg.raw_data_root,
                extracted_root=colab_cfg.extracted_data_root,
                dry_run=False,
            )
