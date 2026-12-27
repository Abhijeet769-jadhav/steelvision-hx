"""Shared synthetic fixtures for CPU-only, offline pytest runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def synthetic_image_file(tmp_path: Path) -> Path:
    arr = np.full((64, 128, 3), 120, dtype=np.uint8)
    arr[10:30, 20:60] = 240
    path = tmp_path / "sample.jpg"
    Image.fromarray(arr).save(path)
    return path


@pytest.fixture
def corrupt_image_file(tmp_path: Path) -> Path:
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"not a valid jpeg payload")
    return path
