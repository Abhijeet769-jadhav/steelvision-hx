"""Tests for tiling metadata, image-mask synchronization, box clipping, and notebooks."""

from __future__ import annotations

from pathlib import Path

import nbformat
import numpy as np

from steelvision.data.schemas import BoundingBox
from steelvision.preprocessing.tiling import (
    compute_tile_origins,
    tile_image_and_boxes,
    tile_image_and_mask,
)
from steelvision.preprocessing.validation import check_reconstruction_mae, check_tiles_within_bounds


def test_compute_tile_origins_covers_edge() -> None:
    origins = compute_tile_origins(1600, 512, 0.20)
    assert origins[0] == 0
    assert origins[-1] == 1600 - 512


def test_tile_image_and_mask_sync_and_reconstruction() -> None:
    rng = np.random.default_rng(7)
    image = rng.integers(0, 255, size=(256, 1024), dtype=np.uint8)
    mask = np.zeros((256, 1024), dtype=np.uint8)
    mask[50:90, 400:460] = 2

    tiles = tile_image_and_mask(
        image,
        mask,
        parent_image_id="strip_01.jpg",
        tile_width=512,
        tile_height=256,
        overlap_x=0.25,
        overlap_y=0.0,
    )
    assert len(tiles) >= 2
    assert all(t.parent_image_id == "strip_01.jpg" for t in tiles)
    assert all(t.image.shape == t.mask.shape == (256, 512) for t in tiles)
    assert check_reconstruction_mae(image, tiles) == 0.0


def test_tile_image_and_boxes_clipping_and_visibility() -> None:
    image = np.zeros((256, 1000), dtype=np.uint8)
    boxes = [
        BoundingBox(class_id=1, x_min=490, y_min=50, x_max=540, y_max=100, label="defect"),
    ]
    tiles = tile_image_and_boxes(
        image,
        boxes,
        parent_image_id="b01.jpg",
        tile_width=512,
        tile_height=256,
        overlap_x=0.20,
        overlap_y=0.0,
        min_visibility=0.20,
    )
    assert check_tiles_within_bounds(tiles) == []
    assert any(t.boxes for t in tiles)


def test_all_notebooks_are_valid_nbformat(repo_root: Path) -> None:
    nb_dir = repo_root / "notebooks"
    notebooks = sorted(nb_dir.glob("*.ipynb"))
    assert len(notebooks) == 10
    for nb_path in notebooks:
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 2, f"{nb_path.name} has too few executable code cells"
