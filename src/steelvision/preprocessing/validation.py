"""Lightweight preprocessing consistency checks (tile bounds, mask sync, reconstruction error)."""

from __future__ import annotations

import numpy as np

from steelvision.preprocessing.tiling import TileRecord, reconstruct_from_tiles


def check_reconstruction_mae(original: np.ndarray, tiles: list[TileRecord]) -> float:
    """Compute mean absolute error between original array and tile reconstruction."""
    rebuilt = reconstruct_from_tiles(tiles)
    if rebuilt.shape != original.shape:
        raise ValueError(f"Shape mismatch: rebuilt {rebuilt.shape} vs original {original.shape}")
    return float(np.mean(np.abs(rebuilt.astype(np.float64) - original.astype(np.float64))))


def check_tiles_within_bounds(tiles: list[TileRecord]) -> list[str]:
    """Return error messages for any tile boxes lying outside their tile dimensions."""
    issues: list[str] = []
    for tile in tiles:
        if tile.boxes is None:
            continue
        for box in tile.boxes:
            if (
                box.x_min < 0
                or box.y_min < 0
                or box.x_max > tile.tile_width
                or box.y_max > tile.tile_height
            ):
                issues.append(
                    f"Tile {tile.tile_index} box out of bounds: {box.to_dict()} "
                    f"(tile {tile.tile_width}x{tile.tile_height})"
                )
    return issues
