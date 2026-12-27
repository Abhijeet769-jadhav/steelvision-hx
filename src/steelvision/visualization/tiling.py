"""Tiling grid and reconstruction comparison visualizers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from steelvision.preprocessing.tiling import TileRecord
from steelvision.visualization.reports import require_matplotlib, save_figure


def plot_tile_grid(
    image: np.ndarray,
    tiles: Sequence[TileRecord],
    *,
    title: str = "Sliding-Window Tile Grid",
    output_path: str | Path | None = None,
) -> Any:
    """Draw tile bounding rectangles overlaid on the parent image."""
    plt = require_matplotlib()
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(12, 4))
    if image.ndim == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)

    for tile in tiles:
        rect = Rectangle(
            (tile.x_offset, tile.y_offset),
            tile.tile_width,
            tile.tile_height,
            linewidth=1.2,
            edgecolor="#ffe119",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            tile.x_offset + 6,
            tile.y_offset + 18,
            f"#{tile.tile_index}",
            color="#ffe119",
            fontsize=8,
            bbox={"facecolor": "black", "alpha": 0.6, "pad": 1, "edgecolor": "none"},
        )
    ax.set_title(f"{title} ({len(tiles)} tiles)")
    ax.axis("off")
    if output_path is not None:
        return save_figure(fig, output_path)
    return fig


def plot_reconstruction_comparison(
    original: np.ndarray,
    reconstructed: np.ndarray,
    *,
    title: str = "Tile Reconstruction Comparison",
    output_path: str | Path | None = None,
) -> Any:
    """Plot original, reconstructed, and absolute-difference images side-by-side."""
    plt = require_matplotlib()
    diff = np.abs(original.astype(np.float64) - reconstructed.astype(np.float64))
    diff_vis = diff.mean(axis=2) if diff.ndim == 3 else diff
    mae = float(diff.mean())

    fig, axes = plt.subplots(3, 1, figsize=(12, 6))
    for ax, img, subtitle, cmap in (
        (axes[0], original, "Original", "gray" if original.ndim == 2 else None),
        (axes[1], reconstructed, "Reconstructed", "gray" if reconstructed.ndim == 2 else None),
        (axes[2], diff_vis, f"Absolute Error (MAE={mae:.6f})", "magma"),
    ):
        if cmap:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(img)
        ax.set_title(subtitle)
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    if output_path is not None:
        return save_figure(fig, output_path)
    return fig
