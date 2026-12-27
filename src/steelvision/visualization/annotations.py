"""Image, bounding-box, and segmentation-mask overlay rendering helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from steelvision.data.schemas import BoundingBox
from steelvision.visualization.reports import require_matplotlib, save_figure

DEFAULT_PALETTE: tuple[str, ...] = (
    "#e6194b",
    "#3cb44b",
    "#ffe119",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#42d4f4",
    "#f032e6",
    "#bfef45",
    "#fabed4",
)


def _display_image(ax: Any, image: np.ndarray) -> None:
    if image.ndim == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)


def plot_image_with_boxes(
    image: np.ndarray,
    boxes: Sequence[BoundingBox],
    *,
    title: str | None = None,
    output_path: str | Path | None = None,
    class_colors: dict[str | int, str] | None = None,
) -> Any:
    """Render grayscale or RGB image with bounding boxes and a class legend."""
    plt = require_matplotlib()
    from matplotlib.patches import Patch, Rectangle

    fig, ax = plt.subplots(figsize=(10, 6))
    _display_image(ax, image)
    legend_handles: dict[str, Patch] = {}
    color_map = dict(class_colors or {})

    for box in boxes:
        label = str(box.label if box.label is not None else box.class_id)
        if box.class_id not in color_map:
            color_map[box.class_id] = DEFAULT_PALETTE[len(color_map) % len(DEFAULT_PALETTE)]
        color = color_map[box.class_id]
        rect = Rectangle(
            (box.x_min, box.y_min),
            box.width,
            box.height,
            linewidth=1.5,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            box.x_min,
            max(0.0, box.y_min - 3),
            label,
            fontsize=8,
            color="white",
            bbox={"facecolor": color, "alpha": 0.75, "pad": 1, "edgecolor": "none"},
        )
        if label not in legend_handles:
            legend_handles[label] = Patch(facecolor="none", edgecolor=color, label=label)

    if legend_handles:
        ax.legend(handles=list(legend_handles.values()), loc="upper right", fontsize=8)
    if title:
        ax.set_title(title)
    ax.axis("off")

    if output_path is not None:
        return save_figure(fig, output_path)
    return fig


def plot_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    title: str | None = None,
    alpha: float = 0.45,
    class_names: dict[int, str] | None = None,
    output_path: str | Path | None = None,
) -> Any:
    """Render image side-by-side with a colorized multi-class or binary mask overlay."""
    plt = require_matplotlib()
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    _display_image(axes[0], image)
    axes[0].set_title(f"{title} — Original" if title else "Original")
    axes[0].axis("off")

    _display_image(axes[1], image)
    unique_ids = sorted(int(v) for v in np.unique(mask) if int(v) > 0)
    rgb_overlay = np.zeros((*mask.shape[:2], 4), dtype=np.float32)
    legend_handles: list[Patch] = []

    for cid in unique_ids:
        hex_color = DEFAULT_PALETTE[(cid - 1) % len(DEFAULT_PALETTE)] if cid > 0 else "#ffffff"
        r = int(hex_color[1:3], 16) / 255.0
        g = int(hex_color[3:5], 16) / 255.0
        b = int(hex_color[5:7], 16) / 255.0
        sel = mask == cid
        rgb_overlay[sel] = (r, g, b, alpha)
        label = class_names.get(cid, f"class_{cid}") if class_names else f"class_{cid}"
        legend_handles.append(Patch(facecolor=(r, g, b, alpha), edgecolor=hex_color, label=label))

    axes[1].imshow(rgb_overlay)
    axes[1].set_title(f"{title} — Mask Overlay" if title else "Mask Overlay")
    if legend_handles:
        axes[1].legend(handles=legend_handles, loc="upper right", fontsize=8)
    axes[1].axis("off")

    if output_path is not None:
        return save_figure(fig, output_path)
    return fig
