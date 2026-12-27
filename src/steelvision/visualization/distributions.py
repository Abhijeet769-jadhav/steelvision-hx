"""Class and image-resolution distribution plotting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from steelvision.visualization.reports import require_matplotlib, save_figure


def plot_class_distribution(
    class_counts: dict[str, int],
    *,
    title: str = "Class Distribution",
    output_path: str | Path | None = None,
) -> Any:
    """Render a bar chart of defect class counts."""
    plt = require_matplotlib()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = list(class_counts.keys())
    values = [class_counts[k] for k in labels]
    ax.bar(labels, values, color="#4363d8")
    ax.set_title(title)
    ax.set_ylabel("Count")
    ax.set_xlabel("Class")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    if output_path is not None:
        return save_figure(fig, output_path)
    return fig


def plot_resolution_distribution(
    dimension_counts: dict[str, int],
    *,
    top_n: int = 12,
    title: str = "Image Resolution Distribution",
    output_path: str | Path | None = None,
) -> Any:
    """Render a horizontal bar chart of the most frequent ``WxH`` image resolutions."""
    plt = require_matplotlib()
    items = sorted(dimension_counts.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    labels = [k for k, _ in reversed(items)]
    values = [v for _, v in reversed(items)]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.35 * len(items) + 1.5)))
    ax.barh(labels, values, color="#3cb44b")
    ax.set_title(title)
    ax.set_xlabel("Image count")
    ax.set_ylabel("Resolution (WxH)")
    fig.tight_layout()
    if output_path is not None:
        return save_figure(fig, output_path)
    return fig
