"""Global and overlapping tiled inference merging with pure NumPy class-aware NMS."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from steelvision.evaluation.metrics import compute_iou_matrix
from steelvision.models.interfaces import DetectionPrediction
from steelvision.preprocessing.tiling import tile_image


def non_max_suppression(
    predictions: list[DetectionPrediction],
    *,
    iou_threshold: float = 0.50,
    score_threshold: float = 0.0,
) -> list[DetectionPrediction]:
    """Perform class-aware greedy Non-Maximum Suppression across detections."""
    filtered = [p for p in predictions if p.score >= score_threshold]
    if not filtered:
        return []

    kept: list[DetectionPrediction] = []
    by_class: dict[int, list[DetectionPrediction]] = {}
    for pred in filtered:
        by_class.setdefault(pred.class_id, []).append(pred)

    for cls_id in sorted(by_class.keys()):
        items = sorted(by_class[cls_id], key=lambda p: p.score, reverse=True)
        boxes = np.array([[p.x_min, p.y_min, p.x_max, p.y_max] for p in items], dtype=np.float64)
        suppressed = np.zeros(len(items), dtype=bool)
        for i in range(len(items)):
            if suppressed[i]:
                continue
            kept.append(items[i])
            if i + 1 >= len(items):
                break
            ious = compute_iou_matrix(boxes[i : i + 1], boxes[i + 1 :])[0]
            suppressed[i + 1 :] |= ious >= iou_threshold

    kept.sort(key=lambda p: p.score, reverse=True)
    return kept


def run_tiled_inference(
    image: np.ndarray,
    predict_fn: Callable[[np.ndarray], list[DetectionPrediction]],
    *,
    parent_image_id: str = "image",
    tile_width: int = 512,
    tile_height: int = 512,
    overlap_x: float = 0.20,
    overlap_y: float = 0.20,
    nms_iou_threshold: float = 0.50,
    score_threshold: float = 0.25,
) -> tuple[list[DetectionPrediction], dict[str, Any]]:
    """Run ``predict_fn`` on overlapping tiles, map back to global coords, and merge via NMS."""
    t0 = time.perf_counter()
    orig_h, orig_w = image.shape[:2]
    tiles = tile_image(
        image,
        parent_image_id=parent_image_id,
        tile_width=tile_width,
        tile_height=tile_height,
        overlap_x=overlap_x,
        overlap_y=overlap_y,
    )
    raw_global: list[DetectionPrediction] = []
    for tile in tiles:
        local_preds = predict_fn(tile.image)
        for p in local_preds:
            gx0 = max(0.0, min(float(orig_w), p.x_min + tile.x_offset))
            gy0 = max(0.0, min(float(orig_h), p.y_min + tile.y_offset))
            gx1 = max(0.0, min(float(orig_w), p.x_max + tile.x_offset))
            gy1 = max(0.0, min(float(orig_h), p.y_max + tile.y_offset))
            if gx1 <= gx0 or gy1 <= gy0:
                continue
            raw_global.append(
                DetectionPrediction(
                    class_id=p.class_id,
                    score=p.score,
                    x_min=gx0,
                    y_min=gy0,
                    x_max=gx1,
                    y_max=gy1,
                    label=p.label,
                    source_tile_index=tile.tile_index,
                )
            )
    merged = non_max_suppression(
        raw_global, iou_threshold=nms_iou_threshold, score_threshold=score_threshold
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stats = {
        "mode": "tiled",
        "tile_size": [tile_width, tile_height],
        "overlap": [overlap_x, overlap_y],
        "tile_count": len(tiles),
        "raw_predictions": len(raw_global),
        "merged_predictions": len(merged),
        "latency_ms": round(elapsed_ms, 3),
    }
    return merged, stats
