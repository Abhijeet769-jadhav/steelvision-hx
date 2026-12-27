"""Sliding-window tiling with metadata tracking, mask sync, box clipping, and reconstruction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from steelvision.data.schemas import BoundingBox
from steelvision.preprocessing.image_io import pad_to_size


@dataclass
class TileRecord:
    """One extracted tile with full parent-image coordinate provenance."""

    parent_image_id: str
    tile_index: int
    x_offset: int
    y_offset: int
    original_width: int
    original_height: int
    tile_width: int
    tile_height: int
    pad_bottom: int
    pad_right: int
    image: np.ndarray
    mask: np.ndarray | None = None
    boxes: list[BoundingBox] | None = None

    def metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata (excluding raw pixel arrays)."""
        data = asdict(self)
        data.pop("image", None)
        data.pop("mask", None)
        if self.boxes is not None:
            data["boxes"] = [b.to_dict() for b in self.boxes]
        return data


def compute_tile_origins(
    length: int,
    tile_size: int,
    overlap: float,
) -> list[int]:
    """Compute deterministic 1D sliding-window start offsets covering ``[0, length)``."""
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0.0, 1.0), got {overlap}")
    if length <= tile_size:
        return [0]

    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    origins = list(range(0, length - tile_size, stride))
    last = length - tile_size
    if not origins or origins[-1] != last:
        origins.append(last)
    return origins


def tile_image(
    image: np.ndarray,
    *,
    parent_image_id: str,
    tile_width: int = 512,
    tile_height: int = 512,
    overlap_x: float = 0.20,
    overlap_y: float = 0.20,
    pad_value: int | float = 0,
) -> list[TileRecord]:
    """Slice an image into overlapping tiles while preserving parent metadata."""
    orig_h, orig_w = image.shape[:2]
    padded, pad_info = pad_to_size(image, tile_height, tile_width, pad_value=pad_value)
    pad_h, pad_w = padded.shape[:2]

    xs = compute_tile_origins(pad_w, tile_width, overlap_x)
    ys = compute_tile_origins(pad_h, tile_height, overlap_y)

    tiles: list[TileRecord] = []
    idx = 0
    for y in ys:
        for x in xs:
            crop = padded[y : y + tile_height, x : x + tile_width].copy()
            tiles.append(
                TileRecord(
                    parent_image_id=parent_image_id,
                    tile_index=idx,
                    x_offset=x,
                    y_offset=y,
                    original_width=orig_w,
                    original_height=orig_h,
                    tile_width=tile_width,
                    tile_height=tile_height,
                    pad_bottom=pad_info["pad_bottom"],
                    pad_right=pad_info["pad_right"],
                    image=crop,
                )
            )
            idx += 1
    return tiles


def tile_image_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    parent_image_id: str,
    tile_width: int = 512,
    tile_height: int = 512,
    overlap_x: float = 0.20,
    overlap_y: float = 0.20,
    image_pad_value: int | float = 0,
    mask_pad_value: int = 0,
) -> list[TileRecord]:
    """Synchronously tile an image and its 2D segmentation mask."""
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Image spatial shape {image.shape[:2]} does not match mask shape {mask.shape[:2]}"
        )
    orig_h, orig_w = image.shape[:2]
    padded_img, pad_info = pad_to_size(image, tile_height, tile_width, pad_value=image_pad_value)
    padded_mask, _ = pad_to_size(mask, tile_height, tile_width, pad_value=mask_pad_value)
    pad_h, pad_w = padded_img.shape[:2]

    xs = compute_tile_origins(pad_w, tile_width, overlap_x)
    ys = compute_tile_origins(pad_h, tile_height, overlap_y)

    tiles: list[TileRecord] = []
    idx = 0
    for y in ys:
        for x in xs:
            tiles.append(
                TileRecord(
                    parent_image_id=parent_image_id,
                    tile_index=idx,
                    x_offset=x,
                    y_offset=y,
                    original_width=orig_w,
                    original_height=orig_h,
                    tile_width=tile_width,
                    tile_height=tile_height,
                    pad_bottom=pad_info["pad_bottom"],
                    pad_right=pad_info["pad_right"],
                    image=padded_img[y : y + tile_height, x : x + tile_width].copy(),
                    mask=padded_mask[y : y + tile_height, x : x + tile_width].copy(),
                )
            )
            idx += 1
    return tiles


def tile_image_and_boxes(
    image: np.ndarray,
    boxes: list[BoundingBox],
    *,
    parent_image_id: str,
    tile_width: int = 512,
    tile_height: int = 512,
    overlap_x: float = 0.20,
    overlap_y: float = 0.20,
    min_visibility: float = 0.20,
    pad_value: int | float = 0,
) -> list[TileRecord]:
    """Tile an image and clip/filter bounding boxes into each tile's local coordinates."""
    if not (0.0 <= min_visibility <= 1.0):
        raise ValueError(f"min_visibility must be in [0.0, 1.0], got {min_visibility}")

    tiles = tile_image(
        image,
        parent_image_id=parent_image_id,
        tile_width=tile_width,
        tile_height=tile_height,
        overlap_x=overlap_x,
        overlap_y=overlap_y,
        pad_value=pad_value,
    )

    for tile in tiles:
        tx0, ty0 = float(tile.x_offset), float(tile.y_offset)
        tx1, ty1 = tx0 + tile.tile_width, ty0 + tile.tile_height
        kept: list[BoundingBox] = []
        for box in boxes:
            orig_area = box.area
            if orig_area <= 0:
                continue
            ix0 = max(box.x_min, tx0)
            iy0 = max(box.y_min, ty0)
            ix1 = min(box.x_max, tx1)
            iy1 = min(box.y_max, ty1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter_area = (ix1 - ix0) * (iy1 - iy0)
            if (inter_area / orig_area) < min_visibility:
                continue
            kept.append(
                BoundingBox(
                    class_id=box.class_id,
                    x_min=ix0 - tx0,
                    y_min=iy0 - ty0,
                    x_max=ix1 - tx0,
                    y_max=iy1 - ty0,
                    label=box.label,
                )
            )
        tile.boxes = kept
    return tiles


def reconstruct_from_tiles(tiles: list[TileRecord]) -> np.ndarray:
    """Reconstruct an image array from overlapping tiles by averaging overlapping pixels."""
    if not tiles:
        raise ValueError("Cannot reconstruct from an empty tile list.")

    ref = tiles[0]
    pad_h = max(t.y_offset + t.tile_height for t in tiles)
    pad_w = max(t.x_offset + t.tile_width for t in tiles)
    sample = ref.image
    if sample.ndim == 2:
        acc = np.zeros((pad_h, pad_w), dtype=np.float64)
        counts = np.zeros((pad_h, pad_w), dtype=np.float64)
    else:
        acc = np.zeros((pad_h, pad_w, sample.shape[2]), dtype=np.float64)
        counts = np.zeros((pad_h, pad_w, 1), dtype=np.float64)

    for tile in tiles:
        y0, y1 = tile.y_offset, tile.y_offset + tile.tile_height
        x0, x1 = tile.x_offset, tile.x_offset + tile.tile_width
        acc[y0:y1, x0:x1] += tile.image.astype(np.float64)
        counts[y0:y1, x0:x1] += 1.0

    counts = np.where(counts == 0, 1.0, counts)
    reconstructed = acc / counts
    cropped = reconstructed[: ref.original_height, : ref.original_width]
    if np.issubdtype(sample.dtype, np.integer):
        return np.clip(np.round(cropped), 0, 255).astype(sample.dtype)
    return cropped.astype(sample.dtype)
