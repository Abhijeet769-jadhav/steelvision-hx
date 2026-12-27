"""Safe image reading, optional grayscale conversion, aspect-ratio resize, and padding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def load_image(path: str | Path, *, mode: str | None = None) -> np.ndarray:
    """Load an image from disk as a NumPy array using Pillow (no OpenCV required)."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image not found: {img_path}")
    with Image.open(img_path) as img:
        if mode is not None:
            img = img.convert(mode)
        return np.array(img)


def get_image_metadata(path: str | Path) -> dict[str, Any]:
    """Return image dimensions, mode, and byte size without decoding full pixels."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image not found: {img_path}")
    with Image.open(img_path) as img:
        width, height = img.size
        return {
            "path": str(img_path),
            "width": width,
            "height": height,
            "mode": img.mode,
            "channels": len(img.getbands()),
            "file_size_bytes": img_path.stat().st_size,
        }


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an HxW or HxWxC image to 2D grayscale (uint8/float preserved)."""
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0].copy()
    if image.ndim == 3 and image.shape[2] >= 3:
        weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        gray = image[:, :, :3].astype(np.float32) @ weights
        if np.issubdtype(image.dtype, np.integer):
            return np.clip(np.round(gray), 0, 255).astype(image.dtype)
        return gray.astype(image.dtype)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def normalize_image(
    image: np.ndarray,
    *,
    scale_to_unit: bool = True,
    mean: float | tuple[float, ...] | None = None,
    std: float | tuple[float, ...] | None = None,
) -> np.ndarray:
    """Convert image to float32 and optionally scale to [0, 1] and standardize."""
    arr = image.astype(np.float32)
    if scale_to_unit:
        arr = arr / 255.0
    if mean is not None:
        arr = arr - np.array(mean, dtype=np.float32)
    if std is not None:
        std_arr = np.array(std, dtype=np.float32)
        if np.any(std_arr == 0):
            raise ValueError("Normalization std must not contain zero.")
        arr = arr / std_arr
    return arr


def pad_to_size(
    image: np.ndarray,
    target_height: int,
    target_width: int,
    *,
    pad_value: int | float = 0,
) -> tuple[np.ndarray, dict[str, int]]:
    """Pad bottom/right edges of an HxW or HxWxC array to at least (target_height, target_width)."""
    h, w = image.shape[:2]
    pad_h = max(0, target_height - h)
    pad_w = max(0, target_width - w)
    if pad_h == 0 and pad_w == 0:
        return image.copy(), {"pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0}

    pad_spec = ((0, pad_h), (0, pad_w)) if image.ndim == 2 else ((0, pad_h), (0, pad_w), (0, 0))
    padded = np.pad(image, pad_spec, mode="constant", constant_values=pad_value)
    return padded, {"pad_top": 0, "pad_bottom": pad_h, "pad_left": 0, "pad_right": pad_w}


def resize_keep_aspect(
    image: np.ndarray,
    target_height: int,
    target_width: int,
    *,
    is_mask: bool = False,
    pad_value: int | float = 0,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Resize preserving aspect ratio and pad to exact (target_height, target_width)."""
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image shape: {image.shape}")

    scale = min(target_width / w, target_height / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
    pil_img = Image.fromarray(image)
    resized = np.array(pil_img.resize((new_w, new_h), resample=resample))

    pad_top = (target_height - new_h) // 2
    pad_bottom = target_height - new_h - pad_top
    pad_left = (target_width - new_w) // 2
    pad_right = target_width - new_w - pad_left

    if resized.ndim == 2:
        pad_spec = ((pad_top, pad_bottom), (pad_left, pad_right))
    else:
        pad_spec = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
    canvas = np.pad(resized, pad_spec, mode="constant", constant_values=pad_value)
    meta = {
        "orig_height": h,
        "orig_width": w,
        "scale": scale,
        "resized_height": new_h,
        "resized_width": new_w,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_left": pad_left,
        "pad_right": pad_right,
    }
    return canvas, meta
