"""Configurable, physically plausible, training-only augmentations (NumPy CPU-safe).

Never applies augmentations to validation or test splits, and preserves thin/small defects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from steelvision.data.schemas import BoundingBox


@dataclass(frozen=True)
class AugmentationConfig:
    """Parameters for industrial surface-inspection training augmentations."""

    enabled_for_splits: tuple[str, ...] = ("train",)
    brightness_delta: float = 0.12
    contrast_range: tuple[float, float] = (0.88, 1.12)
    gamma_range: tuple[float, float] = (0.85, 1.18)
    noise_std: float = 3.0
    motion_blur_prob: float = 0.20
    motion_blur_kernel: int = 3
    reflection_prob: float = 0.20
    reflection_strength: float = 18.0
    hflip_prob: float = 0.50
    vflip_prob: float = 0.25
    min_box_px: float = 2.0


def apply_brightness_contrast(image: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    """Apply linear brightness/contrast adjustment preserving uint8 range."""
    arr = image.astype(np.float32)
    mean = float(arr.mean())
    out = (arr - mean) * contrast + mean + brightness * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma correction (gamma > 0), using a 256-entry LUT for uint8 images."""
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    if image.dtype == np.uint8:
        levels = np.arange(256, dtype=np.float32) / 255.0
        lut = np.clip(np.power(levels, gamma) * 255.0, 0, 255).astype(np.uint8)
        return lut[image]
    norm = np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.clip(np.power(norm, gamma) * 255.0, 0, 255).astype(np.uint8)


def apply_sensor_noise(image: np.ndarray, rng: np.random.Generator, std: float) -> np.ndarray:
    """Add mild zero-mean Gaussian sensor noise using float32 sampling."""
    if std <= 0:
        return image.copy()
    noise = rng.standard_normal(size=image.shape, dtype=np.float32) * np.float32(std)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_motion_blur_1d(image: np.ndarray, kernel_size: int = 3, axis: int = 1) -> np.ndarray:
    """Apply mild 1D box motion blur along horizontal (axis=1) or vertical (axis=0) axis."""
    if kernel_size <= 1:
        return image.copy()
    arr = image.astype(np.float32)
    pad = kernel_size // 2
    if axis == 1:
        pad_spec = ((0, 0), (pad, pad)) if arr.ndim == 2 else ((0, 0), (pad, pad), (0, 0))
    else:
        pad_spec = ((pad, pad), (0, 0)) if arr.ndim == 2 else ((pad, pad), (0, 0), (0, 0))
    padded = np.pad(arr, pad_spec, mode="edge")
    acc = np.zeros_like(arr)
    for k in range(kernel_size):
        if axis == 1:
            acc += padded[:, k : k + arr.shape[1]]
        else:
            acc += padded[k : k + arr.shape[0], :]
    return np.clip(acc / float(kernel_size), 0, 255).astype(np.uint8)


def apply_reflection_gradient(
    image: np.ndarray, rng: np.random.Generator, strength: float = 18.0
) -> np.ndarray:
    """Simulate subtle specular metallic illumination gradient across strip width."""
    h, w = image.shape[:2]
    center = float(rng.uniform(0.15, 0.85))
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    bump = np.exp(-((xs - center) ** 2) / 0.04) * float(rng.uniform(0.4, 1.0)) * strength
    grad = np.broadcast_to(bump[None, :], (h, w))
    if image.ndim == 3:
        grad = grad[:, :, None]
    return np.clip(image.astype(np.float32) + grad, 0, 255).astype(np.uint8)


def augment_sample(
    image: np.ndarray,
    boxes: list[BoundingBox] | None = None,
    mask: np.ndarray | None = None,
    *,
    split: str = "train",
    cfg: AugmentationConfig | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, list[BoundingBox] | None, np.ndarray | None]:
    """Apply deterministic training-only augmentations synchronized across image/boxes/mask."""
    config = cfg or AugmentationConfig()
    if split not in config.enabled_for_splits:
        return (
            image.copy(),
            list(boxes) if boxes is not None else None,
            mask.copy() if mask is not None else None,
        )

    rng = np.random.default_rng(seed)
    out_img = image.copy()
    out_mask = mask.copy() if mask is not None else None
    out_boxes = list(boxes) if boxes is not None else None
    h, w = out_img.shape[:2]

    # Photometric variations preserve tiny scratch locations exactly
    b_delta = float(rng.uniform(-config.brightness_delta, config.brightness_delta))
    contrast = float(rng.uniform(config.contrast_range[0], config.contrast_range[1]))
    out_img = apply_brightness_contrast(out_img, b_delta, contrast)
    gamma = float(rng.uniform(config.gamma_range[0], config.gamma_range[1]))
    out_img = apply_gamma(out_img, gamma)
    out_img = apply_sensor_noise(out_img, rng, config.noise_std)

    if rng.random() < config.motion_blur_prob:
        out_img = apply_motion_blur_1d(out_img, kernel_size=config.motion_blur_kernel, axis=1)
    if rng.random() < config.reflection_prob:
        out_img = apply_reflection_gradient(out_img, rng, strength=config.reflection_strength)

    # Geometric flips synchronized across image, boxes, and mask
    if rng.random() < config.hflip_prob:
        out_img = np.ascontiguousarray(out_img[:, ::-1])
        if out_mask is not None:
            out_mask = np.ascontiguousarray(out_mask[:, ::-1])
        if out_boxes is not None:
            out_boxes = [
                BoundingBox(
                    class_id=b.class_id,
                    x_min=float(w) - b.x_max,
                    y_min=b.y_min,
                    x_max=float(w) - b.x_min,
                    y_max=b.y_max,
                    label=b.label,
                )
                for b in out_boxes
            ]

    if rng.random() < config.vflip_prob:
        out_img = np.ascontiguousarray(out_img[::-1, :])
        if out_mask is not None:
            out_mask = np.ascontiguousarray(out_mask[::-1, :])
        if out_boxes is not None:
            out_boxes = [
                BoundingBox(
                    class_id=b.class_id,
                    x_min=b.x_min,
                    y_min=float(h) - b.y_max,
                    x_max=b.x_max,
                    y_max=float(h) - b.y_min,
                    label=b.label,
                )
                for b in out_boxes
            ]

    if out_boxes is not None:
        out_boxes = [
            b for b in out_boxes if b.width >= config.min_box_px and b.height >= config.min_box_px
        ]

    return out_img, out_boxes, out_mask


def select_hard_negatives(
    false_positive_scores: list[tuple[str, float]], *, top_k: int = 50, min_conf: float = 0.25
) -> list[dict[str, Any]]:
    """Select highest-confidence false-positive background images for hard-negative mining."""
    filtered = [(sid, float(sc)) for sid, sc in false_positive_scores if sc >= min_conf]
    filtered.sort(key=lambda kv: kv[1], reverse=True)
    return [{"sample_id": sid, "max_fp_confidence": round(sc, 5)} for sid, sc in filtered[:top_k]]
