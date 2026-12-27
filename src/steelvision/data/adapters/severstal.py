"""Severstal Steel Defect Detection adapter (RLE decoder/encoder and manifest builder).

Official Kaggle convention:
- Image dimensions: height=256, width=1600.
- RLE pairs: ``<start_1based> <length>`` separated by whitespace.
- Flattening order: column-major (Fortran order ``'F'`` — top-to-bottom, then left-to-right).
- Supports both original ``train.csv`` schema (``ImageId_ClassId, EncodedPixels``) and
  split schema (``ImageId, ClassId, EncodedPixels``).
- Never treats ``test_images/`` as labeled supervised training data.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from steelvision.data.integrity import inspect_image
from steelvision.data.schemas import ManifestRecord
from steelvision.utils.hashing import file_sha256

DEFAULT_HEIGHT = 256
DEFAULT_WIDTH = 1600
VALID_CLASS_IDS = (1, 2, 3, 4)


def decode_rle(
    encoded_pixels: str | float | None,
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
) -> np.ndarray:
    """Decode a Severstal column-major 1-based RLE string into a binary ``(height, width)`` mask."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Mask dimensions must be positive, got ({height}, {width}).")

    mask_flat = np.zeros(height * width, dtype=np.uint8)
    if encoded_pixels is None:
        return mask_flat.reshape((height, width), order="F")
    if isinstance(encoded_pixels, float):
        if math.isnan(encoded_pixels):
            return mask_flat.reshape((height, width), order="F")
        raise ValueError(f"Unexpected numeric RLE value: {encoded_pixels!r}")

    text = str(encoded_pixels).strip()
    if not text:
        return mask_flat.reshape((height, width), order="F")

    tokens = text.split()
    if len(tokens) % 2 != 0:
        raise ValueError(f"RLE string must contain an even number of integers, got {len(tokens)}.")

    try:
        values = np.asarray([int(t) for t in tokens], dtype=np.int64)
    except ValueError as exc:
        raise ValueError(f"RLE string contains non-integer token: {exc}") from exc

    starts = values[0::2] - 1  # Convert 1-based start indices to 0-based
    lengths = values[1::2]
    total_pixels = height * width

    for start, length in zip(starts, lengths, strict=True):
        if start < 0:
            raise ValueError(f"RLE start index must be >= 1 (got 1-based {start + 1}).")
        if length <= 0:
            raise ValueError(f"RLE run length must be positive (got {length}).")
        end = start + length
        if end > total_pixels:
            raise ValueError(
                f"RLE run [{start + 1}, {end}] exceeds mask capacity ({total_pixels} pixels)."
            )
        mask_flat[start:end] = 1

    return mask_flat.reshape((height, width), order="F")


def encode_rle(mask: np.ndarray) -> str:
    """Encode a binary 2D mask into Severstal column-major 1-based RLE format."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask for RLE encoding, got shape {mask.shape}.")
    binary = (mask > 0).astype(np.uint8)
    pixels = binary.flatten(order="F")
    padded = np.concatenate(([0], pixels, [0]))
    changes = np.where(padded[1:] != padded[:-1])[0] + 1
    if changes.size == 0:
        return ""
    runs = changes.copy()
    runs[1::2] = runs[1::2] - runs[::2]
    return " ".join(str(int(v)) for v in runs)


def build_multiclass_mask(
    class_rles: dict[int, str | float | None],
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
) -> tuple[np.ndarray, list[str]]:
    """Build a multi-class mask ``(height, width)`` with values 0..4 and detect overlaps.

    Later class IDs overwrite earlier ones only when reporting overlap warnings explicitly.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    warnings: list[str] = []
    for class_id in sorted(class_rles.keys()):
        if class_id not in VALID_CLASS_IDS:
            raise ValueError(
                f"Invalid Severstal ClassId: {class_id}. Expected one of {VALID_CLASS_IDS}."
            )
        binary = decode_rle(class_rles[class_id], height=height, width=width)
        overlap = np.logical_and(mask > 0, binary > 0)
        if np.any(overlap):
            warnings.append(
                f"Class {class_id} overlaps existing defect pixels ({int(overlap.sum())} px)."
            )
        mask[binary > 0] = class_id
    return mask, warnings


def load_severstal_train_df(train_csv_path: str | Path) -> pd.DataFrame:
    """Load Severstal ``train.csv`` normalizing both known CSV column layouts.

    Returns a DataFrame with columns: ``ImageId``, ``ClassId`` (int), ``EncodedPixels``.
    """
    csv_path = Path(train_csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Severstal train.csv not found: {csv_path}")

    df = pd.read_csv(csv_path)
    cols = set(df.columns)

    if {"ImageId_ClassId", "EncodedPixels"}.issubset(cols):
        split_cols = df["ImageId_ClassId"].astype(str).str.rsplit("_", n=1, expand=True)
        if split_cols.shape[1] != 2:
            raise ValueError("Malformed ImageId_ClassId column; expected '<filename>_<class_id>'.")
        normalized = pd.DataFrame(
            {
                "ImageId": split_cols[0],
                "ClassId": split_cols[1].astype(int),
                "EncodedPixels": df["EncodedPixels"],
            }
        )
    elif {"ImageId", "ClassId", "EncodedPixels"}.issubset(cols):
        normalized = pd.DataFrame(
            {
                "ImageId": df["ImageId"].astype(str),
                "ClassId": df["ClassId"].astype(int),
                "EncodedPixels": df["EncodedPixels"],
            }
        )
    else:
        raise ValueError(
            f"Unrecognized Severstal train.csv columns: {sorted(cols)}. "
            "Expected ('ImageId_ClassId', 'EncodedPixels') or ('ImageId', 'ClassId', 'EncodedPixels')."
        )

    return normalized


def build_severstal_manifest(
    extracted_dir: str | Path,
    *,
    dataset_version: str = "competition-2019",
    license_reference: str = "Kaggle Competition Rules (Severstal Digital, LLC)",
    license_status: str = "requires_verification",
    inspect_images: bool = False,
    compute_sha256: bool = False,
    validate_rle: bool = False,
) -> list[ManifestRecord]:
    """Build normalized ``ManifestRecord`` entries from extracted Severstal ``train.csv``."""
    root = Path(extracted_dir).resolve()
    train_csv = root / "train.csv"
    train_images_dir = root / "train_images"
    df = load_severstal_train_df(train_csv)
    ann_sha256 = file_sha256(train_csv) if compute_sha256 else None

    grouped_classes: dict[str, list[int]] = {}
    grouped_rles: dict[str, list[tuple[int, str]]] = {}
    seen_pairs: set[tuple[str, int]] = set()
    dup_warnings: dict[str, list[str]] = {}

    for row in df.itertuples(index=False):
        img_id = str(row.ImageId)
        cls_id = int(row.ClassId)
        grouped_classes.setdefault(img_id, [])
        grouped_rles.setdefault(img_id, [])
        pair = (img_id, cls_id)
        if pair in seen_pairs:
            dup_warnings.setdefault(img_id, []).append(f"duplicate_csv_row_class:{cls_id}")
        else:
            seen_pairs.add(pair)
        raw_rle = row.EncodedPixels
        has_rle = isinstance(raw_rle, str) and raw_rle.strip() != ""
        if has_rle:
            grouped_classes[img_id].append(cls_id)
            grouped_rles[img_id].append((cls_id, raw_rle))

    # Include train_images/ files with no rows in train.csv (normal/no-defect images)
    if train_images_dir.is_dir():
        for img_path in sorted(train_images_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                grouped_classes.setdefault(img_path.name, [])
                grouped_rles.setdefault(img_path.name, [])

    records: list[ManifestRecord] = []
    for img_id in sorted(grouped_classes.keys()):
        class_ids = sorted(set(grouped_classes[img_id]))
        class_names = [f"class_{cid}" for cid in class_ids]
        rel_img = f"train_images/{img_id}"
        full_img = root / rel_img
        width: int | None = None
        height: int | None = None
        channels: int | None = None
        size_bytes: int | None = full_img.stat().st_size if full_img.is_file() else None
        digest: str | None = None
        warnings: list[str] = list(dup_warnings.get(img_id, ()))
        status = "pending"

        if not full_img.is_file():
            warnings.append("missing_image_file")
            status = "error"
        else:
            if inspect_images:
                ok, meta = inspect_image(full_img)
                if ok:
                    width = int(meta["width"])
                    height = int(meta["height"])
                    channels = int(meta["channels"])
                    status = "valid"
                else:
                    warnings.append(f"corrupted_image:{meta.get('error', 'unknown')}")
                    status = "error"
            if compute_sha256:
                digest = file_sha256(full_img)

        if validate_rle and grouped_rles[img_id]:
            mask_h = height or DEFAULT_HEIGHT
            mask_w = width or DEFAULT_WIDTH
            for cls_id, rle_str in grouped_rles[img_id]:
                if cls_id not in VALID_CLASS_IDS:
                    warnings.append(f"unexpected_class_id:{cls_id}")
                    status = "error"
                    continue
                try:
                    decode_rle(rle_str, height=mask_h, width=mask_w)
                except ValueError as exc:
                    warnings.append(f"invalid_rle_class_{cls_id}:{exc}")
                    status = "error"

        if warnings and status in {"pending", "valid"}:
            status = "warning"

        records.append(
            ManifestRecord(
                sample_id=f"severstal:{img_id}",
                dataset_id="severstal",
                dataset_version=dataset_version,
                source_image_id=img_id,
                parent_image_id=img_id,
                relative_image_path=rel_img,
                relative_annotation_path="train.csv",
                width=width,
                height=height,
                channels=channels,
                file_size_bytes=size_bytes,
                sha256=digest,
                annotation_sha256=ann_sha256,
                annotation_type="rle_segmentation",
                class_ids=class_ids,
                class_names=class_names,
                annotation_count=len(grouped_rles[img_id]),
                has_defect=len(class_ids) > 0,
                split=None,  # Official Kaggle test_images/ is unlabeled; split train_images/ locally
                official_split=None,
                assigned_split=None,
                group_id=None,  # No coil/batch/session metadata released by competition
                augmentation_status="raw_original",
                source_domain="severstal_line_scan",
                license_reference=license_reference,
                license_status=license_status,
                validation_status=status,
                warnings=warnings,
            )
        )
    return records


def summarize_severstal_df(df: pd.DataFrame) -> dict[str, Any]:
    """Return concise class/image counts from a normalized Severstal train DataFrame."""
    has_rle = df["EncodedPixels"].apply(lambda v: isinstance(v, str) and v.strip() != "")
    pos_df = df.loc[has_rle]
    return {
        "total_rows": int(len(df)),
        "unique_images_in_csv": int(df["ImageId"].nunique()),
        "positive_annotations": int(len(pos_df)),
        "defective_images": int(pos_df["ImageId"].nunique()),
        "class_annotation_counts": {
            str(k): int(v) for k, v in pos_df["ClassId"].value_counts().sort_index().items()
        },
    }
