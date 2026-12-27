"""Reusable read-only image, bounding-box, mask, and dataset integrity validators."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from steelvision.data.schemas import BoundingBox, ManifestRecord
from steelvision.utils.hashing import file_sha256
from steelvision.utils.reproducibility import utc_now_iso


@dataclass
class IntegrityReport:
    """Machine-readable integrity report for a dataset directory or manifest."""

    dataset_id: str
    dataset_version: str
    mode: str  # quick | full
    status: str  # pass | warning | fail
    total_images_found: int = 0
    valid_images: int = 0
    corrupted_images: list[str] = field(default_factory=list)
    missing_images: list[str] = field(default_factory=list)
    missing_annotations: list[str] = field(default_factory=list)
    orphan_annotations: list[str] = field(default_factory=list)
    invalid_annotations: list[dict[str, Any]] = field(default_factory=list)
    duplicate_filenames: dict[str, list[str]] = field(default_factory=dict)
    duplicate_sha256: dict[str, list[str]] = field(default_factory=dict)
    defective_count: int = 0
    normal_count: int = 0
    unknown_label_count: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    dimension_counts: dict[str, int] = field(default_factory=dict)
    channel_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    generated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


def inspect_image(path: str | Path) -> tuple[bool, dict[str, Any]]:
    """Verify an image file can be decoded and return basic metadata without keeping it in RAM."""
    img_path = Path(path)
    if not img_path.is_file():
        return False, {"error": "missing_file", "path": str(img_path)}

    file_size = img_path.stat().st_size
    if file_size == 0:
        return False, {"error": "empty_file", "path": str(img_path), "file_size_bytes": 0}

    try:
        with Image.open(img_path) as img:
            img.load()
            width, height = img.size
            mode = img.mode
            channels = len(img.getbands())
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, {
            "error": f"corrupted_image: {exc}",
            "path": str(img_path),
            "file_size_bytes": file_size,
        }

    if width <= 0 or height <= 0:
        return False, {
            "error": "invalid_dimensions",
            "path": str(img_path),
            "width": width,
            "height": height,
        }

    return True, {
        "width": width,
        "height": height,
        "channels": channels,
        "mode": mode,
        "file_size_bytes": file_size,
    }


def validate_bounding_box(
    box: BoundingBox,
    image_width: int,
    image_height: int,
    valid_class_ids: set[int | str] | None = None,
) -> list[str]:
    """Validate a pixel-coordinate bounding box against image boundaries and class set."""
    issues: list[str] = []
    coords = (box.x_min, box.y_min, box.x_max, box.y_max)
    if any(not math.isfinite(float(c)) for c in coords):
        return ["non_finite_coordinate"]

    if valid_class_ids is not None and box.class_id not in valid_class_ids:
        issues.append(f"invalid_class_id:{box.class_id}")

    if box.width <= 0 or box.height <= 0:
        issues.append("non_positive_box_size")

    if box.x_min < 0 or box.y_min < 0 or box.x_max > image_width or box.y_max > image_height:
        issues.append("box_out_of_bounds")

    return issues


def validate_normalized_yolo_box(
    class_id: int,
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    valid_class_ids: set[int] | None = None,
) -> list[str]:
    """Validate a normalized YOLO box (cx, cy, w, h in [0, 1])."""
    issues: list[str] = []
    vals = (x_center, y_center, width, height)
    if any(not math.isfinite(v) for v in vals):
        return ["non_finite_coordinate"]
    if valid_class_ids is not None and class_id not in valid_class_ids:
        issues.append(f"invalid_class_id:{class_id}")
    if width <= 0 or height <= 0:
        issues.append("non_positive_box_size")
    if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0 and width <= 1.0 and height <= 1.0):
        issues.append("normalized_coordinate_out_of_range")
    return issues


def validate_segmentation_mask(
    mask: np.ndarray,
    expected_shape: tuple[int, int],
    valid_values: set[int] | None = None,
    *,
    require_nonempty: bool = False,
) -> list[str]:
    """Validate a 2D segmentation mask against expected (height, width) and class values."""
    issues: list[str] = []
    if mask.ndim != 2:
        return [f"expected_2d_mask_got_{mask.ndim}d"]
    if mask.shape != expected_shape:
        issues.append(f"shape_mismatch:{mask.shape}_expected_{expected_shape}")
    if np.issubdtype(mask.dtype, np.floating) and not np.all(np.isfinite(mask)):
        issues.append("non_finite_mask_values")
    if valid_values is not None:
        unique_vals = {int(v) for v in np.unique(mask)}
        invalid = sorted(unique_vals - valid_values)
        if invalid:
            issues.append(f"invalid_mask_values:{invalid}")
    if require_nonempty and not np.any(mask > 0):
        issues.append("empty_mask")
    return issues


def validate_manifest_records(
    records: list[ManifestRecord],
    root_dir: str | Path,
    *,
    mode: str = "quick",
    dataset_id: str = "unknown",
    dataset_version: str = "unknown",
    expected_class_ids: set[int | str] | None = None,
) -> IntegrityReport:
    """Validate a collection of ``ManifestRecord`` items without modifying any files."""
    if mode not in {"quick", "full"}:
        raise ValueError(f"Unsupported verification mode '{mode}'. Use 'quick' or 'full'.")

    root = Path(root_dir)
    report = IntegrityReport(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        mode=mode,
        status="pass",
        total_images_found=len(records),
    )

    filename_locations: dict[str, list[str]] = defaultdict(list)
    hash_locations: dict[str, list[str]] = defaultdict(list)
    class_counter: Counter[str] = Counter()
    dim_counter: Counter[str] = Counter()
    channel_counter: Counter[str] = Counter()

    for rec in records:
        rel_img = Path(rec.relative_image_path)
        full_img = rel_img if rel_img.is_absolute() else root / rel_img
        filename_locations[full_img.name].append(rec.relative_image_path)

        if not full_img.is_file():
            report.missing_images.append(rec.relative_image_path)
            continue

        if mode == "full":
            ok, meta = inspect_image(full_img)
            if not ok:
                report.corrupted_images.append(rec.relative_image_path)
                continue
            width, height, channels = int(meta["width"]), int(meta["height"]), int(meta["channels"])
            dim_counter[f"{width}x{height}"] += 1
            channel_counter[str(channels)] += 1
            digest = file_sha256(full_img)
            hash_locations[digest].append(rec.relative_image_path)
            report.valid_images += 1
        else:
            if full_img.stat().st_size == 0:
                report.corrupted_images.append(rec.relative_image_path)
                continue
            if rec.width and rec.height:
                dim_counter[f"{rec.width}x{rec.height}"] += 1
            if rec.channels:
                channel_counter[str(rec.channels)] += 1
            if rec.sha256:
                hash_locations[rec.sha256].append(rec.relative_image_path)
            report.valid_images += 1

        if rec.relative_annotation_path:
            ann_path = Path(rec.relative_annotation_path)
            full_ann = ann_path if ann_path.is_absolute() else root / ann_path
            if not full_ann.is_file():
                report.missing_annotations.append(rec.relative_annotation_path)

        if rec.has_defect is True:
            report.defective_count += 1
        elif rec.has_defect is False:
            report.normal_count += 1
        else:
            report.unknown_label_count += 1

        for cid in rec.class_ids:
            if expected_class_ids is not None and cid not in expected_class_ids:
                report.invalid_annotations.append(
                    {"sample_id": rec.sample_id, "issue": f"unexpected_class_id:{cid}"}
                )
            class_counter[str(cid)] += 1

    report.duplicate_filenames = {
        name: paths for name, paths in sorted(filename_locations.items()) if len(paths) > 1
    }
    report.duplicate_sha256 = {
        digest: paths for digest, paths in sorted(hash_locations.items()) if len(paths) > 1
    }
    report.class_distribution = dict(sorted(class_counter.items()))
    report.dimension_counts = dict(dim_counter.most_common())
    report.channel_counts = dict(sorted(channel_counter.items()))

    if report.missing_images:
        report.errors.append(f"Missing {len(report.missing_images)} referenced image files.")
    if report.corrupted_images:
        report.errors.append(f"Detected {len(report.corrupted_images)} corrupted/empty images.")
    if report.invalid_annotations:
        report.errors.append(
            f"Detected {len(report.invalid_annotations)} invalid annotation entries."
        )
    if report.missing_annotations:
        report.warnings.append(
            f"Missing {len(report.missing_annotations)} referenced annotation files."
        )
    if report.duplicate_filenames:
        report.warnings.append(f"Found {len(report.duplicate_filenames)} duplicate filenames.")
    if report.duplicate_sha256:
        report.warnings.append(
            f"Found {len(report.duplicate_sha256)} exact SHA-256 duplicate groups."
        )

    if report.errors:
        report.status = "fail"
    elif report.warnings:
        report.status = "warning"
    else:
        report.status = "pass"

    return report


def check_split_leakage(records: list[ManifestRecord]) -> dict[str, list[str]]:
    """Detect parent-image, group-id, or SHA-256 hash leakage across splits."""
    parent_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        if not rec.split:
            continue
        parent_key = rec.parent_image_id or rec.source_image_id
        parent_splits[parent_key].add(rec.split)
        if rec.group_id:
            group_splits[rec.group_id].add(rec.split)
        if rec.sha256:
            hash_splits[rec.sha256].add(rec.split)

    return {
        "parent_image_leakage": sorted(k for k, s in parent_splits.items() if len(s) > 1),
        "group_id_leakage": sorted(k for k, s in group_splits.items() if len(s) > 1),
        "sha256_leakage": sorted(k for k, s in hash_splits.items() if len(s) > 1),
    }


def format_integrity_summary(report: IntegrityReport) -> str:
    """Format a concise human-readable summary of an ``IntegrityReport``."""
    lines = [
        f"Dataset: {report.dataset_id} ({report.dataset_version}) | mode={report.mode}",
        f"Status: {report.status.upper()}",
        f"Images: total={report.total_images_found}, valid={report.valid_images}, "
        f"missing={len(report.missing_images)}, corrupted={len(report.corrupted_images)}",
        f"Labels: defective={report.defective_count}, normal={report.normal_count}, "
        f"unknown={report.unknown_label_count}",
        f"Classes: {report.class_distribution}",
        f"Dimensions (top 5): {dict(list(report.dimension_counts.items())[:5])}",
    ]
    if report.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in report.warnings)
    if report.errors:
        lines.append("Errors:")
        lines.extend(f"  - {e}" for e in report.errors)
    return "\n".join(lines)
