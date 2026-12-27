"""Tests for image, box, mask, hashing, and manifest integrity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from steelvision.data.integrity import (
    check_split_leakage,
    inspect_image,
    validate_bounding_box,
    validate_manifest_records,
    validate_normalized_yolo_box,
    validate_segmentation_mask,
)
from steelvision.data.schemas import BoundingBox, ManifestRecord
from steelvision.utils.hashing import file_sha256, verify_sha256


def test_inspect_valid_and_corrupt_images(
    synthetic_image_file: Path, corrupt_image_file: Path, tmp_path: Path
) -> None:
    ok, meta = inspect_image(synthetic_image_file)
    assert ok is True
    assert meta["width"] == 128
    assert meta["height"] == 64
    assert meta["channels"] == 3

    ok_bad, meta_bad = inspect_image(corrupt_image_file)
    assert ok_bad is False
    assert "corrupted_image" in meta_bad["error"]

    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    ok_empty, meta_empty = inspect_image(empty)
    assert ok_empty is False
    assert meta_empty["error"] == "empty_file"


def test_file_hashing(synthetic_image_file: Path) -> None:
    digest = file_sha256(synthetic_image_file)
    assert len(digest) == 64
    assert verify_sha256(synthetic_image_file, digest.upper()) is True
    assert verify_sha256(synthetic_image_file, "0" * 64) is False


def test_bounding_box_and_yolo_validation() -> None:
    good = BoundingBox(class_id=1, x_min=5, y_min=5, x_max=20, y_max=25)
    assert validate_bounding_box(good, 100, 100, valid_class_ids={1, 2}) == []

    bad = BoundingBox(class_id=9, x_min=-1, y_min=10, x_max=-5, y_max=150)
    issues = validate_bounding_box(bad, 100, 100, valid_class_ids={1, 2})
    assert "invalid_class_id:9" in issues
    assert "non_positive_box_size" in issues
    assert "box_out_of_bounds" in issues

    assert validate_normalized_yolo_box(0, 0.5, 0.5, 0.2, 0.3, {0, 1}) == []
    assert "normalized_coordinate_out_of_range" in validate_normalized_yolo_box(
        0, 1.2, 0.5, 0.2, 0.3
    )


def test_segmentation_mask_validation() -> None:
    mask = np.zeros((10, 20), dtype=np.uint8)
    mask[2:5, 3:7] = 1
    assert validate_segmentation_mask(mask, (10, 20), {0, 1}, require_nonempty=True) == []
    assert "shape_mismatch:(10, 20)_expected_(8, 20)" in validate_segmentation_mask(mask, (8, 20))
    assert "invalid_mask_values:[1]" in validate_segmentation_mask(mask, (10, 20), {0, 2})


def test_manifest_validation_detects_duplicates_and_corruption(
    synthetic_image_file: Path, corrupt_image_file: Path
) -> None:
    root = synthetic_image_file.parent
    dup = root / "dup_copy.jpg"
    dup.write_bytes(synthetic_image_file.read_bytes())

    records = [
        ManifestRecord(
            sample_id="a",
            dataset_id="syn",
            dataset_version="1",
            source_image_id="sample.jpg",
            relative_image_path="sample.jpg",
            class_ids=[1],
            has_defect=True,
        ),
        ManifestRecord(
            sample_id="b",
            dataset_id="syn",
            dataset_version="1",
            source_image_id="dup_copy.jpg",
            relative_image_path="dup_copy.jpg",
            class_ids=[],
            has_defect=False,
        ),
        ManifestRecord(
            sample_id="c",
            dataset_id="syn",
            dataset_version="1",
            source_image_id="corrupt.jpg",
            relative_image_path="corrupt.jpg",
            class_ids=[],
            has_defect=False,
        ),
    ]
    report = validate_manifest_records(
        records, root, mode="full", dataset_id="syn", dataset_version="1"
    )
    assert report.status == "fail"
    assert report.corrupted_images == ["corrupt.jpg"]
    assert len(report.duplicate_sha256) == 1


def test_check_split_leakage() -> None:
    recs = [
        ManifestRecord(
            sample_id="t1",
            dataset_id="syn",
            dataset_version="1",
            source_image_id="img1.jpg",
            parent_image_id="img1.jpg",
            relative_image_path="t1.jpg",
            split="train",
            sha256="abc",
        ),
        ManifestRecord(
            sample_id="t2",
            dataset_id="syn",
            dataset_version="1",
            source_image_id="img1_tile2.jpg",
            parent_image_id="img1.jpg",
            relative_image_path="t2.jpg",
            split="val",
            sha256="def",
        ),
    ]
    leak = check_split_leakage(recs)
    assert leak["parent_image_leakage"] == ["img1.jpg"]
