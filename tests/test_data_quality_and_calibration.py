"""Tests for Phase 2.0 quality engine, calibration config, tiling stats, and manifest hashing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from steelvision.data.inventory import compute_manifest_sha256, save_manifest_jsonl
from steelvision.data.quality import evaluate_leakage_status, generate_quality_bundle
from steelvision.data.schemas import BoundingBox, ManifestRecord
from steelvision.preprocessing.calibration import UNKNOWN, OpticalCalibration
from steelvision.preprocessing.tiling import (
    reconstruct_mask_from_tiles,
    summarize_tiling,
    tile_image_and_boxes,
    tile_image_and_mask,
    tile_split_inheritance,
)


def test_quality_bundle_empty_and_corrupted_and_valid(tmp_path: Path) -> None:
    # Empty dataset -> WARNING + NOT_CHECKABLE leakage
    empty_dir = tmp_path / "empty_report"
    generate_quality_bundle([], empty_dir, dataset_id="empty", dataset_version="0")
    empty_summary = json.loads((empty_dir / "summary.json").read_text(encoding="utf-8"))
    assert empty_summary["overall_status"] == "WARNING"
    assert empty_summary["leakage_evaluation"]["status"] == "NOT_CHECKABLE"

    # Mixed valid + near-constant + corrupted dataset -> FAIL
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    Image.fromarray(np.full((32, 32), 128, dtype=np.uint8)).save(data_dir / "flat.png")
    (data_dir / "bad.jpg").write_bytes(b"not an image")

    recs = [
        ManifestRecord(
            sample_id="s1",
            dataset_id="d",
            dataset_version="1",
            source_image_id="flat.png",
            relative_image_path="flat.png",
            group_id="g1",
            sha256="aaa",
            split="train",
            class_ids=[1],
            class_names=["scratch"],
            annotation_count=1,
            validation_status="valid",
        ),
        ManifestRecord(
            sample_id="s2",
            dataset_id="d",
            dataset_version="1",
            source_image_id="bad.jpg",
            relative_image_path="bad.jpg",
            group_id="g2",
            sha256="bbb",
            split="val",
            validation_status="error",
            warnings=["corrupted_image"],
        ),
    ]
    out_dir = tmp_path / "mixed_report"
    files = generate_quality_bundle(
        recs,
        out_dir,
        dataset_id="d",
        dataset_version="1",
        root_dir=data_dir,
        compute_image_stats=True,
    )
    assert all(Path(p).is_file() for p in files.values())
    payload = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert payload["overall_status"] == "FAIL"
    assert payload["image_quality"]["near_constant_count"] == 1
    assert payload["image_quality"]["unreadable_count"] == 1
    assert payload["leakage_evaluation"]["status"] == "PASS"

    # Deterministic manifest SHA-256
    m1 = save_manifest_jsonl(recs, tmp_path / "m1.jsonl")
    m2 = save_manifest_jsonl(list(reversed(recs)), tmp_path / "m2.jsonl")
    assert compute_manifest_sha256(m1) == compute_manifest_sha256(m2)


def test_leakage_status_variants() -> None:
    # Missing group_id -> WARNING (cannot guarantee production independence)
    r1 = ManifestRecord(
        sample_id="a",
        dataset_id="d",
        dataset_version="1",
        source_image_id="a.jpg",
        relative_image_path="a.jpg",
        split="train",
        sha256="111",
    )
    r2 = ManifestRecord(
        sample_id="b",
        dataset_id="d",
        dataset_version="1",
        source_image_id="b.jpg",
        relative_image_path="b.jpg",
        split="val",
        sha256="222",
    )
    assert evaluate_leakage_status([r1, r2])["status"] == "WARNING"

    # Shared SHA-256 across splits -> FAIL
    r2.sha256 = "111"
    assert evaluate_leakage_status([r1, r2])["status"] == "FAIL"


def test_optical_calibration_unknown_and_computed(repo_root: Path) -> None:
    template = OpticalCalibration.from_yaml(repo_root / "configs" / "calibration.example.yaml")
    assert template.mm_per_pixel_x() == UNKNOWN
    assert template.mm_per_pixel_y() == UNKNOWN
    assert template.motion_blur_mm() == UNKNOWN
    assert template.summary()["physical_0_5mm_validated"] is False

    cal = OpticalCalibration(
        sensor_width_px=2000,
        sensor_height_px=1000,
        field_width_mm=200.0,
        field_height_mm=100.0,
        conveyor_speed_mm_per_s=500.0,
        exposure_seconds=0.0002,
    )
    assert cal.mm_per_pixel_x() == 0.1
    assert cal.mm_per_pixel_y() == 0.1
    assert abs(float(cal.motion_blur_mm()) - 0.1) < 1e-9
    assert cal.pixels_for_defect_mm(0.5)["x_pixels"] == 5.0


def test_tiling_mask_reconstruction_and_summary() -> None:
    image = np.zeros((128, 320), dtype=np.uint8)
    mask = np.zeros((128, 320), dtype=np.uint8)
    mask[20:50, 100:180] = 2
    boxes = [BoundingBox(class_id=2, x_min=100, y_min=20, x_max=180, y_max=50, label="class_2")]

    mtiles = tile_image_and_mask(
        image, mask, parent_image_id="p1.jpg", tile_width=128, tile_height=128, overlap_x=0.25
    )
    rebuilt = reconstruct_mask_from_tiles(mtiles)
    assert np.array_equal(rebuilt, mask)
    assert tile_split_inheritance(mtiles[0], "train")["inherited_split"] == "train"

    btiles = tile_image_and_boxes(
        image, boxes, parent_image_id="p1.jpg", tile_width=128, tile_height=128, overlap_x=0.25
    )
    summary = summarize_tiling(btiles, total_source_annotations=1, reconstruction_error=0.0)
    assert summary["source_image_count"] == 1
    assert summary["invalid_transformed_annotation_count"] == 0
    assert summary["positive_tile_ratio"] > 0.0
