"""Synthetic end-to-end integration test exercising the real Phase 1.5 data pipeline."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from steelvision.data.adapters import build_dataset_manifest
from steelvision.data.adapters.severstal import decode_rle, encode_rle
from steelvision.data.download import import_local_archive
from steelvision.data.extract import UnsafeArchiveError, safe_extract
from steelvision.data.integrity import check_split_leakage, validate_manifest_records
from steelvision.data.inventory import (
    load_manifest_jsonl,
    save_manifest_csv,
    save_manifest_jsonl,
    scan_directory_inventory,
    summarize_manifest,
)
from steelvision.data.registry import DatasetRegistry
from steelvision.data.schemas import validate_manifest_collection
from steelvision.data.split import assign_group_splits
from steelvision.preprocessing.tiling import reconstruct_from_tiles, tile_image_and_mask


def test_synthetic_severstal_e2e_pipeline(tmp_path: Path) -> None:
    """Run full archive -> extract -> inventory -> manifest -> split -> tile -> reconstruct flow."""
    src_dir = tmp_path / "src_severstal"
    (src_dir / "train_images").mkdir(parents=True)

    rows = ["ImageId,ClassId,EncodedPixels"]
    sample_rles: dict[str, str] = {}
    for idx in range(6):
        arr = np.full((64, 128, 3), idx * 35 + 10, dtype=np.uint8)
        img_name = f"synth_{idx}.jpg"
        Image.fromarray(arr).save(src_dir / "train_images" / img_name, quality=98)
        if idx % 2 == 0:
            mask = np.zeros((64, 128), dtype=np.uint8)
            mask[12:24, 24:48] = 1
            rle = encode_rle(mask)
            sample_rles[img_name] = rle
            rows.append(f"{img_name},1,{rle}")
        else:
            rows.append(f"{img_name},1,")

    (src_dir / "train.csv").write_text("\n".join(rows), encoding="utf-8")

    archive_path = tmp_path / "severstal_synth.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(src_dir).as_posix())

    # 1. Registry + import + safe extraction
    registry = DatasetRegistry.from_dir()
    spec = registry.get("severstal")
    raw_root = tmp_path / "raw"
    extracted_root = tmp_path / "extracted"
    acq_report = import_local_archive(spec, archive_path, raw_root, extracted_root, extract=True)
    assert acq_report.status == "imported"
    assert acq_report.extracted_files == 7
    extracted_dir = Path(acq_report.extracted_dir)
    assert (extracted_dir / ".extraction_complete.json").is_file()

    # 2. Inventory scan
    inv = scan_directory_inventory(
        extracted_dir,
        image_extensions=spec.expected_image_extensions,
        dataset_id=spec.id,
        dataset_version=spec.version,
        inspect_dimensions=True,
        compute_sha256=True,
    )
    assert inv["total_images"] == 6
    assert inv["corrupted_images"] == []

    # 3. Unified manifest generation + atomic serialization + reload round-trip
    records = build_dataset_manifest(
        spec.id,
        extracted_dir,
        dataset_version=spec.version,
        license_reference=spec.license,
        license_status=spec.commercial_use_status,
        inspect_images=True,
        compute_sha256=True,
    )
    assert len(records) == 6
    assert validate_manifest_collection(records) == []

    manifest_jsonl = tmp_path / "manifests" / "manifest.jsonl"
    manifest_csv = tmp_path / "manifests" / "manifest.csv"
    save_manifest_jsonl(records, manifest_jsonl, validate=True)
    save_manifest_csv(records, manifest_csv)
    assert manifest_csv.is_file()

    reloaded = load_manifest_jsonl(manifest_jsonl, validate=True)
    assert [r.sample_id for r in reloaded] == [r.sample_id for r in records]
    assert [r.sha256 for r in reloaded] == [r.sha256 for r in records]
    summary = summarize_manifest(reloaded)
    assert summary["total_records"] == 6
    assert summary["defective_images"] == 3
    assert summary["normal_images"] == 3

    # 4. Integrity check
    integ = validate_manifest_records(
        reloaded,
        extracted_dir,
        mode="full",
        dataset_id=spec.id,
        dataset_version=spec.version,
        expected_class_ids={1, 2, 3, 4},
    )
    assert integ.status == "pass"
    assert integ.valid_images == 6

    # 5. Leakage-aware split + explicit leakage verification
    split = assign_group_splits(
        reloaded,
        train_ratio=0.67,
        val_ratio=0.16,
        test_ratio=0.17,
        seed=42,
        dataset_id=spec.id,
        dataset_version=spec.version,
    )
    assert sum(split.sample_counts.values()) == 6
    leakage = check_split_leakage(reloaded)
    assert leakage == {
        "parent_image_leakage": [],
        "group_id_leakage": [],
        "sha256_leakage": [],
    }

    # 6. Tiling + mask alignment + reconstruction
    target_name = "synth_0.jpg"
    img = np.asarray(Image.open(extracted_dir / "train_images" / target_name))
    mask = decode_rle(sample_rles[target_name], height=64, width=128)
    tiles = tile_image_and_mask(
        img,
        mask,
        parent_image_id=target_name,
        tile_width=64,
        tile_height=64,
        overlap_x=0.25,
        overlap_y=0.0,
    )
    assert all(t.parent_image_id == target_name for t in tiles)
    assert all(t.mask is not None and t.mask.shape == (64, 64) for t in tiles)
    rebuilt = reconstruct_from_tiles(tiles)
    assert np.array_equal(rebuilt, img)


def test_unsafe_zip_and_missing_annotation_detection(tmp_path: Path) -> None:
    """Confirm traversal archives are blocked and missing annotations surface as warnings."""
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "blocked")

    try:
        safe_extract(evil_zip, tmp_path / "dest")
    except UnsafeArchiveError:
        pass
    else:
        raise AssertionError("Expected UnsafeArchiveError for traversal entry")
    assert not (tmp_path / "escape.txt").exists()

    # GC10-DET orphan image without XML produces missing_xml_annotation warning
    gc_dir = tmp_path / "gc10_missing"
    gc_dir.mkdir()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(gc_dir / "orphan.jpg")
    records = build_dataset_manifest("gc10_det", gc_dir, inspect_images=True)
    assert len(records) == 1
    assert records[0].validation_status == "warning"
    assert "missing_xml_annotation" in records[0].warnings
