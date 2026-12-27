"""Tests for unified manifests, multi-dataset adapters, storage safety, and dry-runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from steelvision.config.loader import ConfigError, expand_env_placeholders, load_storage_config
from steelvision.data.adapters import build_dataset_manifest
from steelvision.data.download import acquire_dataset
from steelvision.data.inventory import load_manifest_jsonl, save_manifest_jsonl
from steelvision.data.registry import DatasetRegistry
from steelvision.data.schemas import (
    ManifestRecord,
    normalize_relative_path,
    validate_manifest_collection,
    validate_manifest_record,
)
from steelvision.data.split import assign_group_splits


def test_normalize_relative_path_rules() -> None:
    assert normalize_relative_path(r"images\train\a.jpg") == "images/train/a.jpg"
    with pytest.raises(ValueError):
        normalize_relative_path("/abs/path.jpg")
    with pytest.raises(ValueError):
        normalize_relative_path("C:\\abs\\path.jpg")
    with pytest.raises(ValueError):
        normalize_relative_path("../escape.jpg")
    with pytest.raises(ValueError):
        normalize_relative_path("")


def test_manifest_validation_catches_bad_records(tmp_path: Path) -> None:
    rec = ManifestRecord(
        sample_id="s1",
        dataset_id="gc10_det",
        dataset_version="v1",
        source_image_id="a.jpg",
        relative_image_path="images/a.jpg",
        width=-10,
        schema_version="9.9",
        validation_status="bogus",
    )
    issues = validate_manifest_record(rec)
    assert any("unsupported_schema_version" in i for i in issues)
    assert any("invalid_width" in i for i in issues)
    assert any("invalid_validation_status" in i for i in issues)

    dup = ManifestRecord(
        sample_id="s1",
        dataset_id="gc10_det",
        dataset_version="v1",
        source_image_id="b.jpg",
        relative_image_path="images/b.jpg",
    )
    coll_issues = validate_manifest_collection([rec, dup])
    assert any("duplicate_sample_id:s1" in i for i in coll_issues)

    # Round-trip save/load preserves legacy compatibility when optional fields omitted
    legacy_file = tmp_path / "legacy.jsonl"
    legacy_file.write_text(
        json.dumps(
            {
                "sample_id": "leg:1",
                "dataset_id": "severstal",
                "dataset_version": "competition-2019",
                "source_image_id": "1.jpg",
                "relative_image_path": "train_images/1.jpg",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_manifest_jsonl(legacy_file)
    assert len(loaded) == 1
    assert loaded[0].license_status == "review_required"
    out = save_manifest_jsonl(loaded, tmp_path / "roundtrip.jsonl", validate=True)
    assert out.is_file()


def test_gc10_manifest_adapter_valid_and_invalid_boxes(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8)).save(tmp_path / "images" / "g1.jpg")
    xml = """<annotation>
      <filename>g1.jpg</filename>
      <size><width>200</width><height>100</height><depth>3</depth></size>
      <object>
        <name>1_chongkong</name>
        <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>60</ymax></bndbox>
      </object>
      <object>
        <name>1_chongkong</name>
        <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>60</ymax></bndbox>
      </object>
      <object>
        <name>unknown_label</name>
        <bndbox><xmin>150</xmin><ymin>10</ymin><xmax>250</xmax><ymax>60</ymax></bndbox>
      </object>
    </annotation>"""
    (tmp_path / "annotations" / "g1.xml").write_text(xml, encoding="utf-8")

    # Missing image referenced by XML
    (tmp_path / "annotations" / "missing.xml").write_text(
        "<annotation><filename>nope.jpg</filename><size><width>10</width><height>10</height></size></annotation>",
        encoding="utf-8",
    )

    records = build_dataset_manifest("gc10_det", tmp_path, inspect_images=True, compute_sha256=True)
    by_id = {r.sample_id: r for r in records}
    assert by_id["gc10_det:g1"].annotation_count == 3
    assert any("duplicate_bbox" in w for w in by_id["gc10_det:g1"].warnings)
    assert any("box_out_of_bounds" in w for w in by_id["gc10_det:g1"].warnings)
    assert any("non_canonical_class_name" in w for w in by_id["gc10_det:g1"].warnings)
    assert by_id["gc10_det:nope"].validation_status == "error"
    assert "missing_image_file" in by_id["gc10_det:nope"].warnings


def test_gc10_manifest_adapter_coco_format(tmp_path: Path) -> None:
    (tmp_path / "train").mkdir()
    Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8)).save(
        tmp_path / "train" / "img_01_001_jpg.rf.abc123.jpg"
    )
    payload = {
        "images": [
            {
                "id": 1,
                "file_name": "img_01_001_jpg.rf.abc123.jpg",
                "width": 200,
                "height": 100,
            }
        ],
        "categories": [{"id": 1, "name": "punching"}],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 40, 30]}],
    }
    (tmp_path / "train" / "_annotations.coco.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    recs = build_dataset_manifest("gc10_det", tmp_path, inspect_images=True)
    assert len(recs) == 1
    assert recs[0].annotation_type == "bbox_coco"
    assert recs[0].official_split == "train"
    assert recs[0].parent_image_id == "img_01_001_jpg"
    assert recs[0].class_names == ["punching"]


def test_neu_det_coco_and_voc_manifests(tmp_path: Path) -> None:
    coco_root = tmp_path / "neu_coco"
    (coco_root / "train").mkdir(parents=True)
    Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(coco_root / "train" / "n1.jpg")
    coco_payload = {
        "images": [{"id": 1, "file_name": "n1.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 0, "name": "scratches"}],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 0, "bbox": [5, 5, 20, 20]},
            {"id": 11, "image_id": 1, "category_id": 99, "bbox": [10, 10, 15, 15]},
        ],
    }
    (coco_root / "train" / "_annotations.coco.json").write_text(
        json.dumps(coco_payload), encoding="utf-8"
    )
    records = build_dataset_manifest("neu_det", coco_root, inspect_images=True)
    assert len(records) == 1
    assert records[0].official_split == "train"
    assert records[0].annotation_type == "bbox_coco"
    assert any("unknown_category_id:99" in w for w in records[0].warnings)
    assert any("category_count_1_differs_from_original_6" in w for w in records[0].warnings)

    # VOC fallback
    voc_root = tmp_path / "neu_voc"
    (voc_root / "valid").mkdir(parents=True)
    Image.fromarray(np.zeros((80, 80, 3), dtype=np.uint8)).save(voc_root / "valid" / "v1.jpg")
    (voc_root / "valid" / "v1.xml").write_text(
        "<annotation><filename>v1.jpg</filename><size><width>80</width><height>80</height></size>"
        "<object><name>patches</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>30</xmax><ymax>40</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )
    voc_records = build_dataset_manifest("neu_det", voc_root, inspect_images=True)
    assert len(voc_records) == 1
    assert voc_records[0].official_split == "val"
    assert voc_records[0].annotation_type == "bbox_pascal_voc"


def test_sd_saliency_disabled_gate(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(tmp_path / "images" / "s1.jpg")
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(tmp_path / "masks" / "s1.png")

    with pytest.raises(ValueError, match="disabled by default"):
        build_dataset_manifest("sd_saliency", tmp_path)

    records = build_dataset_manifest("sd_saliency", tmp_path, allow_disabled=True)
    assert len(records) == 1
    assert records[0].annotation_type == "binary_saliency_mask"
    assert records[0].relative_annotation_path == "masks/s1.png"
    assert "saliency_mask_not_semantic_defect_label" in records[0].warnings


def test_split_groups_duplicate_sha256_and_handles_small_sets() -> None:
    recs = [
        ManifestRecord(
            sample_id="a",
            dataset_id="d",
            dataset_version="1",
            source_image_id="a.jpg",
            relative_image_path="a.jpg",
            sha256="deadbeef",
        ),
        ManifestRecord(
            sample_id="b",
            dataset_id="d",
            dataset_version="1",
            source_image_id="b.jpg",
            relative_image_path="b.jpg",
            sha256="deadbeef",
        ),
        ManifestRecord(
            sample_id="c",
            dataset_id="d",
            dataset_version="1",
            source_image_id="c.jpg",
            relative_image_path="c.jpg",
            sha256="cafebabe",
        ),
    ]
    manifest = assign_group_splits(recs, seed=7)
    assert manifest.assignments["a"] == manifest.assignments["b"]
    assert any("2 groups" in w for w in manifest.warnings)

    single = [
        ManifestRecord(
            sample_id="only",
            dataset_id="d",
            dataset_version="1",
            source_image_id="only.jpg",
            relative_image_path="only.jpg",
        )
    ]
    single_manifest = assign_group_splits(single, seed=7)
    assert single_manifest.assignments["only"] == "train"
    assert any("Only 1 group" in w for w in single_manifest.warnings)


def test_storage_env_expansion_and_dry_run(tmp_path: Path, repo_root: Path) -> None:
    with pytest.raises(ConfigError, match="STEELVISION_WORKSPACE"):
        expand_env_placeholders("${STEELVISION_WORKSPACE}/sub", {}, "project_root")

    cfg = load_storage_config(
        profile="colab_drive",
        env={
            "STEELVISION_WORKSPACE": "/content/drive/MyDrive/SteelVision-HX/workspace/steelvision-hx"
        },
        repo_root=repo_root,
    )
    assert cfg.profile == "colab_drive"
    assert "workspace" in str(cfg.project_root)

    win_cfg = load_storage_config(profile="local_windows", repo_root=repo_root)
    assert win_cfg.minimum_free_gb >= 0

    spec = DatasetRegistry.from_dir(repo_root / "configs" / "datasets").get("neu_det")
    dry = acquire_dataset(
        spec,
        raw_root=tmp_path / "raw",
        extracted_root=tmp_path / "ext",
        dry_run=True,
        safety_margin_gb=1.0,
    )
    assert dry.status == "dry_run"
    assert "DRY RUN" in dry.notes
    assert not (tmp_path / "raw").exists()
