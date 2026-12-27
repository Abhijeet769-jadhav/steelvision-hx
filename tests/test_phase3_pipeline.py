"""Phase 3.0 unit tests: taxonomy, splitting, augmentation, metrics, NMS, stubs, training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from steelvision.anomaly.interfaces import validate_normal_reference_count
from steelvision.continual.interfaces import ReplayDatasetBuffer, select_uncertain_samples
from steelvision.data.schemas import BoundingBox, ManifestRecord
from steelvision.data.taxonomy import (
    box_to_yolo_line,
    compute_class_weights,
    compute_image_sampling_weights,
    create_train_val_split_preserving_test,
    get_taxonomy,
)
from steelvision.evaluation.metrics import compute_iou_matrix, evaluate_detections
from steelvision.inference.tiling_infer import non_max_suppression, run_tiled_inference
from steelvision.models.interfaces import DetectionPrediction
from steelvision.models.registry import get_model_spec, list_model_specs
from steelvision.preprocessing.augmentation import (
    AugmentationConfig,
    augment_sample,
    select_hard_negatives,
)
from steelvision.training.config import TrainingConfig
from steelvision.training.trainer import train_detector_run


def test_taxonomy_and_yolo_conversion_and_weights() -> None:
    tax = get_taxonomy("gc10_det")
    assert len(tax) == 10
    assert tax[9] == "10_yaozhed"
    box = BoundingBox(class_id=0, x_min=100, y_min=50, x_max=300, y_max=150)
    line = box_to_yolo_line(2, box, img_width=1000, img_height=500)
    parts = line.split()
    assert parts[0] == "2"
    assert abs(float(parts[1]) - 0.2) < 1e-5
    assert abs(float(parts[2]) - 0.2) < 1e-5

    w = compute_class_weights({"maj": 100, "min": 10})
    assert w["min"] > w["maj"]


def test_gc10_split_preserves_test_and_groups_parent() -> None:
    recs = [
        ManifestRecord(
            sample_id=f"gc10_det:train:p{i}",
            dataset_id="gc10_det",
            dataset_version="v5",
            source_image_id=f"p{i}.jpg",
            parent_image_id=f"parent_{i // 2}",
            relative_image_path=f"train/p{i}.jpg",
            official_split="train",
            split="train",
            class_names=["6_siban"],
            sha256=f"h{i}",
        )
        for i in range(10)
    ]
    recs.append(
        ManifestRecord(
            sample_id="gc10_det:test:t0",
            dataset_id="gc10_det",
            dataset_version="v5",
            source_image_id="t0.jpg",
            parent_image_id="test_parent",
            relative_image_path="test/t0.jpg",
            official_split="test",
            split="test",
            class_names=["8_yahen"],
            sha256="ht0",
        )
    )
    split = create_train_val_split_preserving_test(recs, val_ratio=0.20, seed=42)
    assert split["assignments"]["gc10_det:test:t0"] == "test"
    assert split["leakage"]["parent_image_leakage"] == []
    assert split["missing_group_id_count"] == 11
    for i in range(0, 10, 2):
        assert (
            split["assignments"][f"gc10_det:train:p{i}"]
            == split["assignments"][f"gc10_det:train:p{i + 1}"]
        )
    sw = compute_image_sampling_weights(recs, {"6_siban": 1.0, "8_yahen": 3.0})
    assert sw[-1] == 3.0


def test_augmentation_training_only_and_sync() -> None:
    img = np.full((64, 128, 3), 120, dtype=np.uint8)
    img[:, :20] = 240
    mask = np.zeros((64, 128), dtype=np.uint8)
    mask[10:20, 5:15] = 1
    boxes = [BoundingBox(class_id=0, x_min=5, y_min=10, x_max=15, y_max=20)]

    # Validation split MUST remain unmodified
    v_img, v_boxes, v_mask = augment_sample(img, boxes, mask, split="val")
    assert np.array_equal(v_img, img)
    assert np.array_equal(v_mask, mask)
    assert v_boxes == boxes

    # Forced horizontal flip keeps mask/box aligned
    cfg = AugmentationConfig(
        brightness_delta=0.0,
        contrast_range=(1.0, 1.0),
        gamma_range=(1.0, 1.0),
        noise_std=0.0,
        motion_blur_prob=0.0,
        reflection_prob=0.0,
        hflip_prob=1.0,
        vflip_prob=0.0,
    )
    a_img, a_boxes, a_mask = augment_sample(img, boxes, mask, split="train", cfg=cfg, seed=0)
    assert a_boxes is not None and len(a_boxes) == 1
    assert abs(a_boxes[0].x_min - (128 - 15)) < 1e-6
    assert a_mask is not None and int(a_mask[15, 118]) == 1
    assert int(a_img[10, 120, 0]) == 240
    assert (
        select_hard_negatives([("bg1", 0.9), ("bg2", 0.1)], min_conf=0.5)[0]["sample_id"] == "bg1"
    )


def test_detection_metrics_and_tiled_nms() -> None:
    a = np.array([[0, 0, 10, 10]], dtype=np.float64)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64)
    ious = compute_iou_matrix(a, b)
    assert abs(ious[0, 0] - 1.0) < 1e-9
    assert ious[0, 1] == 0.0

    gt = {"img1.jpg": [BoundingBox(class_id=0, x_min=10, y_min=10, x_max=50, y_max=50)]}
    preds = {
        "img1.jpg": [
            DetectionPrediction(class_id=0, score=0.95, x_min=10, y_min=10, x_max=50, y_max=50),
            DetectionPrediction(class_id=0, score=0.40, x_min=80, y_min=80, x_max=100, y_max=100),
        ]
    }
    report = evaluate_detections(gt, preds, num_classes=2, conf_threshold=0.5)
    assert report["map50"] == 1.0
    assert report["precision"] == 1.0
    assert report["recall"] == 1.0
    assert report["small_defect_recall_by_pixel_area"]["small_32_96sq"] == 1.0

    dups = [
        DetectionPrediction(class_id=1, score=0.9, x_min=10, y_min=10, x_max=50, y_max=50),
        DetectionPrediction(class_id=1, score=0.8, x_min=12, y_min=12, x_max=50, y_max=50),
    ]
    assert len(non_max_suppression(dups, iou_threshold=0.5)) == 1

    img = np.zeros((128, 256, 3), dtype=np.uint8)
    merged, stats = run_tiled_inference(
        img,
        lambda tile: [
            DetectionPrediction(class_id=0, score=0.8, x_min=5, y_min=5, x_max=20, y_max=20)
        ],
        tile_width=128,
        tile_height=128,
        overlap_x=0.20,
    )
    assert stats["tile_count"] >= 2
    assert len(merged) >= 1


def test_model_registry_training_dry_run_and_future_guards(repo_root: Path) -> None:
    specs = list_model_specs()
    assert any(s.id == "steel_lite_p2" for s in specs)
    assert "AGPL-3.0" in get_model_spec("yolo11n").license

    cfg = TrainingConfig.from_yaml(
        repo_root / "configs" / "experiments" / "gc10_yolo11n_baseline.yaml"
    )
    res = train_detector_run(cfg, dry_run=True)
    assert res["status"] == "DRY_RUN"

    with pytest.raises(ValueError, match="GC10-DET"):
        validate_normal_reference_count(2)

    buf = ReplayDatasetBuffer()
    with pytest.raises(ValueError, match="human-verified"):
        buf.add("s1", ["c"], human_verified=False)
    buf.add("s1", ["c"], human_verified=True)
    assert len(buf.entries) == 1
    assert select_uncertain_samples([("a", 0.99), ("b", 0.51)])[0][0] == "b"
