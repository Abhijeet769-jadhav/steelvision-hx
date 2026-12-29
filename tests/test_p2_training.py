"""Unit tests for SteelLiteP2Detector target encoding, decoding, and ablation routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from steelvision.data.schemas import BoundingBox
from steelvision.preprocessing.augmentation import apply_gamma, apply_sensor_noise
from steelvision.training.config import TrainingConfig
from steelvision.training.p2_trainer import (
    _prepare_p2_sample,
    assign_level,
    decode_p2_predictions,
    encode_p2_targets,
    load_yolo_label_file,
)
from steelvision.training.trainer import train_detector_run


def test_p2_level_routing_and_ablation() -> None:
    assert assign_level(24.0, use_p2_head=True) == "p2"
    assert assign_level(24.0, use_p2_head=False) == "p3"
    assert assign_level(80.0, use_p2_head=True) == "p3"
    assert assign_level(200.0, use_p2_head=True) == "p4"


def test_p2_encode_decode_roundtrip() -> None:
    boxes = [
        BoundingBox(class_id=2, x_min=100, y_min=80, x_max=124, y_max=104),  # tiny -> P2
        BoundingBox(class_id=5, x_min=200, y_min=200, x_max=360, y_max=340),  # large -> P4
    ]
    targets = encode_p2_targets(boxes, img_size=640, num_classes=10, use_p2_head=True)
    assert set(targets.keys()) == {"p2", "p3", "p4"}
    assert float(targets["p2"]["obj"].sum()) == 1.0
    assert float(targets["p3"]["obj"].sum()) == 0.0
    assert float(targets["p4"]["obj"].sum()) == 1.0

    # Decode exact probabilities directly (already_sigmoid=True)
    decoded = decode_p2_predictions(targets, img_size=640, conf_threshold=0.5, already_sigmoid=True)
    assert len(decoded) == 2
    by_cls = {p.class_id: p for p in decoded}
    assert abs(by_cls[2].x_min - 100.0) < 1.0
    assert abs(by_cls[2].x_max - 124.0) < 1.0
    assert abs(by_cls[5].y_min - 200.0) < 1.0
    assert abs(by_cls[5].y_max - 340.0) < 1.0


def test_yolo_label_loader_and_p2_dry_run(tmp_path: Path, repo_root: Path) -> None:
    lbl = tmp_path / "sample.txt"
    lbl.write_text("3 0.5 0.5 0.25 0.5\n", encoding="utf-8")
    boxes = load_yolo_label_file(lbl, img_w=200, img_h=100)
    assert len(boxes) == 1
    assert boxes[0].class_id == 3
    assert np.isclose(boxes[0].width, 50.0)
    assert np.isclose(boxes[0].height, 50.0)

    cfg = TrainingConfig.from_yaml(repo_root / "configs" / "experiments" / "gc10_p2_ablation.yaml")
    res = train_detector_run(cfg, dry_run=True)
    assert res["status"] == "DRY_RUN"
    assert res["model_spec"]["backend"] == "pytorch_native"


def test_gamma_lut_and_float32_noise() -> None:
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    gamma = 1.15
    lut_out = apply_gamma(img, gamma)
    ref_out = np.clip(np.power(img.astype(np.float32) / 255.0, gamma) * 255.0, 0, 255).astype(
        np.uint8
    )
    assert np.array_equal(lut_out, ref_out)

    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    n1 = apply_sensor_noise(img, rng1, std=3.0)
    n2 = apply_sensor_noise(img, rng2, std=3.0)
    assert n1.dtype == np.uint8 and n1.shape == img.shape
    assert np.array_equal(n1, n2)


def test_prepare_p2_sample_keeps_padding_clean() -> None:
    img = np.full((100, 200, 3), 120, dtype=np.uint8)
    boxes = [BoundingBox(class_id=1, x_min=20, y_min=20, x_max=60, y_max=60)]
    canvas, final_boxes = _prepare_p2_sample(
        img, boxes, imgsz=64, split_key="train", seed=123, pad_value=0
    )
    assert canvas.shape == (64, 64, 3)
    # 200x100 -> 64x32 centered -> top/bottom 16 px rows remain pure pad_value=0
    assert int(canvas[:16].max()) == 0
    assert int(canvas[48:].max()) == 0
    assert len(final_boxes) == 1
    assert final_boxes[0].y_min >= 16.0 and final_boxes[0].y_max <= 48.0
