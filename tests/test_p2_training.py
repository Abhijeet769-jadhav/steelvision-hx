"""Unit tests for SteelLiteP2Detector target encoding, decoding, and ablation routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from steelvision.data.schemas import BoundingBox
from steelvision.training.config import TrainingConfig
from steelvision.training.p2_trainer import (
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
