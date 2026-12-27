#!/usr/bin/env python3
"""Evaluate saved detection predictions JSON against ground-truth COCO JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from steelvision.data.adapters.gc10_det import _parse_coco_file
from steelvision.data.schemas import BoundingBox
from steelvision.data.taxonomy import get_taxonomy
from steelvision.evaluation.metrics import evaluate_detections
from steelvision.models.interfaces import DetectionPrediction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate SteelVision-HX detector predictions.")
    parser.add_argument("--dataset", default="gc10_det")
    parser.add_argument("--gt-coco", required=True, help="Ground-truth COCO JSON path.")
    parser.add_argument(
        "--predictions",
        required=True,
        help="JSON mapping image file_name -> list of DetectionPrediction dicts.",
    )
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--output", default=None, help="Optional JSON report output path.")
    args = parser.parse_args(argv)

    taxonomy = get_taxonomy(args.dataset)
    name_to_idx = {v: k for k, v in taxonomy.items()}
    parsed = _parse_coco_file(Path(args.gt_coco))

    gt_map: dict[str, list[BoundingBox]] = {}
    for img_id, meta in parsed["images"].items():
        fname = str(meta["file_name"])
        boxes: list[BoundingBox] = []
        for b in parsed["boxes_by_image"].get(img_id, []):
            label = str(b.label or "")
            if label in name_to_idx:
                boxes.append(
                    BoundingBox(
                        class_id=name_to_idx[label],
                        x_min=b.x_min,
                        y_min=b.y_min,
                        x_max=b.x_max,
                        y_max=b.y_max,
                        label=label,
                    )
                )
        gt_map[fname] = boxes

    raw_preds = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    pred_map = {
        fname: [DetectionPrediction(**item) for item in items] for fname, items in raw_preds.items()
    }
    report = evaluate_detections(
        gt_map,
        pred_map,
        num_classes=len(taxonomy),
        class_names=taxonomy,
        conf_threshold=args.conf_threshold,
    )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
