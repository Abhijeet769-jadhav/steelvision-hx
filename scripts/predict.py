#!/usr/bin/env python3
"""Run global or overlapping tiled detector inference using a trained Ultralytics checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from steelvision.inference.tiling_infer import run_tiled_inference
from steelvision.models.interfaces import DetectionPrediction
from steelvision.models.yolo_baseline import require_ultralytics
from steelvision.preprocessing.image_io import load_image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run global or tiled defect inference.")
    parser.add_argument("--weights", required=True, help="Trained model weights (.pt or .onnx).")
    parser.add_argument("--source", required=True, help="Image file or directory.")
    parser.add_argument("--mode", choices=("global", "tiled"), default="global")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--output", required=True, help="Output predictions JSON path.")
    args = parser.parse_args(argv)

    try:
        ultralytics = require_ultralytics()
    except ImportError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    model = ultralytics.YOLO(args.weights)
    src = Path(args.source)
    images = (
        [src]
        if src.is_file()
        else sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    )

    def _predict_arr(arr) -> list[DetectionPrediction]:
        res = model.predict(arr, conf=args.conf, verbose=False)
        out: list[DetectionPrediction] = []
        for r in res:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy()
            for b, sc, c in zip(xyxy, confs, clss, strict=True):
                out.append(
                    DetectionPrediction(
                        class_id=int(c),
                        score=float(sc),
                        x_min=float(b[0]),
                        y_min=float(b[1]),
                        x_max=float(b[2]),
                        y_max=float(b[3]),
                    )
                )
        return out

    all_preds: dict[str, list[dict[str, object]]] = {}
    latencies: list[float] = []
    for img_path in images:
        img = load_image(img_path)
        if args.mode == "tiled":
            preds, stats = run_tiled_inference(
                img,
                _predict_arr,
                parent_image_id=img_path.name,
                tile_width=args.tile_size,
                tile_height=args.tile_size,
                overlap_x=args.overlap,
                overlap_y=args.overlap,
                nms_iou_threshold=args.iou,
                score_threshold=args.conf,
            )
            latencies.append(float(stats["latency_ms"]))
        else:
            t0 = time.perf_counter()
            preds = _predict_arr(img)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        all_preds[img_path.name] = [p.to_dict() for p in preds]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_preds, indent=2), encoding="utf-8")
    mean_ms = sum(latencies) / max(1, len(latencies))
    print(
        json.dumps(
            {"images": len(images), "mode": args.mode, "mean_latency_ms": round(mean_ms, 2)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
