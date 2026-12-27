#!/usr/bin/env python3
"""Prepare deterministic grouped train/val/test splits and YOLO exports for training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from steelvision.data.inventory import load_manifest_jsonl
from steelvision.data.taxonomy import (
    compute_class_weights,
    compute_image_sampling_weights,
    create_train_val_split_preserving_test,
    export_gc10_coco_to_yolo,
    export_voc_imagesets_to_yolo,
    save_split_json,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare training splits and YOLO exports.")
    parser.add_argument(
        "--dataset", required=True, choices=("gc10_det", "neu_det_corrected"), help="Dataset ID."
    )
    parser.add_argument("--extracted-dir", required=True, help="Path to extracted dataset root.")
    parser.add_argument("--output-dir", required=True, help="Output YOLO dataset directory.")
    parser.add_argument(
        "--manifest", default=None, help="Path to manifest.jsonl (required for gc10_det)."
    )
    parser.add_argument("--split-out", default=None, help="Optional split JSON output path.")
    parser.add_argument(
        "--val-ratio", type=float, default=0.20, help="Validation ratio inside train pool."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-copy-images", action="store_true", help="Write labels/data.yaml only."
    )
    args = parser.parse_args(argv)

    if args.dataset == "gc10_det":
        if not args.manifest:
            print("ERROR: --manifest is required for gc10_det.", file=sys.stderr)
            return 2
        records = load_manifest_jsonl(args.manifest)
        split_info = create_train_val_split_preserving_test(
            records, val_ratio=args.val_ratio, seed=args.seed, dataset_id="gc10_det"
        )
        train_recs = [r for r in records if r.assigned_split == "train"]
        train_counts = split_info["class_distributions"].get("train", {})
        class_weights = compute_class_weights(train_counts)
        img_weights = compute_image_sampling_weights(train_recs, class_weights)
        split_info["class_weights_tempered"] = class_weights
        split_info["train_image_sampling_weight_stats"] = {
            "min": min(img_weights) if img_weights else None,
            "max": max(img_weights) if img_weights else None,
            "count": len(img_weights),
        }
        split_path = (
            Path(args.split_out)
            if args.split_out
            else Path(args.output_dir) / "split_manifest_gc10.json"
        )
        save_split_json(split_info, split_path)
        export_info = export_gc10_coco_to_yolo(
            args.extracted_dir,
            args.output_dir,
            split_info["assignments"],
            copy_images=not args.no_copy_images,
        )
        print(
            json.dumps(
                {
                    "split_path": str(split_path),
                    "split_counts": split_info["split_counts"],
                    "leakage": split_info["leakage"],
                    "warnings": split_info["warnings"],
                    "class_weights_tempered": class_weights,
                    "export": export_info,
                },
                indent=2,
            )
        )
        return 0

    export_info = export_voc_imagesets_to_yolo(
        args.extracted_dir,
        args.output_dir,
        dataset_id="neu_det_corrected",
        copy_images=not args.no_copy_images,
    )
    print(json.dumps({"export": export_info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
