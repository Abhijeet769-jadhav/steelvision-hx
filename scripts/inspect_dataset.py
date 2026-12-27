#!/usr/bin/env python3
"""Read-only dataset inspection and optional manifest generation CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from steelvision.config import load_storage_config
from steelvision.data.adapters.gc10_det import inspect_gc10_layout
from steelvision.data.adapters.neu_det import inspect_neu_det_layout
from steelvision.data.adapters.sd_saliency import inspect_sd_saliency_layout
from steelvision.data.adapters.severstal import (
    build_severstal_manifest,
    load_severstal_train_df,
    summarize_severstal_df,
)
from steelvision.data.inventory import (
    save_manifest_csv,
    save_manifest_jsonl,
    scan_directory_inventory,
)
from steelvision.data.registry import DatasetRegistry
from steelvision.utils.logging import configure_logging
from steelvision.utils.paths import dataset_subdir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a SteelVision-HX dataset directory.")
    parser.add_argument("--dataset", required=True, help="Registered dataset ID.")
    parser.add_argument("--extracted-dir", default=None, help="Override extracted directory path.")
    parser.add_argument("--profile", choices=("local", "colab", "test"), default=None)
    parser.add_argument(
        "--write-manifest", action="store_true", help="Write JSONL/CSV manifest (Severstal)."
    )
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args(argv)

    configure_logging(level=args.log_level)
    registry = DatasetRegistry.from_dir()
    try:
        spec = registry.get(args.dataset)
    except KeyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    storage = load_storage_config(profile=args.profile)
    extracted_dir = (
        Path(args.extracted_dir).resolve()
        if args.extracted_dir
        else dataset_subdir(storage.extracted_data_root, spec.id, spec.version)
    )

    if not extracted_dir.is_dir():
        print(
            json.dumps(
                {"registry_metadata": spec.to_summary_dict(), "extracted_dir_exists": False},
                indent=2,
            )
        )
        print(
            f"NOTE: Directory {extracted_dir} does not exist yet. Showing registry metadata only.",
            file=sys.stderr,
        )
        return 0

    result: dict[str, object] = {
        "registry_metadata": spec.to_summary_dict(),
        "extracted_dir_exists": True,
        "inventory": scan_directory_inventory(
            extracted_dir,
            image_extensions=spec.expected_image_extensions,
            dataset_id=spec.id,
            dataset_version=spec.version,
        ),
    }

    if spec.id == "severstal" and (extracted_dir / "train.csv").is_file():
        df = load_severstal_train_df(extracted_dir / "train.csv")
        result["severstal_summary"] = summarize_severstal_df(df)
        if args.write_manifest:
            records = build_severstal_manifest(
                extracted_dir,
                dataset_version=spec.version,
                license_reference=spec.license,
            )
            manifest_dir = storage.manifest_root / spec.id
            jsonl_path = save_manifest_jsonl(records, manifest_dir / "manifest.jsonl")
            csv_path = save_manifest_csv(records, manifest_dir / "manifest.csv")
            result["manifest_jsonl"] = str(jsonl_path)
            result["manifest_csv"] = str(csv_path)
    elif spec.id == "gc10_det":
        result["layout_inspection"] = inspect_gc10_layout(extracted_dir)
    elif spec.id == "neu_det":
        result["layout_inspection"] = inspect_neu_det_layout(extracted_dir)
    elif spec.id == "sd_saliency":
        result["layout_inspection"] = inspect_sd_saliency_layout(extracted_dir)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
