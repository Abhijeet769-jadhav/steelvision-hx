#!/usr/bin/env python3
"""Build a unified schema v1.0 JSONL/CSV manifest for any registered dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from steelvision.config import load_storage_config
from steelvision.data.adapters import build_dataset_manifest
from steelvision.data.inventory import (
    save_manifest_csv,
    save_manifest_jsonl,
    summarize_manifest,
)
from steelvision.data.registry import DatasetRegistry
from steelvision.data.schemas import validate_manifest_collection
from steelvision.utils.logging import configure_logging
from steelvision.utils.paths import dataset_subdir

PROFILE_CHOICES = ("local", "local_windows", "colab", "colab_runtime", "colab_drive", "test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate unified SteelVision-HX dataset manifest."
    )
    parser.add_argument("--dataset", required=True, help="Registered dataset ID.")
    parser.add_argument(
        "--root",
        "--extracted-dir",
        dest="extracted_dir",
        default=None,
        help="Dataset root directory (defaults to configured extracted_data_root).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for manifest.jsonl, manifest.csv, and manifest_summary.json.",
    )
    parser.add_argument(
        "--profile", "--storage-profile", dest="profile", choices=PROFILE_CHOICES, default=None
    )
    parser.add_argument(
        "--inspect-images", action="store_true", help="Verify image readability/sizes."
    )
    parser.add_argument("--compute-sha256", action="store_true", help="Compute SHA-256 checksums.")
    parser.add_argument(
        "--allow-disabled",
        action="store_true",
        help="Allow inspection-only manifest generation for disabled datasets (e.g. sd_saliency).",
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
        print(f"ERROR: Dataset directory not found: {extracted_dir}", file=sys.stderr)
        return 2

    output_dir = (
        Path(args.output_dir).resolve() if args.output_dir else storage.manifest_root / spec.id
    )

    try:
        records = build_dataset_manifest(
            spec.id,
            extracted_dir,
            dataset_version=spec.version,
            license_reference=spec.license,
            license_status=spec.commercial_use_status,
            inspect_images=args.inspect_images,
            compute_sha256=args.compute_sha256,
            allow_disabled=args.allow_disabled,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR [{spec.id}]: {exc}", file=sys.stderr)
        return 1

    issues = validate_manifest_collection(records)
    jsonl_path = save_manifest_jsonl(records, output_dir / "manifest.jsonl")
    csv_path = save_manifest_csv(records, output_dir / "manifest.csv")
    summary = summarize_manifest(records)
    summary["schema_validation_issues"] = issues
    summary_path = output_dir / "manifest_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "dataset_id": spec.id,
                "records": len(records),
                "schema_validation_issues": len(issues),
                "manifest_jsonl": str(jsonl_path),
                "manifest_csv": str(csv_path),
                "manifest_summary": str(summary_path),
            },
            indent=2,
        )
    )
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
