#!/usr/bin/env python3
"""Read-only dataset integrity verification and data-quality report CLI."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from steelvision.config import load_storage_config
from steelvision.data.adapters import build_dataset_manifest
from steelvision.data.integrity import (
    IntegrityReport,
    check_split_leakage,
    format_integrity_summary,
    validate_manifest_records,
)
from steelvision.data.inventory import (
    save_manifest_csv,
    save_manifest_jsonl,
    scan_directory_inventory,
    summarize_manifest,
)
from steelvision.data.registry import DatasetRegistry
from steelvision.utils.logging import configure_logging
from steelvision.utils.paths import dataset_subdir

PROFILE_CHOICES = ("local", "local_windows", "colab", "colab_runtime", "colab_drive", "test")


def _write_quality_bundle(
    report: IntegrityReport,
    summary: dict[str, object],
    leakage: dict[str, list[str]],
    output_dir: Path,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    verification_json = output_dir / "verification.json"
    verification_md = output_dir / "verification.md"
    class_csv = output_dir / "class_distribution.csv"
    summary_json = output_dir / "manifest_summary.json"
    errors_csv = output_dir / "errors.csv"
    warnings_csv = output_dir / "warnings.csv"

    payload = report.to_dict()
    payload["leakage"] = leakage
    verification_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with class_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_key", "count"])
        for cls_key, count in sorted(report.class_distribution.items()):
            writer.writerow([cls_key, count])

    with errors_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["type", "detail"])
        for msg in report.errors:
            writer.writerow(["error", msg])
        for p in report.missing_images:
            writer.writerow(["missing_image", p])
        for p in report.corrupted_images:
            writer.writerow(["corrupted_image", p])
        for item in report.invalid_annotations:
            writer.writerow(["invalid_annotation", json.dumps(item)])

    with warnings_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["type", "detail"])
        for msg in report.warnings:
            writer.writerow(["warning", msg])
        for p in report.missing_annotations:
            writer.writerow(["missing_annotation", p])
        for name, paths in report.duplicate_filenames.items():
            writer.writerow(["duplicate_filename", f"{name}: {paths}"])
        for digest, paths in report.duplicate_sha256.items():
            writer.writerow(["duplicate_sha256", f"{digest}: {paths}"])

    md_lines = [
        f"# Data Quality Verification — {report.dataset_id}",
        "",
        f"- **Version:** `{report.dataset_version}`",
        f"- **Mode:** `{report.mode}`",
        f"- **Status:** `{report.status.upper()}`",
        f"- **Generated (UTC):** `{report.generated_at}`",
        f"- **Images found:** {report.total_images_found} (valid={report.valid_images}, missing={len(report.missing_images)}, corrupted={len(report.corrupted_images)})",
        f"- **Labels:** defective={report.defective_count}, normal={report.normal_count}, unknown={report.unknown_label_count}",
        f"- **Class distribution:** `{report.class_distribution}`",
        f"- **Top dimensions:** `{dict(list(report.dimension_counts.items())[:10])}`",
        f"- **Leakage check:** `{leakage}`",
        "",
        "## Warnings",
    ]
    md_lines.extend([f"- {w}" for w in report.warnings] or ["- None"])
    md_lines.extend(["", "## Errors"])
    md_lines.extend([f"- {e}" for e in report.errors] or ["- None"])
    verification_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "verification_json": str(verification_json),
        "verification_md": str(verification_md),
        "class_distribution_csv": str(class_csv),
        "manifest_summary_json": str(summary_json),
        "errors_csv": str(errors_csv),
        "warnings_csv": str(warnings_csv),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify an extracted SteelVision-HX dataset read-only."
    )
    parser.add_argument("--dataset", required=True, help="Registered dataset ID (e.g. severstal).")
    parser.add_argument(
        "--mode", choices=("quick", "full"), default="quick", help="Verification depth."
    )
    parser.add_argument(
        "--root",
        "--extracted-dir",
        dest="extracted_dir",
        default=None,
        help="Override extracted dataset directory (defaults to storage profile path).",
    )
    parser.add_argument(
        "--profile", "--storage-profile", dest="profile", choices=PROFILE_CHOICES, default=None
    )
    parser.add_argument("--report-out", default=None, help="Optional path to save JSON report.")
    parser.add_argument(
        "--quality-dir",
        default=None,
        help="Directory for structured data quality bundle (defaults to <report_root>/data_quality/<dataset>).",
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write normalized JSONL/CSV manifest alongside verification.",
    )
    parser.add_argument(
        "--allow-disabled",
        action="store_true",
        help="Allow inspection-only verification of disabled datasets (e.g. sd_saliency).",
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
            f"ERROR: Extracted dataset directory not found: {extracted_dir}\n"
            f"Acquire or import the dataset first with scripts/download_dataset.py --dataset {spec.id}.",
            file=sys.stderr,
        )
        return 2

    quality_dir = (
        Path(args.quality_dir).resolve()
        if args.quality_dir
        else storage.report_root / "data_quality" / spec.id
    )
    report_out = (
        Path(args.report_out)
        if args.report_out
        else storage.report_root / f"{spec.id}_integrity_{args.mode}.json"
    )

    try:
        records = build_dataset_manifest(
            spec.id,
            extracted_dir,
            dataset_version=spec.version,
            license_reference=spec.license,
            license_status=spec.commercial_use_status,
            inspect_images=(args.mode == "full"),
            compute_sha256=(args.mode == "full"),
            allow_disabled=args.allow_disabled,
        )
    except ValueError as exc:
        # Fallback read-only directory inventory check when annotations aren't recognized
        print(f"NOTE: Falling back to directory inventory scan: {exc}", file=sys.stderr)
        inventory = scan_directory_inventory(
            extracted_dir,
            image_extensions=spec.expected_image_extensions,
            dataset_id=spec.id,
            dataset_version=spec.version,
            inspect_dimensions=(args.mode == "full"),
            compute_sha256=(args.mode == "full"),
        )
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
        print(json.dumps(inventory, indent=2))
        print(f"Saved JSON report: {report_out}")
        return 0 if not inventory["corrupted_images"] else 1

    expected_ids = set(spec.class_ids) if (spec.class_ids and spec.id == "severstal") else None
    report = validate_manifest_records(
        records,
        extracted_dir,
        mode=args.mode,
        dataset_id=spec.id,
        dataset_version=spec.version,
        expected_class_ids=expected_ids,
    )
    report.save_json(report_out)
    leakage = check_split_leakage(records)
    summary = summarize_manifest(records)
    bundle = _write_quality_bundle(report, summary, leakage, quality_dir)

    if args.write_manifest:
        manifest_dir = storage.manifest_root / spec.id
        save_manifest_jsonl(records, manifest_dir / "manifest.jsonl")
        save_manifest_csv(records, manifest_dir / "manifest.csv")
        print(f"Saved manifest: {manifest_dir / 'manifest.jsonl'}")

    print(format_integrity_summary(report))
    print(f"Saved JSON report: {report_out}")
    print(f"Saved quality bundle: {quality_dir} ({len(bundle)} files)")
    return 0 if report.status in {"pass", "warning"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
