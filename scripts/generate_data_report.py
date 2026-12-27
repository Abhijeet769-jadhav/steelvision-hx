#!/usr/bin/env python3
"""Generate a consolidated Markdown/JSON data-quality report from a manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from steelvision.data.integrity import check_split_leakage
from steelvision.data.inventory import load_manifest_jsonl, summarize_manifest
from steelvision.data.registry import DatasetRegistry
from steelvision.utils.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a consolidated data quality report.")
    parser.add_argument("--dataset", required=True, help="Registered dataset ID.")
    parser.add_argument("--manifest", required=True, help="Path to manifest.jsonl.")
    parser.add_argument("--output", required=True, help="Output report directory.")
    parser.add_argument(
        "--integrity-json",
        default=None,
        help="Optional path to integrity verification.json to embed observed checks.",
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

    records = load_manifest_jsonl(args.manifest)
    summary = summarize_manifest(records)
    leakage = check_split_leakage(records)
    integrity_data = None
    if args.integrity_json:
        integ_path = Path(args.integrity_json)
        if integ_path.is_file():
            integrity_data = json.loads(integ_path.read_text(encoding="utf-8"))

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_json = {
        "dataset_metadata": spec.to_summary_dict(),
        "observed_manifest_summary": summary,
        "observed_leakage": leakage,
        "observed_integrity": integrity_data,
        "notes": "Source documentation metadata and observed manifest measurements are separated.",
    }
    json_path = out_dir / "data_quality_report.json"
    json_path.write_text(json.dumps(report_json, indent=2), encoding="utf-8")

    md_lines = [
        f"# Data Quality Report — {spec.display_name} (`{spec.id}`)",
        "",
        "## Source Documentation (Registry)",
        f"- **Official / selected URL:** {spec.source_url}",
        f"- **Version:** `{spec.version}`",
        f"- **License:** {spec.license}",
        f"- **Commercial use status:** `{spec.commercial_use_status}`",
        f"- **Annotation format:** `{spec.annotation_format}`",
        "",
        "## Observed Manifest Statistics",
        f"- **Total records:** {summary['total_records']}",
        f"- **Defective images:** {summary['defective_images']}",
        f"- **Normal images:** {summary['normal_images']}",
        f"- **Unknown-label images:** {summary['unknown_label_images']}",
        f"- **Total annotations:** {summary['total_annotations']}",
        f"- **Class name counts:** `{summary['class_name_counts']}`",
        f"- **Dimension counts:** `{dict(list(summary['dimension_counts'].items())[:10])}`",
        f"- **Official splits:** `{summary['official_split_counts']}`",
        f"- **Assigned splits:** `{summary['assigned_split_counts']}`",
        f"- **Total warnings in manifest:** {summary['total_warnings']}",
        "",
        "## Split Leakage Check",
        f"- `parent_image_leakage`: {len(leakage['parent_image_leakage'])}",
        f"- `group_id_leakage`: {len(leakage['group_id_leakage'])}",
        f"- `sha256_leakage`: {len(leakage['sha256_leakage'])}",
        "",
        "## Limitations",
        "- Public datasets do not guarantee 0.5 mm physical defect detectability without calibrated optics.",
        "- Verify third-party license terms before commercial use or redistribution.",
    ]
    md_path = out_dir / "data_quality_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {"report_json": str(json_path), "report_md": str(md_path), "records": len(records)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
