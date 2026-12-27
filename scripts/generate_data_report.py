#!/usr/bin/env python3
"""Generate a complete Phase 2.0 data-quality report bundle from a unified manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from steelvision.data.inventory import load_manifest_jsonl
from steelvision.data.quality import generate_quality_bundle
from steelvision.data.registry import DatasetRegistry
from steelvision.utils.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a consolidated data quality report.")
    parser.add_argument("--dataset", required=True, help="Registered dataset ID.")
    parser.add_argument("--manifest", required=True, help="Path to manifest.jsonl.")
    parser.add_argument("--output", required=True, help="Output report directory.")
    parser.add_argument(
        "--root",
        default=None,
        help="Optional extracted dataset root for pixel-level image statistics.",
    )
    parser.add_argument(
        "--compute-image-stats",
        action="store_true",
        help="Compute readability, aspect-ratio, brightness, contrast, and near-constant image stats.",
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
    bundle = generate_quality_bundle(
        records,
        Path(args.output).resolve(),
        dataset_id=spec.id,
        dataset_version=spec.version,
        root_dir=Path(args.root).resolve() if args.root else None,
        source_metadata=spec.to_summary_dict(),
        compute_image_stats=bool(args.compute_image_stats and args.root),
    )
    print(json.dumps({"dataset_id": spec.id, "records": len(records), "files": bundle}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
