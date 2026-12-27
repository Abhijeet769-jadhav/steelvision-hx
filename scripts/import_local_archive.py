#!/usr/bin/env python3
"""Import a user-provided local dataset archive safely (no credentials required)."""

from __future__ import annotations

import argparse
import json
import sys

from steelvision.config import load_storage_config
from steelvision.data.download import AcquisitionError, import_local_archive
from steelvision.data.registry import DatasetRegistry
from steelvision.utils.logging import configure_logging

PROFILE_CHOICES = ("local", "local_windows", "colab", "colab_runtime", "colab_drive", "test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safely import a local ZIP/TAR dataset archive.")
    parser.add_argument("--dataset", required=True, help="Registered dataset ID.")
    parser.add_argument("--archive", required=True, help="Path to local ZIP or TAR archive.")
    parser.add_argument(
        "--profile", "--storage-profile", dest="profile", choices=PROFILE_CHOICES, default=None
    )
    parser.add_argument(
        "--no-extract", action="store_true", help="Copy archive without extracting."
    )
    parser.add_argument("--force", action="store_true", help="Re-copy and re-extract if present.")
    parser.add_argument(
        "--allow-disabled",
        action="store_true",
        help="Allow importing a dataset that is disabled by default (verify license first).",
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

    if not spec.enabled and not args.allow_disabled:
        print(
            f"ERROR: Dataset '{spec.id}' is disabled by default. "
            "Review license terms and pass --allow-disabled to import for inspection.",
            file=sys.stderr,
        )
        return 2

    storage = load_storage_config(profile=args.profile)
    try:
        report = import_local_archive(
            spec,
            args.archive,
            raw_root=storage.raw_data_root,
            extracted_root=storage.extracted_data_root,
            extract=not args.no_extract,
            force=args.force,
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    except (AcquisitionError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR [{spec.id}]: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
