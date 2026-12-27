#!/usr/bin/env python3
"""CLI for listing datasets, checking specs, importing archives, or downloading datasets."""

from __future__ import annotations

import argparse
import json
import sys

from steelvision.config import load_storage_config
from steelvision.data.download import AcquisitionError, acquire_dataset
from steelvision.data.registry import DatasetRegistry
from steelvision.utils.logging import configure_logging

PROFILE_CHOICES = ("local", "local_windows", "colab", "colab_runtime", "colab_drive", "test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acquire or list SteelVision-HX datasets.")
    parser.add_argument(
        "--list", action="store_true", help="List all registered datasets and exit."
    )
    parser.add_argument(
        "--show", metavar="DATASET", default=None, help="Show JSON metadata for one dataset."
    )
    parser.add_argument("--dataset", metavar="DATASET", default=None, help="Dataset ID to acquire.")
    parser.add_argument("--all-enabled", action="store_true", help="Acquire all enabled datasets.")
    parser.add_argument(
        "--local-archive", default=None, help="Import a user-provided local ZIP/TAR archive."
    )
    parser.add_argument(
        "--profile", "--storage-profile", dest="profile", choices=PROFILE_CHOICES, default=None
    )
    parser.add_argument(
        "--no-extract", action="store_true", help="Download/import archive without extracting."
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download/re-extract even if present."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check disk space, credentials, and target paths without downloading or writing.",
    )
    parser.add_argument(
        "--safety-margin-gb",
        type=float,
        default=None,
        help="Additional free-disk safety margin in GB (defaults to storage.yaml safety setting).",
    )
    parser.add_argument(
        "--allow-disabled",
        action="store_true",
        help="Allow acquiring a dataset that is disabled by default (verify license first).",
    )
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args(argv)

    configure_logging(level=args.log_level)
    registry = DatasetRegistry.from_dir()

    if args.list:
        for spec in registry.list():
            flag = "enabled " if spec.enabled else "disabled"
            auth = "auth-required" if spec.requires_authentication else "no-auth"
            print(
                f"[P{spec.priority}] {spec.id:14s} | {flag} | {auth:13s} | "
                f"{spec.annotation_format:15s} | {spec.display_name}"
            )
        return 0

    if args.show:
        try:
            spec = registry.get(args.show)
        except KeyError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(spec.to_summary_dict(), indent=2))
        return 0

    if not args.dataset and not args.all_enabled:
        parser.error("Specify --list, --show <id>, --dataset <id>, or --all-enabled.")

    if args.local_archive and not args.dataset:
        parser.error("--local-archive requires --dataset <id>.")

    storage = load_storage_config(profile=args.profile)
    margin = args.safety_margin_gb if args.safety_margin_gb is not None else storage.minimum_free_gb
    targets = [registry.get(args.dataset)] if args.dataset else registry.list(enabled_only=True)

    exit_code = 0
    for spec in targets:
        try:
            report = acquire_dataset(
                spec,
                raw_root=storage.raw_data_root,
                extracted_root=storage.extracted_data_root,
                local_archive=args.local_archive,
                extract=not args.no_extract,
                force=args.force,
                allow_disabled=args.allow_disabled,
                dry_run=args.dry_run,
                safety_margin_gb=margin,
            )
            print(json.dumps(report.to_dict(), indent=2))
        except (AcquisitionError, FileNotFoundError, ValueError) as exc:
            print(f"ERROR [{spec.id}]: {exc}", file=sys.stderr)
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
