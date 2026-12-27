#!/usr/bin/env python3
"""Configuration-driven detector training CLI."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from steelvision.training.config import TrainingConfig
from steelvision.training.trainer import train_detector_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train or dry-run a SteelVision-HX detector.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate config and print metadata only."
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume.")
    args = parser.parse_args(argv)

    cfg = TrainingConfig.from_yaml(args.config)
    overrides: dict[str, object] = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.imgsz is not None:
        overrides["imgsz"] = args.imgsz
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.resume is not None:
        overrides["resume_checkpoint"] = args.resume
    if overrides:
        cfg = replace(cfg, **overrides)  # type: ignore[arg-type]

    try:
        result = train_detector_run(cfg, dry_run=args.dry_run)
        print(json.dumps(result, indent=2))
        return 0
    except (FileNotFoundError, ImportError, NotImplementedError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
