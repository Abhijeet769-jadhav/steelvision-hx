#!/usr/bin/env python3
"""Non-destructive Google Colab / local bootstrap helper for SteelVision-HX."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

from steelvision.config import load_storage_config


def _run(cmd: list[str], cwd: Path | None = None) -> int:
    print(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely locate/clone SteelVision-HX, install editable package, and prepare directories."
    )
    parser.add_argument(
        "--repo-url",
        default=None,
        help="Optional Git repository URL to clone if --repo-dir does not already exist.",
    )
    parser.add_argument(
        "--repo-dir",
        default="/content/steelvision-hx",
        help="Target directory for the repository (default: /content/steelvision-hx).",
    )
    parser.add_argument(
        "--extras",
        default="viz",
        help="Optional pip extras to install (e.g. 'viz', 'data,viz', or '' for core only).",
    )
    parser.add_argument(
        "--profile",
        choices=("local", "local_windows", "colab", "colab_runtime", "colab_drive", "test"),
        default="colab",
        help="Storage profile whose directories should be prepared.",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip running pip install -e .",
    )
    args = parser.parse_args(argv)

    repo_dir = Path(args.repo_dir).resolve()
    if not repo_dir.exists():
        if not args.repo_url or "<your-" in args.repo_url:
            print(
                f"ERROR: Repository directory {repo_dir} does not exist and no valid --repo-url was provided.\n"
                "Provide your published Git URL or upload/extract the repository manually.",
                file=sys.stderr,
            )
            return 2
        rc = _run(["git", "clone", args.repo_url, str(repo_dir)])
        if rc != 0:
            print("ERROR: git clone failed.", file=sys.stderr)
            return rc
    else:
        print(f"Found existing repository directory: {repo_dir} (no destructive Git commands run).")
        if (repo_dir / ".git").is_dir():
            status = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            if status.stdout.strip():
                print(
                    "WARNING: Uncommitted changes detected in repository; leaving working tree untouched."
                )

    if not (repo_dir / "pyproject.toml").is_file():
        print(
            f"ERROR: {repo_dir} does not look like a SteelVision-HX repo (missing pyproject.toml).",
            file=sys.stderr,
        )
        return 2

    if not args.skip_install:
        target = f".[{args.extras}]" if args.extras.strip() else "."
        rc = _run([sys.executable, "-m", "pip", "install", "-e", target], cwd=repo_dir)
        if rc != 0:
            print("ERROR: Editable package installation failed.", file=sys.stderr)
            return rc

    importlib.invalidate_caches()
    try:
        import steelvision

        print(f"Imported steelvision v{steelvision.__version__} successfully.")
    except ImportError as exc:
        print(f"ERROR: Failed to import steelvision after install: {exc}", file=sys.stderr)
        return 1

    storage_cfg = load_storage_config(profile=args.profile, repo_root=repo_dir)
    created = storage_cfg.ensure_directories()
    print(f"Ensured {len(created)} directories for profile '{storage_cfg.profile}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
