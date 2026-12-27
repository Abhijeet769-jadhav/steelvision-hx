#!/usr/bin/env python3
"""Non-destructive Git-based Google Colab / local bootstrap helper for SteelVision-HX."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from steelvision.config import ConfigError, load_storage_config

PROFILE_CHOICES = ("local", "local_windows", "colab", "colab_runtime", "colab_drive", "test")


def _run(cmd: list[str], cwd: Path | None = None) -> int:
    print(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    return int(proc.returncode)


def _git_output(args: list[str], cwd: Path) -> str | None:
    if not (cwd / ".git").is_dir():
        return None
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def collect_bootstrap_report(repo_dir: Path, profile: str) -> dict[str, Any]:
    """Collect factual runtime, Git commit, package, GPU, RAM, and disk metadata."""
    import steelvision

    pkg_versions: dict[str, str | None] = {}
    for mod in ("numpy", "pandas", "PIL", "yaml", "tqdm", "cv2", "matplotlib", "torch"):
        if importlib.util.find_spec(mod) is None:
            pkg_versions[mod] = None
            continue
        try:
            loaded = importlib.import_module(mod)
            pkg_versions[mod] = str(getattr(loaded, "__version__", "installed"))
        except Exception as exc:  # pragma: no cover
            pkg_versions[mod] = f"error: {exc}"

    gpu: dict[str, Any] = {"cuda_available": False, "devices": []}
    if pkg_versions.get("torch") and not str(pkg_versions["torch"]).startswith("error:"):
        import torch

        gpu["cuda_available"] = bool(torch.cuda.is_available())
        if gpu["cuda_available"]:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpu["devices"].append(
                    {
                        "index": i,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    }
                )

    disk = shutil.disk_usage(repo_dir)
    ram_gb: float | None = None
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
        try:
            ram_gb = round(
                (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3), 2
            )
        except OSError:
            ram_gb = None

    return {
        "steelvision_version": steelvision.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "in_colab": importlib.util.find_spec("google.colab") is not None,
        "repo_dir": str(repo_dir),
        "git_branch": _git_output(["branch", "--show-current"], repo_dir),
        "git_commit": _git_output(["rev-parse", "HEAD"], repo_dir),
        "storage_profile": profile,
        "cwd_free_gb": round(disk.free / (1024**3), 2),
        "ram_gb": ram_gb,
        "cpu_fallback_ready": True,
        "gpu": gpu,
        "packages": pkg_versions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safely locate/clone SteelVision-HX, install editable package, and report environment."
    )
    parser.add_argument(
        "--repo-url",
        default=None,
        help="Optional Git repository URL (public or user-authenticated) to clone if --repo-dir is missing.",
    )
    parser.add_argument(
        "--ref",
        default=None,
        help="Optional branch, tag, or commit SHA to check out (only on clean working tree).",
    )
    parser.add_argument(
        "--repo-dir",
        default="/content/steelvision-hx",
        help="Target directory for the repository (default: /content/steelvision-hx).",
    )
    parser.add_argument(
        "--extras",
        default="colab",
        help="Optional pip extras to install (e.g. 'colab', 'data,visualization', or '' for core only).",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILE_CHOICES,
        default="colab",
        help="Storage profile whose directories should be prepared.",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Optional path to write the JSON bootstrap execution report.",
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
                "Provide your authorized Git URL or upload the repository manually.",
                file=sys.stderr,
            )
            return 2
        rc = _run(["git", "clone", args.repo_url, str(repo_dir)])
        if rc != 0:
            print("ERROR: git clone failed.", file=sys.stderr)
            return rc
    else:
        print(f"Found existing repository directory: {repo_dir} (no destructive Git commands run).")

    dirty = _git_output(["status", "--short"], repo_dir)
    if dirty:
        print("WARNING: Uncommitted changes detected; leaving working tree untouched.")
    elif args.ref:
        rc = _run(["git", "checkout", args.ref], cwd=repo_dir)
        if rc != 0:
            print(f"ERROR: git checkout {args.ref} failed.", file=sys.stderr)
            return rc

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
    if storage_cfg.is_host_compatible:
        created = storage_cfg.ensure_directories()
        print(f"Ensured {len(created)} directories for profile '{storage_cfg.profile}'.")
    else:
        print(
            f"NOTE: Skipping directory creation because profile '{storage_cfg.profile}' targets "
            f"'{storage_cfg.path_flavor}' paths (incompatible with host '{os.name}')."
        )
        if args.profile in {"colab", "colab_runtime", "colab_drive"} and os.name == "nt":
            raise ConfigError(
                "Run bootstrap_colab.py with --profile local_windows on Windows, or inside Colab/Linux."
            )

    report = collect_bootstrap_report(repo_dir, args.profile)
    print(json.dumps(report, indent=2))
    if args.report_out:
        out = Path(args.report_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
