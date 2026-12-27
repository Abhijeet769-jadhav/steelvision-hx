#!/usr/bin/env python3
"""Verify Python, optional packages, GPU/CUDA, disk, RAM, and storage config."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from steelvision.config import load_project_config, load_storage_config


def _package_version(module_name: str) -> str | None:
    if importlib.util.find_spec(module_name) is None:
        return None
    try:
        module = __import__(module_name)
        ver = getattr(module, "__version__", None)
        if ver is None:
            from importlib.metadata import version as dist_version

            try:
                ver = dist_version(module_name)
            except Exception:
                ver = "installed (version unknown)"
        return str(ver)
    except Exception as exc:  # pragma: no cover - defensive runtime report
        return f"error: {exc}"


def collect_environment_report(profile: str | None = None) -> dict[str, Any]:
    """Collect a factual environment diagnostic dictionary."""
    project_cfg = load_project_config()
    storage_cfg = load_storage_config(profile=profile)

    in_colab = importlib.util.find_spec("google.colab") is not None
    gpu_info: dict[str, Any] = {"cuda_available": False, "device_count": 0, "devices": []}

    torch_version = _package_version("torch")
    if torch_version is not None and not torch_version.startswith("error:"):
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        gpu_info["cuda_available"] = cuda_ok
        if cuda_ok:
            gpu_info["device_count"] = int(torch.cuda.device_count())
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpu_info["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    }
                )

    probe_path = storage_cfg.project_root
    while not probe_path.exists() and probe_path.parent != probe_path:
        probe_path = probe_path.parent
    disk = shutil.disk_usage(probe_path)

    packages = {
        pkg: _package_version(pkg)
        for pkg in (
            "numpy",
            "pandas",
            "PIL",
            "yaml",
            "tqdm",
            "cv2",
            "matplotlib",
            "seaborn",
            "torch",
            "pytest",
            "ruff",
            "nbformat",
            "kaggle",
            "roboflow",
        )
    }

    return {
        "project": project_cfg.name,
        "phase": project_cfg.phase,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "in_google_colab": in_colab,
        "profile": storage_cfg.profile,
        "storage_roots": storage_cfg.as_dict(),
        "disk_probe_path": str(probe_path),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "credentials_present": {
            "kaggle_env": bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")),
            "kaggle_json": (
                Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
            ).is_file(),
            "roboflow_api_key": bool(os.environ.get("ROBOFLOW_API_KEY")),
        },
        "gpu": gpu_info,
        "packages": packages,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the SteelVision-HX runtime environment.")
    parser.add_argument(
        "--profile",
        choices=("local", "local_windows", "colab", "colab_runtime", "colab_drive", "test"),
        default=None,
    )
    parser.add_argument("--json", action="store_true", help="Print report as JSON.")
    args = parser.parse_args(argv)

    report = collect_environment_report(profile=args.profile)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"Project: {report['project']} (Phase {report['phase']})")
    print(f"Python:  {report['python_version']} ({report['python_executable']})")
    print(f"OS:      {report['platform']} | Colab={report['in_google_colab']}")
    print(f"Profile: {report['profile']}")
    print(
        f"Disk:    {report['disk_free_gb']:.2f} GB free / {report['disk_total_gb']:.2f} GB total "
        f"(at {report['disk_probe_path']})"
    )
    print(
        f"CUDA:    available={report['gpu']['cuda_available']} devices={report['gpu']['devices']}"
    )
    print("Packages:")
    for name, version in report["packages"].items():
        status = version if version is not None else "NOT INSTALLED"
        print(f"  - {name:12s}: {status}")
    print("Credentials present (booleans only, never values):")
    for key, present in report["credentials_present"].items():
        print(f"  - {key:18s}: {present}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
