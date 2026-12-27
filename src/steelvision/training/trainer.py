"""Configuration-driven detector training runner with metadata & artifact logging."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any

from steelvision.models.registry import get_model_spec
from steelvision.models.yolo_baseline import run_yolo_training
from steelvision.training.config import TrainingConfig
from steelvision.training.p2_trainer import run_p2_training
from steelvision.utils.hashing import file_sha256
from steelvision.utils.reproducibility import set_global_seed, utc_now_iso


def _git_commit_sha(cwd: Path | None = None) -> str | None:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def _write_run_metadata(exp_dir: Path, payload: dict[str, Any]) -> Path:
    exp_dir.mkdir(parents=True, exist_ok=True)
    meta_json = exp_dir / "experiment_metadata.json"
    meta_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = exp_dir / "experiment_log.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(
                ["timestamp_utc", "experiment_name", "model_id", "dataset_id", "status", "git_sha"]
            )
        writer.writerow(
            [
                payload["timestamp_utc"],
                payload["config"]["experiment_name"],
                payload["config"]["model_id"],
                payload["config"]["dataset_id"],
                payload["status"],
                payload.get("git_commit") or "",
            ]
        )
    return meta_json


def train_detector_run(cfg: TrainingConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Execute or dry-run a reproducible detection experiment."""
    set_global_seed(cfg.seed)
    spec = get_model_spec(cfg.model_id)
    exp_dir = Path(cfg.output_root) / cfg.experiment_name
    data_yaml_path = Path(cfg.data_yaml)
    data_yaml_sha = file_sha256(data_yaml_path) if data_yaml_path.is_file() else None
    manifest_sha = (
        file_sha256(Path(cfg.manifest_path))
        if (cfg.manifest_path and Path(cfg.manifest_path).is_file())
        else None
    )

    metadata: dict[str, Any] = {
        "timestamp_utc": utc_now_iso(),
        "git_commit": _git_commit_sha(),
        "model_spec": spec.to_dict(),
        "config": cfg.to_dict(),
        "data_yaml_exists": data_yaml_path.is_file(),
        "data_yaml_sha256": data_yaml_sha,
        "manifest_sha256": manifest_sha,
        "status": "DRY_RUN" if dry_run else "STARTED",
        "results": None,
    }

    if dry_run:
        return metadata

    if not data_yaml_path.is_file():
        raise FileNotFoundError(
            f"Training data.yaml not found: {data_yaml_path}. Run scripts/prepare_training_data.py first."
        )

    if spec.backend == "ultralytics":
        res = run_yolo_training(
            model_id=cfg.model_id,
            data_yaml=data_yaml_path,
            output_project=cfg.output_root,
            experiment_name=cfg.experiment_name,
            imgsz=cfg.imgsz,
            epochs=cfg.epochs,
            batch=cfg.batch_size,
            lr0=cfg.lr0,
            optimizer=cfg.optimizer,
            amp=cfg.amp,
            patience=cfg.patience,
            seed=cfg.seed,
            device=cfg.device,
            resume_checkpoint=cfg.resume_checkpoint,
        )
        metadata["status"] = "COMPLETED"
        metadata["results"] = res
        _write_run_metadata(exp_dir, metadata)
        return metadata

    if spec.backend == "pytorch_native":
        res = run_p2_training(cfg)
        metadata["status"] = "COMPLETED"
        metadata["results"] = res
        _write_run_metadata(exp_dir, metadata)
        return metadata

    raise NotImplementedError(f"Unsupported training backend: '{spec.backend}'.")
