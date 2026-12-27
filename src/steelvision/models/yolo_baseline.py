"""Lazy Ultralytics YOLO wrapper (Baseline A) with explicit AGPL-3.0 licensing notice."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from steelvision.models.registry import get_model_spec
from steelvision.utils.logging import get_logger

logger = get_logger(__name__)


def require_ultralytics() -> Any:
    """Lazily import ``ultralytics`` with an actionable install error."""
    try:
        import ultralytics
    except ImportError as exc:
        raise ImportError(
            "Baseline A YOLO training requires 'ultralytics' (AGPL-3.0). Install on Colab via: "
            "python -m pip install -e '.[training]' (preserves Colab's preinstalled torch/CUDA)."
        ) from exc
    return ultralytics


def build_yolo_model(model_id: str = "yolo11n", weights_path: str | Path | None = None) -> Any:
    """Instantiate an Ultralytics YOLO model while logging licensing implications."""
    spec = get_model_spec(model_id)
    if spec.backend != "ultralytics":
        raise ValueError(f"Model '{model_id}' uses backend '{spec.backend}', not 'ultralytics'.")
    ultralytics = require_ultralytics()
    logger.warning(
        "Loaded Ultralytics model '%s' under license: %s. %s",
        model_id,
        spec.license,
        spec.commercial_use_note,
    )
    target = str(weights_path) if weights_path else spec.weights_name
    return ultralytics.YOLO(target)


def run_yolo_training(
    *,
    model_id: str,
    data_yaml: str | Path,
    output_project: str | Path,
    experiment_name: str,
    imgsz: int = 640,
    epochs: int = 50,
    batch: int = 16,
    lr0: float = 0.01,
    optimizer: str = "auto",
    amp: bool = True,
    patience: int = 15,
    seed: int = 42,
    device: str = "auto",
    resume_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Run Ultralytics detection training and return factual artifact metadata."""
    model = build_yolo_model(model_id=model_id, weights_path=resume_checkpoint)
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": batch,
        "lr0": lr0,
        "optimizer": optimizer,
        "amp": amp,
        "patience": patience,
        "seed": seed,
        "project": str(output_project),
        "name": experiment_name,
        "exist_ok": True,
        "resume": bool(resume_checkpoint),
    }
    if device != "auto":
        train_kwargs["device"] = device

    results = model.train(**train_kwargs)
    save_dir = Path(getattr(results, "save_dir", Path(output_project) / experiment_name))
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    metrics_dict = getattr(results, "results_dict", None)
    return {
        "model_id": model_id,
        "save_dir": str(save_dir),
        "best_weights": str(best_pt) if best_pt.is_file() else None,
        "last_weights": str(last_pt) if last_pt.is_file() else None,
        "metrics": dict(metrics_dict) if isinstance(metrics_dict, dict) else {},
    }


def export_yolo_onnx(weights_path: str | Path, *, imgsz: int = 640, half: bool = False) -> Path:
    """Export trained Ultralytics weights to ONNX format."""
    ultralytics = require_ultralytics()
    model = ultralytics.YOLO(str(weights_path))
    exported = model.export(format="onnx", imgsz=imgsz, half=half)
    return Path(str(exported))
