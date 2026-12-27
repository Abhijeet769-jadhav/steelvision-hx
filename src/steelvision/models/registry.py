"""Model architecture registry with explicit framework licensing metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a baseline or experimental SteelVision-HX detector."""

    id: str
    family: str
    weights_name: str
    backend: str  # ultralytics | pytorch_native
    license: str
    commercial_use_note: str
    edge_friendly: bool
    supports_p2_head: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_SPECS: dict[str, ModelSpec] = {
    "yolo11n": ModelSpec(
        id="yolo11n",
        family="YOLO11",
        weights_name="yolo11n.pt",
        backend="ultralytics",
        license="AGPL-3.0 (Ultralytics dual license)",
        commercial_use_note=(
            "Free for academic/open-source AGPL-3.0 use. Proprietary commercial or embedded edge "
            "deployment requires an Ultralytics Enterprise License or switching to a permissive model."
        ),
        edge_friendly=True,
        supports_p2_head=False,
        description="Baseline A — Lightweight pretrained YOLO11 nano detector.",
    ),
    "yolov8n": ModelSpec(
        id="yolov8n",
        family="YOLOv8",
        weights_name="yolov8n.pt",
        backend="ultralytics",
        license="AGPL-3.0 (Ultralytics dual license)",
        commercial_use_note=(
            "Free for academic/open-source AGPL-3.0 use. Proprietary commercial deployment requires "
            "an Ultralytics Enterprise License."
        ),
        edge_friendly=True,
        supports_p2_head=False,
        description="Alternative lightweight Ultralytics baseline.",
    ),
    "steel_lite_p2": ModelSpec(
        id="steel_lite_p2",
        family="SteelLiteP2FPN",
        weights_name="steel_lite_p2_init",
        backend="pytorch_native",
        license="Project-owned / Apache-2.0 compatible (no AGPL dependency)",
        commercial_use_note=(
            "Pure PyTorch implementation with no Ultralytics/AGPL dependency; suitable for "
            "controlled P2 small-defect ablation experiments and future permissive edge export."
        ),
        edge_friendly=True,
        supports_p2_head=True,
        description="Advanced candidate — lightweight P2/P3/P4 FPN with optional SE attention.",
    ),
}


def get_model_spec(model_id: str) -> ModelSpec:
    """Return ``ModelSpec`` for ``model_id`` or raise ``KeyError``."""
    if model_id not in MODEL_SPECS:
        raise KeyError(f"Unknown model '{model_id}'. Available: {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[model_id]


def list_model_specs() -> list[ModelSpec]:
    """Return all registered model specs."""
    return list(MODEL_SPECS.values())
