"""Shared detection prediction and edge-deployment model interfaces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DetectionPrediction:
    """Single predicted bounding box in global image pixel coordinates."""

    class_id: int
    score: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    label: str | None = None
    source_tile_index: int | None = None

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EdgeModelDescriptor:
    """Deployment-oriented metadata compatible with ONNX Runtime, TensorRT, FP16/INT8, Jetson."""

    model_id: str
    framework: str
    license: str
    commercial_license_note: str
    input_size: tuple[int, int]
    num_classes: int
    parameter_count: int | None = None
    weights_size_mb: float | None = None
    latency_ms_mean: float | None = None
    precision: str = "fp32"
    export_formats: tuple[str, ...] = ("pt", "onnx")
    target_runtimes: tuple[str, ...] = ("cpu", "onnxruntime", "tensorrt", "jetson")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
