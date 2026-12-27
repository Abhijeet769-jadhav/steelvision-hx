"""Configuration-driven training parameters for SteelVision-HX detection baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from steelvision.config.loader import load_yaml


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible experiment configuration for Phase 3.0 detection baselines."""

    experiment_name: str
    dataset_id: str
    data_yaml: str
    model_id: str = "yolo11n"
    imgsz: int = 640
    tile_size: int | None = None
    tile_overlap: float = 0.20
    batch_size: int = 16
    epochs: int = 50
    lr0: float = 0.01
    optimizer: str = "auto"
    amp: bool = True
    seed: int = 42
    patience: int = 15
    device: str = "auto"
    output_root: str = "outputs/experiments"
    resume_checkpoint: str | None = None
    manifest_path: str | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        data = load_yaml(path)
        block = data.get("training", data)
        if not isinstance(block, dict):
            raise ValueError(f"Expected mapping in training config: {path}")
        known = set(cls.__dataclass_fields__.keys())
        core = {k: v for k, v in block.items() if k in known and k != "extra"}
        extra = {k: v for k, v in block.items() if k not in known}
        if extra:
            core["extra"] = extra
        return cls(**core)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
