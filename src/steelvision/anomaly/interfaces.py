"""Future anomaly-detection extension points (PatchCore, EfficientAD, memory banks).

IMPORTANT: GC10-DET contains only 2 verified normal images — DO NOT train anomaly detectors
on GC10-DET as a normal-reference dataset. Wait for KolektorSDD/SDD2 or SteelFlow-0.5 normal coils.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

MIN_RECOMMENDED_NORMAL_IMAGES = 100


class AnomalyDetectorProtocol(Protocol):
    """Protocol for future unsupervised / few-shot industrial surface anomaly detectors."""

    def fit_normal_bank(self, normal_image_paths: list[str]) -> None: ...
    def score_image(self, image_path: str) -> float: ...


@dataclass(frozen=True)
class MemoryBankConfig:
    """Configuration stub for PatchCore / EfficientAD normal-reference feature banks."""

    method: str = "patchcore"  # patchcore | efficientad
    backbone: str = "wide_resnet50_2"
    coreset_sampling_ratio: float = 0.10
    min_normal_images: int = MIN_RECOMMENDED_NORMAL_IMAGES


def validate_normal_reference_count(
    normal_image_count: int, *, minimum: int = MIN_RECOMMENDED_NORMAL_IMAGES
) -> None:
    """Raise ``ValueError`` if normal-reference data is insufficient for anomaly modeling."""
    if normal_image_count < minimum:
        raise ValueError(
            f"Insufficient verified normal images for anomaly detection: got {normal_image_count}, "
            f"minimum recommended is {minimum}. (GC10-DET has only 2 normal images.)"
        )
