"""Future continual-learning, active-learning, replay, and distillation extension points."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VersionedArtifactRef:
    """Immutable reference linking a dataset manifest hash and model checkpoint hash."""

    artifact_id: str
    dataset_version: str
    manifest_sha256: str
    weights_sha256: str | None = None
    git_commit: str | None = None


@dataclass(frozen=True)
class KnowledgeDistillationConfig:
    """Placeholder hyperparameters for future teacher-student incremental learning."""

    teacher_checkpoint: str | None = None
    temperature: float = 4.0
    distill_weight: float = 0.5


@dataclass
class ReplayDatasetBuffer:
    """Simple metadata buffer tracking verified replay samples across learning rounds."""

    max_samples: int = 500
    entries: list[dict[str, Any]] = field(default_factory=list)

    def add(self, sample_id: str, class_names: list[str], human_verified: bool = False) -> None:
        if not human_verified:
            raise ValueError("Only human-verified samples may enter the continual replay buffer.")
        self.entries.append({"sample_id": sample_id, "class_names": list(class_names)})
        if len(self.entries) > self.max_samples:
            self.entries = self.entries[-self.max_samples :]


def select_uncertain_samples(
    predictions_with_conf: list[tuple[str, float]], *, top_k: int = 25
) -> list[tuple[str, float]]:
    """Select samples closest to decision boundary (confidence near 0.5) for active review."""
    ranked = sorted(predictions_with_conf, key=lambda kv: abs(float(kv[1]) - 0.5))
    return ranked[:top_k]
