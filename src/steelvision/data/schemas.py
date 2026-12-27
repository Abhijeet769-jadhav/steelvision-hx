"""Versioned manifest, annotation, and future SteelFlow-0.5 schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any

MANIFEST_SCHEMA_VERSION = "1.0"
VALID_VALIDATION_STATUSES = frozenset({"pending", "valid", "warning", "error"})


def normalize_relative_path(path: str) -> str:
    """Normalize a relative path to POSIX forward slashes and block traversal/absolute paths."""
    if not path or not path.strip():
        raise ValueError("Relative path cannot be empty.")
    if "\x00" in path:
        raise ValueError(f"Relative path contains null byte: {path!r}")
    normalized = path.replace("\\", "/").strip()
    posix = PurePosixPath(normalized)
    if posix.is_absolute() or (len(normalized) >= 2 and normalized[1] == ":"):
        raise ValueError(f"Manifest path must be relative, got absolute path: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"Manifest path must not contain parent traversal ('..'): {path!r}")
    cleaned = posix.as_posix()
    if cleaned in {"", "."}:
        raise ValueError(f"Manifest path resolves to empty/current directory: {path!r}")
    return cleaned


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates (x_min, y_min, x_max, y_max)."""

    class_id: int | str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    label: str | None = None

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ManifestRecord:
    """Schema v1.0 unified record describing one image sample in a dataset manifest."""

    sample_id: str
    dataset_id: str
    dataset_version: str
    source_image_id: str
    relative_image_path: str
    parent_image_id: str | None = None
    relative_annotation_path: str | None = None
    width: int | None = None
    height: int | None = None
    channels: int | None = None
    file_size_bytes: int | None = None
    sha256: str | None = None
    annotation_sha256: str | None = None
    annotation_type: str | None = None
    class_ids: list[int | str] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
    annotation_count: int = 0
    has_defect: bool | None = None
    split: str | None = None
    official_split: str | None = None
    assigned_split: str | None = None
    group_id: str | None = None
    augmentation_status: str = "unknown"
    source_domain: str | None = None
    license_reference: str | None = None
    license_status: str = "review_required"
    validation_status: str = "pending"
    warnings: list[str] = field(default_factory=list)
    schema_version: str = MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.relative_image_path = normalize_relative_path(self.relative_image_path)
        if self.relative_annotation_path is not None:
            self.relative_annotation_path = normalize_relative_path(self.relative_annotation_path)
        if self.split is not None and self.assigned_split is None:
            self.assigned_split = self.split
        elif self.assigned_split is not None and self.split is None:
            self.split = self.assigned_split

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_manifest_record(record: ManifestRecord) -> list[str]:
    """Validate a single ``ManifestRecord`` against schema v1.0 invariants."""
    issues: list[str] = []
    if record.schema_version != MANIFEST_SCHEMA_VERSION:
        issues.append(
            f"unsupported_schema_version:{record.schema_version}_expected_{MANIFEST_SCHEMA_VERSION}"
        )
    if not record.sample_id or not record.sample_id.strip():
        issues.append("missing_sample_id")
    if not record.dataset_id or not record.dataset_id.strip():
        issues.append("missing_dataset_id")
    if not record.source_image_id or not record.source_image_id.strip():
        issues.append("missing_source_image_id")
    try:
        normalize_relative_path(record.relative_image_path)
    except ValueError as exc:
        issues.append(f"invalid_image_path:{exc}")
    if record.relative_annotation_path is not None:
        try:
            normalize_relative_path(record.relative_annotation_path)
        except ValueError as exc:
            issues.append(f"invalid_annotation_path:{exc}")
    if record.width is not None and record.width <= 0:
        issues.append(f"invalid_width:{record.width}")
    if record.height is not None and record.height <= 0:
        issues.append(f"invalid_height:{record.height}")
    if record.channels is not None and record.channels <= 0:
        issues.append(f"invalid_channels:{record.channels}")
    if record.annotation_count < 0:
        issues.append(f"invalid_annotation_count:{record.annotation_count}")
    if record.validation_status not in VALID_VALIDATION_STATUSES:
        issues.append(f"invalid_validation_status:{record.validation_status}")
    return issues


def validate_manifest_collection(records: list[ManifestRecord]) -> list[str]:
    """Validate all records in a manifest and check for duplicate ``sample_id`` entries."""
    issues: list[str] = []
    seen_ids: set[str] = set()
    for rec in records:
        if rec.sample_id in seen_ids:
            issues.append(f"duplicate_sample_id:{rec.sample_id}")
        else:
            seen_ids.add(rec.sample_id)
        for problem in validate_manifest_record(rec):
            issues.append(f"{rec.sample_id}:{problem}")
    return issues


@dataclass(frozen=True)
class SteelFlowMetadataSchema:
    """Proposed metadata schema for future original conveyor dataset (SteelFlow-0.5).

    No real samples exist in Phase 1 / 1.5; this schema documents planned fields only.
    """

    sample_id: str
    capture_timestamp_utc: str | None = None
    camera_model: str | None = None
    camera_distance_mm: float | None = None
    pixel_to_mm_x: float | None = None
    pixel_to_mm_y: float | None = None
    lighting_profile: str | None = None
    conveyor_speed_m_per_s: float | None = None
    production_session_id: str | None = None
    coil_or_batch_id: str | None = None
    steel_grade: str | None = None
    defect_category: str | None = None
    human_verified: bool = False
    is_normal: bool | None = None
    is_unknown_anomaly: bool = False
    annotation_type: str | None = None
