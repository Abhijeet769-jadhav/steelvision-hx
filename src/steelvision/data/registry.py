"""Configurable dataset registry backed by YAML files in ``configs/datasets/``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from steelvision.config.loader import ConfigError, load_yaml
from steelvision.utils.paths import find_repo_root

REQUIRED_FIELDS = (
    "id",
    "display_name",
    "version",
    "priority",
    "task_types",
    "source_url",
    "access_method",
    "license",
    "license_verified",
    "commercial_use_status",
    "annotation_format",
    "expected_image_extensions",
    "archive_patterns",
    "enabled",
    "requires_authentication",
)


@dataclass(frozen=True)
class DatasetSpec:
    """Parsed metadata entry for a single registered dataset."""

    id: str
    display_name: str
    version: str
    priority: int
    task_types: tuple[str, ...]
    source_url: str
    access_method: str
    license: str
    license_verified: bool
    commercial_use_status: str
    annotation_format: str
    expected_image_extensions: tuple[str, ...]
    archive_patterns: tuple[str, ...]
    enabled: bool
    requires_authentication: bool
    variant: str | None = None
    selected_mirror: str | None = None
    candidate_mirrors: tuple[str, ...] = ()
    reference_url: str | None = None
    download_status: str = "not_downloaded"
    integrity_status: str = "not_verified"
    class_ids: tuple[int | str, ...] = ()
    class_names: dict[int | str, str] = field(default_factory=dict)
    expected_files: tuple[str, ...] = ()
    auth_env_vars: tuple[str, ...] = ()
    estimated_download_gb: float | None = None
    estimated_extracted_gb: float | None = None
    accessed_date: str | None = None
    notes: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], source_file: Path | None = None) -> DatasetSpec:
        """Validate required registry fields and construct a ``DatasetSpec``."""
        missing = [name for name in REQUIRED_FIELDS if name not in data]
        if missing:
            ctx = f" in {source_file}" if source_file else ""
            raise ConfigError(f"Dataset config{ctx} is missing required fields: {missing}")

        dataset_id = str(data["id"]).strip()
        if not dataset_id:
            raise ConfigError(f"Dataset 'id' cannot be empty ({source_file}).")

        raw_class_names = data.get("class_names") or {}
        if not isinstance(raw_class_names, dict):
            raise ConfigError(f"Dataset '{dataset_id}' field 'class_names' must be a mapping.")

        return cls(
            id=dataset_id,
            display_name=str(data["display_name"]),
            version=str(data["version"]),
            priority=int(data["priority"]),
            task_types=tuple(str(t) for t in data["task_types"]),
            source_url=str(data["source_url"]),
            access_method=str(data["access_method"]),
            license=str(data["license"]),
            license_verified=bool(data["license_verified"]),
            commercial_use_status=str(data["commercial_use_status"]),
            annotation_format=str(data["annotation_format"]),
            expected_image_extensions=tuple(
                str(ext).lower() for ext in data["expected_image_extensions"]
            ),
            archive_patterns=tuple(str(p) for p in data["archive_patterns"]),
            enabled=bool(data["enabled"]),
            requires_authentication=bool(data["requires_authentication"]),
            variant=str(data["variant"]) if data.get("variant") is not None else None,
            selected_mirror=(
                str(data["selected_mirror"]) if data.get("selected_mirror") is not None else None
            ),
            candidate_mirrors=tuple(str(m) for m in (data.get("candidate_mirrors") or ())),
            reference_url=(
                str(data["reference_url"]) if data.get("reference_url") is not None else None
            ),
            download_status=str(data.get("download_status", "not_downloaded")),
            integrity_status=str(data.get("integrity_status", "not_verified")),
            class_ids=tuple(data.get("class_ids") or ()),
            class_names={k: str(v) for k, v in raw_class_names.items()},
            expected_files=tuple(str(f) for f in (data.get("expected_files") or ())),
            auth_env_vars=tuple(str(v) for v in (data.get("auth_env_vars") or ())),
            estimated_download_gb=(
                float(data["estimated_download_gb"])
                if data.get("estimated_download_gb") is not None
                else None
            ),
            estimated_extracted_gb=(
                float(data["estimated_extracted_gb"])
                if data.get("estimated_extracted_gb") is not None
                else None
            ),
            accessed_date=(
                str(data["accessed_date"]) if data.get("accessed_date") is not None else None
            ),
            notes=str(data.get("notes", "")).strip(),
            raw=dict(data),
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a safe serializable summary (never contains secret values)."""
        return {
            "id": self.id,
            "display_name": self.display_name,
            "version": self.version,
            "variant": self.variant,
            "priority": self.priority,
            "task_types": list(self.task_types),
            "source_url": self.source_url,
            "selected_mirror": self.selected_mirror,
            "access_method": self.access_method,
            "annotation_format": self.annotation_format,
            "license": self.license,
            "license_verified": self.license_verified,
            "commercial_use_status": self.commercial_use_status,
            "enabled": self.enabled,
            "requires_authentication": self.requires_authentication,
            "download_status": self.download_status,
            "integrity_status": self.integrity_status,
            "estimated_download_gb": self.estimated_download_gb,
            "estimated_extracted_gb": self.estimated_extracted_gb,
            "accessed_date": self.accessed_date,
        }


class DatasetRegistry:
    """In-memory catalog loaded from YAML dataset configuration files."""

    def __init__(self, datasets: dict[str, DatasetSpec]) -> None:
        self._datasets = dict(datasets)

    @classmethod
    def from_dir(cls, datasets_dir: str | Path | None = None) -> DatasetRegistry:
        """Load all ``*.yaml`` / ``*.yml`` dataset specs from ``datasets_dir``."""
        target = (
            Path(datasets_dir)
            if datasets_dir is not None
            else find_repo_root() / "configs" / "datasets"
        )
        if not target.is_dir():
            raise ConfigError(f"Dataset config directory not found: {target}")

        loaded: dict[str, DatasetSpec] = {}
        for cfg_file in sorted(target.iterdir()):
            if cfg_file.suffix.lower() not in {".yaml", ".yml"} or not cfg_file.is_file():
                continue
            spec = DatasetSpec.from_dict(load_yaml(cfg_file), source_file=cfg_file)
            if spec.id in loaded:
                raise ConfigError(f"Duplicate dataset id '{spec.id}' found in {cfg_file}")
            loaded[spec.id] = spec

        return cls(loaded)

    def get(self, dataset_id: str) -> DatasetSpec:
        """Return the ``DatasetSpec`` for ``dataset_id`` or raise ``KeyError``."""
        if dataset_id not in self._datasets:
            available = ", ".join(sorted(self._datasets.keys()))
            raise KeyError(f"Unknown dataset '{dataset_id}'. Available: {available}")
        return self._datasets[dataset_id]

    def list(self, enabled_only: bool = False) -> list[DatasetSpec]:
        """List registered datasets ordered by priority, then id."""
        items = list(self._datasets.values())
        if enabled_only:
            items = [item for item in items if item.enabled]
        return sorted(items, key=lambda spec: (spec.priority, spec.id))

    def __len__(self) -> int:
        return len(self._datasets)

    def __contains__(self, dataset_id: object) -> bool:
        return dataset_id in self._datasets
