"""YAML configuration loader with safe environment variable overrides."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from steelvision.utils.paths import find_repo_root

STORAGE_ENV_MAP: dict[str, str] = {
    "project_root": "PROJECT_ROOT",
    "data_root": "DATA_ROOT",
    "raw_data_root": "RAW_DATA_ROOT",
    "extracted_data_root": "EXTRACTED_DATA_ROOT",
    "processed_data_root": "PROCESSED_DATA_ROOT",
    "manifest_root": "MANIFEST_ROOT",
    "split_root": "SPLIT_ROOT",
    "output_root": "OUTPUT_ROOT",
    "cache_root": "CACHE_ROOT",
    "report_root": "REPORT_ROOT",
}

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Raised when configuration files are missing or invalid."""


def expand_env_placeholders(value: str, environ: Mapping[str, str], field_name: str) -> str:
    """Safely expand ``${VAR}`` placeholders, raising ``ConfigError`` if unset."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        resolved = environ.get(var_name)
        if not resolved:
            raise ConfigError(
                f"Storage field '{field_name}' requires environment variable '{var_name}', "
                "which is not set."
            )
        return resolved

    return _ENV_PLACEHOLDER_RE.sub(_replace, value)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and verify its root node is a mapping."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(
            f"Expected a YAML mapping at root of {cfg_path}, got {type(raw).__name__}."
        )
    return raw


@dataclass(frozen=True)
class StorageConfig:
    """Resolved storage paths and safety defaults for a runtime profile."""

    profile: str
    project_root: Path
    data_root: Path
    raw_data_root: Path
    extracted_data_root: Path
    processed_data_root: Path
    manifest_root: Path
    split_root: Path
    output_root: Path
    cache_root: Path
    report_root: Path
    runtime_work_root: Path | None = None
    drive_root: Path | None = None
    minimum_free_gb: float = 2.0
    overwrite_existing: bool = False
    verify_checksums: bool = True
    safe_extraction: bool = True

    def as_dict(self) -> dict[str, str | None]:
        """Return a JSON-serializable dictionary representation of resolved paths."""
        return {
            "profile": self.profile,
            "project_root": str(self.project_root),
            "data_root": str(self.data_root),
            "raw_data_root": str(self.raw_data_root),
            "extracted_data_root": str(self.extracted_data_root),
            "processed_data_root": str(self.processed_data_root),
            "manifest_root": str(self.manifest_root),
            "split_root": str(self.split_root),
            "output_root": str(self.output_root),
            "cache_root": str(self.cache_root),
            "report_root": str(self.report_root),
            "runtime_work_root": str(self.runtime_work_root) if self.runtime_work_root else None,
            "drive_root": str(self.drive_root) if self.drive_root else None,
        }

    def ensure_directories(self) -> list[Path]:
        """Create configured storage directories if missing and return created/existing paths."""
        targets = [
            self.data_root,
            self.raw_data_root,
            self.extracted_data_root,
            self.processed_data_root,
            self.manifest_root,
            self.split_root,
            self.output_root,
            self.cache_root,
            self.report_root,
        ]
        if self.runtime_work_root is not None:
            targets.append(self.runtime_work_root)
        for target in targets:
            target.mkdir(parents=True, exist_ok=True)
        return targets


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level project configuration."""

    name: str
    phase: int
    seed: int
    schema_version: str
    profile: str
    device: str
    log_level: str
    log_format: str
    supported_image_extensions: tuple[str, ...]
    preprocessing: dict[str, Any] = field(default_factory=dict)
    splitting: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)


def _resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base / path).resolve()


def load_storage_config(
    config_path: str | Path | None = None,
    profile: str | None = None,
    env: Mapping[str, str] | None = None,
    repo_root: str | Path | None = None,
) -> StorageConfig:
    """Load storage configuration for the chosen profile with env var overrides."""
    environ: Mapping[str, str] = os.environ if env is None else env
    base_repo = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    cfg_file = (
        Path(config_path) if config_path is not None else base_repo / "configs" / "storage.yaml"
    )
    data = load_yaml(cfg_file)

    profiles = data.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ConfigError(f"Missing or empty 'profiles' section in {cfg_file}")

    selected_profile = profile or environ.get("STEELVISION_PROFILE") or data.get("active_profile")
    if not selected_profile or selected_profile not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise ConfigError(
            f"Unknown storage profile '{selected_profile}'. Available profiles: {available}"
        )

    profile_cfg = profiles[selected_profile]
    if not isinstance(profile_cfg, dict):
        raise ConfigError(f"Profile '{selected_profile}' must be a mapping in {cfg_file}")

    safety_cfg = data.get("safety", {}) or {}

    raw_project_root = environ.get(STORAGE_ENV_MAP["project_root"]) or profile_cfg.get(
        "project_root"
    )
    if not raw_project_root:
        raise ConfigError(f"Profile '{selected_profile}' is missing required field 'project_root'.")
    project_root = _resolve_path(
        expand_env_placeholders(str(raw_project_root), environ, "project_root"), base_repo
    )

    resolved: dict[str, Path] = {}
    for field_name, env_var in STORAGE_ENV_MAP.items():
        if field_name == "project_root":
            continue
        raw_value = environ.get(env_var) or profile_cfg.get(field_name)
        if not raw_value:
            raise ConfigError(
                f"Profile '{selected_profile}' is missing required storage field '{field_name}' "
                f"(and environment variable {env_var} is unset)."
            )
        expanded = expand_env_placeholders(str(raw_value), environ, field_name)
        resolved[field_name] = _resolve_path(expanded, project_root)

    runtime_work = profile_cfg.get("runtime_work_root")
    drive_root = profile_cfg.get("drive_root")

    return StorageConfig(
        profile=str(selected_profile),
        project_root=project_root,
        data_root=resolved["data_root"],
        raw_data_root=resolved["raw_data_root"],
        extracted_data_root=resolved["extracted_data_root"],
        processed_data_root=resolved["processed_data_root"],
        manifest_root=resolved["manifest_root"],
        split_root=resolved["split_root"],
        output_root=resolved["output_root"],
        cache_root=resolved["cache_root"],
        report_root=resolved["report_root"],
        runtime_work_root=(
            _resolve_path(
                expand_env_placeholders(str(runtime_work), environ, "runtime_work_root"),
                project_root,
            )
            if runtime_work
            else None
        ),
        drive_root=(
            _resolve_path(
                expand_env_placeholders(str(drive_root), environ, "drive_root"), project_root
            )
            if drive_root
            else None
        ),
        minimum_free_gb=float(safety_cfg.get("minimum_free_gb", 2.0)),
        overwrite_existing=bool(safety_cfg.get("overwrite_existing", False)),
        verify_checksums=bool(safety_cfg.get("verify_checksums", True)),
        safe_extraction=bool(safety_cfg.get("safe_extraction", True)),
    )


def load_project_config(
    config_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    repo_root: str | Path | None = None,
) -> ProjectConfig:
    """Load top-level project configuration with environment variable overrides."""
    environ: Mapping[str, str] = os.environ if env is None else env
    base_repo = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    cfg_file = (
        Path(config_path) if config_path is not None else base_repo / "configs" / "project.yaml"
    )
    data = load_yaml(cfg_file)

    project = data.get("project")
    if not isinstance(project, dict):
        raise ConfigError(f"Missing 'project' mapping in {cfg_file}")

    for required in ("name", "seed", "schema_version"):
        if required not in project:
            raise ConfigError(f"Missing required key 'project.{required}' in {cfg_file}")

    runtime = data.get("runtime", {}) or {}
    logging_cfg = data.get("logging", {}) or {}
    verification = data.get("verification", {}) or {}
    raw_exts = verification.get(
        "supported_image_extensions", [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
    )
    exts = tuple(str(ext).lower() for ext in raw_exts)

    profile = environ.get("STEELVISION_PROFILE") or str(runtime.get("profile", "local"))
    log_level = (
        environ.get("STEELVISION_LOG_LEVEL") or str(logging_cfg.get("level", "INFO"))
    ).upper()
    log_format = str(
        logging_cfg.get("format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )

    return ProjectConfig(
        name=str(project["name"]),
        phase=int(project.get("phase", 1)),
        seed=int(project["seed"]),
        schema_version=str(project["schema_version"]),
        profile=profile,
        device=str(runtime.get("device", "auto")),
        log_level=log_level,
        log_format=log_format,
        supported_image_extensions=exts,
        preprocessing=dict(data.get("preprocessing", {}) or {}),
        splitting=dict(data.get("splitting", {}) or {}),
        verification=dict(verification),
    )
