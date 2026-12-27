"""YAML configuration loader with cross-platform path flavor protection and env overrides."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any

import yaml

from steelvision.utils.paths import find_repo_root, is_foreign_path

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
_VALID_FLAVORS = frozenset({"native", "posix", "windows"})


class ConfigError(ValueError):
    """Raised when configuration files are missing, unsafe, or invalid."""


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


def _check_no_traversal(raw_value: str, field_name: str) -> None:
    normalized = raw_value.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        raise ConfigError(
            f"Storage field '{field_name}' must not contain path traversal ('..'): {raw_value!r}"
        )


def _make_typed_path(value: str, base: PurePath, flavor: str) -> PurePath:
    """Construct a host-safe path preserving POSIX/Windows semantics without false resolution."""
    if flavor == "posix":
        p = PurePosixPath(value.replace("\\", "/"))
        if p.is_absolute():
            return Path(str(p)) if os.name != "nt" else p
        joined = PurePosixPath(base.as_posix()) / p
        return Path(str(joined)) if os.name != "nt" else joined

    if flavor == "windows":
        win_p = PureWindowsPath(value)
        if win_p.is_absolute() or (len(value) >= 2 and value[1] == ":"):
            return Path(str(win_p)) if os.name == "nt" else win_p
        joined_w = PureWindowsPath(str(base)) / win_p
        return Path(str(joined_w)) if os.name == "nt" else joined_w

    # native flavor
    native = Path(value)
    if native.is_absolute():
        return native
    return (Path(str(base)) / native).resolve()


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
    project_root: PurePath
    data_root: PurePath
    raw_data_root: PurePath
    extracted_data_root: PurePath
    processed_data_root: PurePath
    manifest_root: PurePath
    split_root: PurePath
    output_root: PurePath
    cache_root: PurePath
    report_root: PurePath
    runtime_work_root: PurePath | None = None
    drive_root: PurePath | None = None
    path_flavor: str = "native"
    configured_paths: dict[str, str] = field(default_factory=dict)
    minimum_free_gb: float = 2.0
    overwrite_existing: bool = False
    verify_checksums: bool = True
    safe_extraction: bool = True

    @property
    def is_host_compatible(self) -> bool:
        """Return False when this profile targets a different OS path flavor than the host."""
        return not is_foreign_path(self.raw_data_root)

    def as_dict(self) -> dict[str, str | None]:
        """Return a JSON-serializable dictionary representation of resolved paths."""
        return {
            "profile": self.profile,
            "path_flavor": self.path_flavor,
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
        """Create configured storage directories on a compatible host OS."""
        if not self.is_host_compatible:
            raise ConfigError(
                f"Refusing to create directories for profile '{self.profile}' "
                f"(path_flavor='{self.path_flavor}') on host OS '{os.name}'. "
                "Use a host-compatible profile or run on Google Colab/Linux."
            )
        targets = [
            Path(str(self.data_root)),
            Path(str(self.raw_data_root)),
            Path(str(self.extracted_data_root)),
            Path(str(self.processed_data_root)),
            Path(str(self.manifest_root)),
            Path(str(self.split_root)),
            Path(str(self.output_root)),
            Path(str(self.cache_root)),
            Path(str(self.report_root)),
        ]
        if self.runtime_work_root is not None:
            targets.append(Path(str(self.runtime_work_root)))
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


def load_storage_config(
    config_path: str | Path | None = None,
    profile: str | None = None,
    env: Mapping[str, str] | None = None,
    repo_root: str | Path | None = None,
) -> StorageConfig:
    """Load storage configuration preserving POSIX/Windows path flavors and env overrides."""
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

    flavor = str(profile_cfg.get("path_flavor", "native")).lower()
    if flavor not in _VALID_FLAVORS:
        raise ConfigError(
            f"Invalid path_flavor '{flavor}' in profile '{selected_profile}'. "
            f"Expected one of {sorted(_VALID_FLAVORS)}."
        )

    safety_cfg = data.get("safety", {}) or {}
    configured_paths: dict[str, str] = {}

    raw_project_root = environ.get(STORAGE_ENV_MAP["project_root"]) or profile_cfg.get(
        "project_root"
    )
    if not raw_project_root:
        raise ConfigError(f"Profile '{selected_profile}' is missing required field 'project_root'.")
    configured_paths["project_root"] = str(raw_project_root)
    expanded_project_root = expand_env_placeholders(str(raw_project_root), environ, "project_root")
    _check_no_traversal(expanded_project_root, "project_root")
    # Relative project_root resolves against repo root for native/host-matching profiles
    project_root = _make_typed_path(
        expanded_project_root,
        base_repo
        if (flavor == "native" or (flavor == "windows" and os.name == "nt"))
        else PurePosixPath("."),
        flavor,
    )

    resolved: dict[str, PurePath] = {}
    for field_name, env_var in STORAGE_ENV_MAP.items():
        if field_name == "project_root":
            continue
        raw_value = environ.get(env_var) or profile_cfg.get(field_name)
        if not raw_value:
            raise ConfigError(
                f"Profile '{selected_profile}' is missing required storage field '{field_name}' "
                f"(and environment variable {env_var} is unset)."
            )
        configured_paths[field_name] = str(raw_value)
        expanded = expand_env_placeholders(str(raw_value), environ, field_name)
        _check_no_traversal(expanded, field_name)
        resolved[field_name] = _make_typed_path(expanded, project_root, flavor)

    runtime_work = profile_cfg.get("runtime_work_root")
    drive_root = profile_cfg.get("drive_root")
    runtime_work_path: PurePath | None = None
    drive_root_path: PurePath | None = None
    if runtime_work:
        configured_paths["runtime_work_root"] = str(runtime_work)
        exp_rw = expand_env_placeholders(str(runtime_work), environ, "runtime_work_root")
        _check_no_traversal(exp_rw, "runtime_work_root")
        runtime_work_path = _make_typed_path(exp_rw, project_root, flavor)
    if drive_root:
        configured_paths["drive_root"] = str(drive_root)
        exp_dr = expand_env_placeholders(str(drive_root), environ, "drive_root")
        _check_no_traversal(exp_dr, "drive_root")
        drive_root_path = _make_typed_path(exp_dr, project_root, flavor)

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
        runtime_work_root=runtime_work_path,
        drive_root=drive_root_path,
        path_flavor=flavor,
        configured_paths=configured_paths,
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
