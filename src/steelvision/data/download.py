"""Dataset acquisition orchestration (explicit, credential-safe, cross-platform, restartable)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path, PurePath

from steelvision.data.extract import safe_extract
from steelvision.data.registry import DatasetSpec
from steelvision.utils.hashing import file_sha256
from steelvision.utils.logging import get_logger
from steelvision.utils.paths import dataset_subdir, ensure_dir, is_foreign_path
from steelvision.utils.reproducibility import utc_now_iso

logger = get_logger(__name__)


class AcquisitionStatus(str, Enum):
    """Explicit lifecycle statuses for dataset acquisition and verification."""

    NOT_CONFIGURED = "NOT_CONFIGURED"
    BLOCKED_CREDENTIALS = "BLOCKED_CREDENTIALS"
    BLOCKED_LICENSE_ACCEPTANCE = "BLOCKED_LICENSE_ACCEPTANCE"
    BLOCKED_STORAGE = "BLOCKED_STORAGE"
    AVAILABLE_ARCHIVE = "AVAILABLE_ARCHIVE"
    DOWNLOADED = "DOWNLOADED"
    EXTRACTED = "EXTRACTED"
    INVENTORIED = "INVENTORIED"
    VERIFIED = "VERIFIED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"


class AcquisitionError(RuntimeError):
    """Raised when dataset acquisition cannot proceed safely."""


class MissingCredentialsError(AcquisitionError):
    """Raised when required authentication credentials are not configured."""


@dataclass(frozen=True)
class AcquisitionReport:
    """Record of an acquisition or local-import attempt (never stores secrets)."""

    dataset_id: str
    dataset_version: str
    status: str  # imported | downloaded | skipped_existing | dry_run | failed
    source_method: str
    raw_dir: str
    extracted_dir: str
    archive_path: str | None = None
    archive_size_bytes: int | None = None
    archive_sha256: str | None = None
    extracted_files: int | None = None
    acquisition_status: str = AcquisitionStatus.NOT_CONFIGURED.value
    notes: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def check_disk_space(
    path: str | PurePath,
    required_gb: float | None,
) -> tuple[bool | None, float | None]:
    """Check free disk space (GB) on host-compatible paths only.

    Returns ``(None, None)`` for foreign-OS paths (e.g., POSIX Colab paths inspected on Windows)
    so dry-runs never report misleading local drive capacity.
    """
    if isinstance(path, PurePath) and is_foreign_path(path):
        return None, None
    probe = Path(str(path)).resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024**3)
    if required_gb is None:
        return True, free_gb
    return free_gb >= required_gb, free_gb


def has_kaggle_credentials() -> bool:
    """Return True if Kaggle env vars or ``kaggle.json`` exist (never reads or prints secrets)."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return (config_dir / "kaggle.json").is_file()


def has_roboflow_credentials() -> bool:
    """Return True if ``ROBOFLOW_API_KEY`` is present (never prints its value)."""
    return bool(os.environ.get("ROBOFLOW_API_KEY"))


def _write_receipt(raw_dir: Path, report: AcquisitionReport) -> None:
    receipt_path = raw_dir / "acquisition_receipt.json"
    receipt_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


def import_local_archive(
    spec: DatasetSpec,
    archive_path: str | Path,
    raw_root: str | PurePath,
    extracted_root: str | PurePath,
    *,
    extract: bool = True,
    force: bool = False,
) -> AcquisitionReport:
    """Register/copy a user-provided local archive without modifying the source archive."""
    if isinstance(raw_root, PurePath) and is_foreign_path(raw_root):
        raise AcquisitionError(
            f"Cannot write to foreign-OS raw_root '{raw_root}' on host OS '{os.name}'."
        )
    if isinstance(extracted_root, PurePath) and is_foreign_path(extracted_root):
        raise AcquisitionError(
            f"Cannot write to foreign-OS extracted_root '{extracted_root}' on host OS '{os.name}'."
        )

    src_archive = Path(archive_path).resolve()
    if not src_archive.is_file():
        raise FileNotFoundError(f"Local archive not found: {src_archive}")

    raw_dir = ensure_dir(Path(str(dataset_subdir(raw_root, spec.id, spec.version))))
    extracted_dir = Path(str(dataset_subdir(extracted_root, spec.id, spec.version)))
    dest_archive = raw_dir / src_archive.name

    if src_archive != dest_archive.resolve() and (not dest_archive.exists() or force):
        logger.info("Copying local archive %s -> %s", src_archive.name, dest_archive)
        shutil.copy2(src_archive, dest_archive)
    else:
        dest_archive = src_archive if src_archive == dest_archive.resolve() else dest_archive

    size_bytes = dest_archive.stat().st_size
    digest = file_sha256(dest_archive)
    extracted_files: int | None = None
    acq_status = AcquisitionStatus.AVAILABLE_ARCHIVE

    if extract:
        extraction = safe_extract(dest_archive, extracted_dir, force=force)
        extracted_files = extraction.extracted_files
        acq_status = AcquisitionStatus.EXTRACTED

    report = AcquisitionReport(
        dataset_id=spec.id,
        dataset_version=spec.version,
        status="imported",
        source_method="local_archive",
        raw_dir=str(raw_dir),
        extracted_dir=str(extracted_dir),
        archive_path=str(dest_archive),
        archive_size_bytes=size_bytes,
        archive_sha256=digest,
        extracted_files=extracted_files,
        acquisition_status=acq_status.value,
        notes="Imported from user-provided local archive.",
        timestamp=utc_now_iso(),
    )
    _write_receipt(raw_dir, report)
    return report


def _download_kaggle(spec: DatasetSpec, raw_dir: Path) -> Path:
    if not has_kaggle_credentials():
        raise MissingCredentialsError(
            "Kaggle credentials are not configured. Set KAGGLE_USERNAME and KAGGLE_KEY "
            "via environment variables or Google Colab Secrets, or place kaggle.json in "
            "~/.kaggle/ (chmod 600). Never commit credentials to Git."
        )
    if importlib.util.find_spec("kaggle") is None and shutil.which("kaggle") is None:
        raise AcquisitionError(
            "The 'kaggle' CLI is not installed. Install optional data dependencies with: "
            "python -m pip install -e '.[data]'"
        )

    kaggle_cmd = shutil.which("kaggle")
    if kaggle_cmd is None:
        raise AcquisitionError("Could not locate 'kaggle' executable on PATH.")

    if spec.access_method == "kaggle_competition":
        slug = spec.raw.get("competition_slug")
        if not slug:
            raise AcquisitionError(f"Dataset '{spec.id}' is missing 'competition_slug' in YAML.")
        cmd = [kaggle_cmd, "competitions", "download", "-c", str(slug), "-p", str(raw_dir)]
        hint = (
            f"Ensure you have accepted the competition rules at {spec.source_url} "
            "before downloading."
        )
    elif spec.access_method == "kaggle_dataset":
        slug = spec.raw.get("dataset_slug")
        if not slug:
            raise AcquisitionError(f"Dataset '{spec.id}' is missing 'dataset_slug' in YAML.")
        cmd = [kaggle_cmd, "datasets", "download", "-d", str(slug), "-p", str(raw_dir)]
        hint = f"Verify dataset availability at {spec.source_url}."
    else:
        raise AcquisitionError(f"Unsupported Kaggle access_method: {spec.access_method}")

    logger.info("Running Kaggle download for dataset '%s' into %s", spec.id, raw_dir)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AcquisitionError(
            f"Kaggle download failed for '{spec.id}' (exit {proc.returncode}). {hint}\n"
            f"stderr: {proc.stderr.strip()}"
        )

    zips = sorted(raw_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise AcquisitionError(
            f"Kaggle command succeeded but no .zip archive was found in {raw_dir}"
        )
    return zips[0]


def _download_roboflow(spec: DatasetSpec, extracted_dir: Path) -> None:
    if not has_roboflow_credentials():
        raise MissingCredentialsError(
            "ROBOFLOW_API_KEY is not set. Supply it via environment variables or Google Colab "
            "Secrets before downloading from Roboflow."
        )
    if importlib.util.find_spec("roboflow") is None:
        raise AcquisitionError(
            "The 'roboflow' package is not installed. Install with: "
            "python -m pip install -e '.[data]'"
        )

    workspace = spec.raw.get("roboflow_workspace")
    project_name = spec.raw.get("roboflow_project")
    version_num = spec.raw.get("roboflow_version")
    export_format = str(spec.raw.get("preferred_export_format", "coco"))
    if not (workspace and project_name and version_num is not None):
        raise AcquisitionError(
            f"Dataset '{spec.id}' is missing roboflow_workspace/project/version in YAML."
        )

    from roboflow import Roboflow

    api_key = os.environ["ROBOFLOW_API_KEY"]
    rf = Roboflow(api_key=api_key)
    version = rf.workspace(str(workspace)).project(str(project_name)).version(int(version_num))
    ensure_dir(extracted_dir)
    logger.info(
        "Downloading Roboflow %s/%s v%s (%s) into %s",
        workspace,
        project_name,
        version_num,
        export_format,
        extracted_dir,
    )
    version.download(export_format, location=str(extracted_dir))


def acquire_dataset(
    spec: DatasetSpec,
    raw_root: str | PurePath,
    extracted_root: str | PurePath,
    *,
    local_archive: str | Path | None = None,
    extract: bool = True,
    force: bool = False,
    allow_disabled: bool = False,
    dry_run: bool = False,
    safety_margin_gb: float = 0.0,
) -> AcquisitionReport:
    """Acquire a registered dataset via local archive, Kaggle CLI, or Roboflow API."""
    raw_dir = dataset_subdir(raw_root, spec.id, spec.version)
    extracted_dir = dataset_subdir(extracted_root, spec.id, spec.version)
    required_gb = (
        (spec.estimated_download_gb or 0.0)
        + ((spec.estimated_extracted_gb or 0.0) if extract else 0.0)
        + max(0.0, safety_margin_gb)
    )
    enough, free_gb = check_disk_space(raw_dir, required_gb if required_gb > 0 else None)

    if dry_run:
        method = "local_archive" if local_archive is not None else spec.access_method
        creds_ok = (
            True
            if local_archive is not None or not spec.requires_authentication
            else (
                has_kaggle_credentials()
                if spec.access_method in {"kaggle_competition", "kaggle_dataset"}
                else has_roboflow_credentials()
            )
        )
        if not spec.enabled and not allow_disabled:
            acq_status = AcquisitionStatus.BLOCKED_LICENSE_ACCEPTANCE
        elif local_archive is not None and Path(local_archive).is_file():
            acq_status = AcquisitionStatus.AVAILABLE_ARCHIVE
        elif enough is False:
            acq_status = AcquisitionStatus.BLOCKED_STORAGE
        elif not creds_ok:
            acq_status = AcquisitionStatus.BLOCKED_CREDENTIALS
        else:
            acq_status = AcquisitionStatus.NOT_CONFIGURED

        free_str = f"{free_gb:.2f}" if free_gb is not None else "foreign_os_not_probed"
        disk_str = str(enough) if enough is not None else "not_checked_foreign_os"
        notes = (
            f"DRY RUN: free_gb={free_str}, required_gb={required_gb:.2f}, "
            f"disk_ok={disk_str}, credentials_present={creds_ok}, source={spec.source_url}"
        )
        return AcquisitionReport(
            dataset_id=spec.id,
            dataset_version=spec.version,
            status="dry_run",
            source_method=method,
            raw_dir=str(raw_dir),
            extracted_dir=str(extracted_dir),
            archive_path=str(local_archive) if local_archive is not None else None,
            acquisition_status=acq_status.value,
            notes=notes,
            timestamp=utc_now_iso(),
        )

    if not spec.enabled and not allow_disabled:
        raise AcquisitionError(
            f"Dataset '{spec.id}' is disabled by default in configs/datasets/{spec.id}.yaml. "
            "Review its license and notes, then pass --allow-disabled only if authorized."
        )

    if local_archive is not None:
        return import_local_archive(
            spec,
            local_archive,
            raw_root,
            extracted_root,
            extract=extract,
            force=force,
        )

    if is_foreign_path(raw_dir) or is_foreign_path(extracted_dir):
        raise AcquisitionError(
            f"Cannot execute live acquisition to foreign-OS path '{raw_dir}' on host OS '{os.name}'."
        )

    raw_host_dir = ensure_dir(Path(str(raw_dir)))
    ext_host_dir = Path(str(extracted_dir))
    if required_gb > 0 and enough is False:
        raise AcquisitionError(
            f"Insufficient disk space at {raw_host_dir}: {free_gb:.2f} GB free, "
            f"estimated {required_gb:.2f} GB required (including safety margin)."
        )

    if spec.access_method in {"kaggle_competition", "kaggle_dataset"}:
        existing_zips = sorted(raw_host_dir.glob("*.zip"))
        if existing_zips and not force:
            archive = existing_zips[0]
            status = "skipped_existing"
            acq_status = AcquisitionStatus.AVAILABLE_ARCHIVE
            logger.info("Reusing existing archive %s (pass --force to re-download)", archive)
        else:
            archive = _download_kaggle(spec, raw_host_dir)
            status = "downloaded"
            acq_status = AcquisitionStatus.DOWNLOADED

        extracted_files: int | None = None
        if extract:
            extracted_files = safe_extract(archive, ext_host_dir, force=force).extracted_files
            acq_status = AcquisitionStatus.EXTRACTED

        report = AcquisitionReport(
            dataset_id=spec.id,
            dataset_version=spec.version,
            status=status,
            source_method=spec.access_method,
            raw_dir=str(raw_host_dir),
            extracted_dir=str(ext_host_dir),
            archive_path=str(archive),
            archive_size_bytes=archive.stat().st_size,
            archive_sha256=file_sha256(archive),
            extracted_files=extracted_files,
            acquisition_status=acq_status.value,
            notes=f"Official source: {spec.source_url}",
            timestamp=utc_now_iso(),
        )
        _write_receipt(raw_host_dir, report)
        return report

    if spec.access_method == "roboflow":
        if ext_host_dir.is_dir() and any(ext_host_dir.iterdir()) and not force:
            status = "skipped_existing"
            acq_status = AcquisitionStatus.EXTRACTED
            logger.info("Reusing existing Roboflow directory %s", ext_host_dir)
        else:
            _download_roboflow(spec, ext_host_dir)
            status = "downloaded"
            acq_status = AcquisitionStatus.EXTRACTED
        report = AcquisitionReport(
            dataset_id=spec.id,
            dataset_version=spec.version,
            status=status,
            source_method="roboflow",
            raw_dir=str(raw_host_dir),
            extracted_dir=str(ext_host_dir),
            acquisition_status=acq_status.value,
            notes=(
                "Downloaded via Roboflow API. Verify class completeness, resizing, and "
                "pre-augmentation status before splitting."
            ),
            timestamp=utc_now_iso(),
        )
        _write_receipt(raw_host_dir, report)
        return report

    raise AcquisitionError(
        f"Dataset '{spec.id}' uses access_method='{spec.access_method}', which requires "
        f"manual download from {spec.source_url} (or a verified mirror) and import via "
        f"--local-archive <path-to-archive>."
    )
