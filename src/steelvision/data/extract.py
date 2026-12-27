"""Safe, idempotent archive extraction with traversal and symlink protection."""

from __future__ import annotations

import json
import shutil
import stat
import tarfile
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from steelvision.utils.hashing import file_sha256
from steelvision.utils.logging import get_logger
from steelvision.utils.paths import ensure_dir, is_within_directory
from steelvision.utils.reproducibility import utc_now_iso

logger = get_logger(__name__)

MARKER_FILENAME = ".extraction_complete.json"


class UnsafeArchiveError(ValueError):
    """Raised when an archive contains unsafe paths, symlinks, or device entries."""


@dataclass(frozen=True)
class ExtractionResult:
    """Summary of a safe archive extraction operation."""

    archive_path: str
    destination: str
    archive_sha256: str
    extracted_files: int
    skipped_already_extracted: bool
    marker_path: str
    completed_at: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_member_name(name: str, dest: Path) -> Path:
    """Validate an archive entry name and return its safe resolved destination path."""
    if "\x00" in name:
        raise UnsafeArchiveError(f"Archive entry contains null byte: {name!r}")

    normalized = name.replace("\\", "/")
    posix = PurePosixPath(normalized)

    if posix.is_absolute() or (len(normalized) >= 2 and normalized[1] == ":"):
        raise UnsafeArchiveError(f"Archive entry uses an absolute path: {name!r}")
    if ".." in posix.parts:
        raise UnsafeArchiveError(f"Archive entry attempts directory traversal: {name!r}")

    target = (dest / Path(*posix.parts)).resolve()
    if not is_within_directory(target, dest):
        raise UnsafeArchiveError(f"Archive entry escapes destination directory: {name!r}")
    return target


def _extract_zip_safely(archive_path: Path, staging_dir: Path) -> int:
    count = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise UnsafeArchiveError(
                    f"ZIP archive contains symbolic link entry: {info.filename!r}"
                )
            target = _validate_member_name(info.filename, staging_dir)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def _extract_tar_safely(archive_path: Path, staging_dir: Path) -> int:
    count = 0
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise UnsafeArchiveError(f"TAR archive contains link entry: {member.name!r}")
            if not (member.isfile() or member.isdir()):
                raise UnsafeArchiveError(
                    f"TAR archive contains unsupported entry type: {member.name!r}"
                )
            target = _validate_member_name(member.name, staging_dir)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def _move_tree(staging_dir: Path, destination: Path) -> None:
    """Move validated extracted files from staging directory into destination."""
    for item in staging_dir.rglob("*"):
        rel = item.relative_to(staging_dir)
        target = destination / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(item), str(target))


def safe_extract(
    archive_path: str | Path,
    destination: str | Path,
    *,
    force: bool = False,
) -> ExtractionResult:
    """Safely extract a ZIP or TAR archive into ``destination`` without deleting the archive.

    Validates every entry inside a temporary staging directory before moving files into
    ``destination`` and writes a completion marker file (``.extraction_complete.json``).
    """
    archive = Path(archive_path).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Archive not found: {archive}")

    dest = ensure_dir(Path(destination).resolve())
    marker_path = dest / MARKER_FILENAME
    digest = file_sha256(archive)

    if marker_path.is_file() and not force:
        try:
            existing = json.loads(marker_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        if existing.get("archive_sha256") == digest:
            logger.info("Skipping extraction; archive already extracted cleanly into %s", dest)
            return ExtractionResult(
                archive_path=str(archive),
                destination=str(dest),
                archive_sha256=digest,
                extracted_files=int(existing.get("extracted_files", 0)),
                skipped_already_extracted=True,
                marker_path=str(marker_path),
                completed_at=str(existing.get("completed_at", "")),
            )

    if marker_path.is_file() and force:
        marker_path.unlink()

    lower_name = archive.name.lower()
    is_zip = lower_name.endswith(".zip")
    is_tar = lower_name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz"))
    if not (is_zip or is_tar):
        raise ValueError(
            f"Unsupported archive format for {archive.name}. Expected ZIP or TAR variant."
        )

    logger.info("Extracting %s safely into %s", archive.name, dest)
    with tempfile.TemporaryDirectory(prefix="steelvision_extract_", dir=str(dest.parent)) as tmp:
        staging_dir = Path(tmp) / "payload"
        staging_dir.mkdir(parents=True, exist_ok=True)
        if is_zip:
            extracted_count = _extract_zip_safely(archive, staging_dir)
        else:
            extracted_count = _extract_tar_safely(archive, staging_dir)
        _move_tree(staging_dir, dest)

    completed_at = utc_now_iso()
    payload = {
        "archive_name": archive.name,
        "archive_sha256": digest,
        "archive_size_bytes": archive.stat().st_size,
        "extracted_files": extracted_count,
        "completed_at": completed_at,
    }
    marker_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Extracted %d files from %s", extracted_count, archive.name)

    return ExtractionResult(
        archive_path=str(archive),
        destination=str(dest),
        archive_sha256=digest,
        extracted_files=extracted_count,
        skipped_already_extracted=False,
        marker_path=str(marker_path),
        completed_at=completed_at,
    )
