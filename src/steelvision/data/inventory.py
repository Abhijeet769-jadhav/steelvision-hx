"""Dataset inventory scanning and atomic versioned manifest serialization."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from steelvision.data.integrity import inspect_image
from steelvision.data.schemas import (
    MANIFEST_SCHEMA_VERSION,
    ManifestRecord,
    validate_manifest_collection,
)
from steelvision.utils.hashing import file_sha256
from steelvision.utils.reproducibility import utc_now_iso


def _atomic_write_text(target: Path, content: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write text content via a same-directory temp file and ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as handle:
            handle.write(content)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def scan_directory_inventory(
    root_dir: str | Path,
    image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
    *,
    dataset_id: str = "unknown",
    dataset_version: str = "unknown",
    compute_sha256: bool = False,
    inspect_dimensions: bool = False,
) -> dict[str, Any]:
    """Scan a directory read-only and summarize file counts, extensions, and optional image info."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root}")

    ext_set = {e.lower() for e in image_extensions}
    extension_counts: Counter[str] = Counter()
    total_files = 0
    total_bytes = 0
    image_files: list[Path] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        total_files += 1
        total_bytes += path.stat().st_size
        ext = path.suffix.lower() or "<no_ext>"
        extension_counts[ext] += 1
        if ext in ext_set:
            image_files.append(path)

    dim_counts: Counter[str] = Counter()
    corrupted: list[str] = []
    hashes_seen: Counter[str] = Counter()
    if inspect_dimensions or compute_sha256:
        for img_path in image_files:
            rel = str(img_path.relative_to(root).as_posix())
            if inspect_dimensions:
                ok, meta = inspect_image(img_path)
                if not ok:
                    corrupted.append(rel)
                else:
                    dim_counts[f"{meta['width']}x{meta['height']}"] += 1
            if compute_sha256:
                hashes_seen[file_sha256(img_path)] += 1

    duplicate_hash_groups = sum(1 for c in hashes_seen.values() if c > 1)

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "root_dir": str(root),
        "generated_at": utc_now_iso(),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_images": len(image_files),
        "extension_counts": dict(sorted(extension_counts.items())),
        "dimension_counts": dict(dim_counts.most_common()) if inspect_dimensions else {},
        "corrupted_images": corrupted,
        "duplicate_hash_groups": duplicate_hash_groups if compute_sha256 else None,
    }


def save_manifest_jsonl(
    records: list[ManifestRecord],
    output_path: str | Path,
    *,
    validate: bool = False,
    sort_records: bool = True,
) -> Path:
    """Atomically write deterministically ordered ``ManifestRecord`` items as JSONL."""
    ordered = sorted(records, key=lambda r: r.sample_id) if sort_records else records
    if validate:
        issues = validate_manifest_collection(ordered)
        if issues:
            raise ValueError(f"Manifest validation failed ({len(issues)} issues): {issues[:5]}")
    lines = [json.dumps(record.to_dict(), ensure_ascii=False) + "\n" for record in ordered]
    return _atomic_write_text(Path(output_path), "".join(lines))


def compute_manifest_sha256(manifest_path: str | Path) -> str:
    """Return the streaming SHA-256 hex digest of a saved manifest file."""
    return file_sha256(manifest_path)


def load_manifest_jsonl(
    manifest_path: str | Path, *, validate: bool = False
) -> list[ManifestRecord]:
    """Load ``ManifestRecord`` items from a JSONL manifest file (backward-compatible)."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    records: list[ManifestRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            try:
                records.append(ManifestRecord(**payload))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid manifest record at line {line_num} of {path}: {exc}"
                ) from exc
    if validate:
        issues = validate_manifest_collection(records)
        if issues:
            raise ValueError(
                f"Loaded manifest failed validation ({len(issues)} issues): {issues[:5]}"
            )
    return records


def save_manifest_csv(records: list[ManifestRecord], output_path: str | Path) -> Path:
    """Atomically write a tabular CSV summary of ``ManifestRecord`` items."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(ManifestRecord.__dataclass_fields__.keys())
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                row = record.to_dict()
                row["class_ids"] = json.dumps(row["class_ids"])
                row["class_names"] = json.dumps(row["class_names"])
                row["warnings"] = json.dumps(row["warnings"])
                writer.writerow(row)
        os.replace(tmp_path, out)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out


def summarize_manifest(records: list[ManifestRecord]) -> dict[str, Any]:
    """Compute a concise summary dictionary from a list of ``ManifestRecord`` items."""
    class_id_counts: Counter[str] = Counter()
    class_name_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    official_split_counts: Counter[str] = Counter()
    annotation_type_counts: Counter[str] = Counter()
    dimension_counts: Counter[str] = Counter()
    validation_status_counts: Counter[str] = Counter()
    warning_count = 0
    total_annotations = 0
    defective_count = 0
    normal_count = 0
    unknown_label_count = 0
    dataset_ids: Counter[str] = Counter()
    license_statuses: Counter[str] = Counter()

    for rec in records:
        dataset_ids[rec.dataset_id] += 1
        license_statuses[rec.license_status] += 1
        validation_status_counts[rec.validation_status] += 1
        warning_count += len(rec.warnings)
        total_annotations += rec.annotation_count
        if rec.annotation_type:
            annotation_type_counts[rec.annotation_type] += 1
        if rec.width and rec.height:
            dimension_counts[f"{rec.width}x{rec.height}"] += 1
        split_counts[rec.assigned_split or rec.split or "unassigned"] += 1
        if rec.official_split:
            official_split_counts[rec.official_split] += 1
        if rec.has_defect is True:
            defective_count += 1
        elif rec.has_defect is False:
            normal_count += 1
        else:
            unknown_label_count += 1
        for cid in rec.class_ids:
            class_id_counts[str(cid)] += 1
        for cname in rec.class_names:
            class_name_counts[cname] += 1

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "total_records": len(records),
        "dataset_ids": dict(sorted(dataset_ids.items())),
        "license_statuses": dict(sorted(license_statuses.items())),
        "annotation_types": dict(sorted(annotation_type_counts.items())),
        "total_annotations": total_annotations,
        "defective_images": defective_count,
        "normal_images": normal_count,
        "unknown_label_images": unknown_label_count,
        "class_id_counts": dict(sorted(class_id_counts.items())),
        "class_name_counts": dict(sorted(class_name_counts.items())),
        "dimension_counts": dict(dimension_counts.most_common()),
        "official_split_counts": dict(sorted(official_split_counts.items())),
        "assigned_split_counts": dict(sorted(split_counts.items())),
        "validation_status_counts": dict(sorted(validation_status_counts.items())),
        "total_warnings": warning_count,
        "generated_at": utc_now_iso(),
    }
