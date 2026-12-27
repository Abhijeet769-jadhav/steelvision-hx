"""Reusable data-quality reporting engine for Phase 2.0 real and synthetic datasets."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from steelvision.data.integrity import check_split_leakage
from steelvision.data.inventory import summarize_manifest
from steelvision.data.schemas import ManifestRecord
from steelvision.utils.reproducibility import utc_now_iso


@dataclass
class ImageStats:
    """Summary statistics computed across readable images."""

    total_checked: int = 0
    unreadable_count: int = 0
    empty_file_count: int = 0
    near_constant_count: int = 0
    aspect_ratio_counts: dict[str, int] = field(default_factory=dict)
    channel_counts: dict[str, int] = field(default_factory=dict)
    brightness_mean: float | None = None
    contrast_mean: float | None = None
    file_size_bytes_min: int | None = None
    file_size_bytes_max: int | None = None
    file_size_bytes_mean: float | None = None


def evaluate_leakage_status(records: list[ManifestRecord]) -> dict[str, Any]:
    """Evaluate split leakage using explicit ``PASS / WARNING / FAIL / NOT_CHECKABLE`` outcomes."""
    splits_present = any((r.assigned_split or r.split) is not None for r in records)
    unknown_prov = sum(1 for r in records if not r.group_id)
    has_hashes = any(r.sha256 for r in records)

    if not records or not splits_present:
        return {
            "status": "NOT_CHECKABLE",
            "reason": "No records or no split assignments present.",
            "unknown_group_provenance_count": unknown_prov,
            "hashes_present": has_hashes,
            "leakage": {
                "parent_image_leakage": [],
                "group_id_leakage": [],
                "sha256_leakage": [],
            },
        }

    leakage = check_split_leakage(records)
    has_leak = any(bool(v) for v in leakage.values())
    if has_leak:
        status = "FAIL"
        reason = "Detected shared parent/group/sha256 keys across splits."
    elif unknown_prov > 0 or not has_hashes:
        status = "WARNING"
        reason = (
            "No observed leakage across available keys, but full production-domain independence "
            "cannot be guaranteed due to missing group_id or sha256 provenance."
        )
    else:
        status = "PASS"
        reason = "No parent, group, or SHA-256 leakage detected across splits."

    return {
        "status": status,
        "reason": reason,
        "unknown_group_provenance_count": unknown_prov,
        "hashes_present": has_hashes,
        "leakage": leakage,
    }


def compute_image_quality_stats(
    records: list[ManifestRecord],
    root_dir: str | Path,
    *,
    near_constant_std_threshold: float = 1.0,
) -> tuple[ImageStats, list[dict[str, Any]]]:
    """Compute per-image readability, brightness, contrast, size, and aspect-ratio stats."""
    root = Path(root_dir)
    aspect_counts: Counter[str] = Counter()
    channel_counts: Counter[str] = Counter()
    brightness_vals: list[float] = []
    contrast_vals: list[float] = []
    sizes: list[int] = []
    per_image_rows: list[dict[str, Any]] = []
    stats = ImageStats()

    for rec in records:
        full_path = root / rec.relative_image_path
        row: dict[str, Any] = {
            "sample_id": rec.sample_id,
            "relative_image_path": rec.relative_image_path,
            "readable": False,
            "file_size_bytes": None,
            "width": None,
            "height": None,
            "channels": None,
            "aspect_ratio": None,
            "mean_brightness": None,
            "std_contrast": None,
            "near_constant": False,
        }
        if not full_path.is_file():
            stats.unreadable_count += 1
            per_image_rows.append(row)
            continue

        size_bytes = full_path.stat().st_size
        row["file_size_bytes"] = size_bytes
        sizes.append(size_bytes)
        if size_bytes == 0:
            stats.empty_file_count += 1
            stats.unreadable_count += 1
            per_image_rows.append(row)
            continue

        try:
            with Image.open(full_path) as img:
                img.load()
                arr = np.asarray(img, dtype=np.float32)
                w, h = img.size
                ch = len(img.getbands())
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            stats.unreadable_count += 1
            per_image_rows.append(row)
            continue

        stats.total_checked += 1
        row["readable"] = True
        row["width"] = w
        row["height"] = h
        row["channels"] = ch
        channel_counts[str(ch)] += 1
        ar = round(w / h, 2) if h > 0 else 0.0
        row["aspect_ratio"] = ar
        aspect_counts[f"{ar:.2f}"] += 1

        mean_b = float(arr.mean())
        std_c = float(arr.std())
        row["mean_brightness"] = round(mean_b, 3)
        row["std_contrast"] = round(std_c, 3)
        brightness_vals.append(mean_b)
        contrast_vals.append(std_c)
        if std_c < near_constant_std_threshold:
            row["near_constant"] = True
            stats.near_constant_count += 1
        per_image_rows.append(row)

    stats.aspect_ratio_counts = dict(aspect_counts.most_common())
    stats.channel_counts = dict(sorted(channel_counts.items()))
    if brightness_vals:
        stats.brightness_mean = round(float(np.mean(brightness_vals)), 3)
        stats.contrast_mean = round(float(np.mean(contrast_vals)), 3)
    if sizes:
        stats.file_size_bytes_min = int(min(sizes))
        stats.file_size_bytes_max = int(max(sizes))
        stats.file_size_bytes_mean = round(float(np.mean(sizes)), 1)
    return stats, per_image_rows


def generate_quality_bundle(
    records: list[ManifestRecord],
    output_dir: str | Path,
    *,
    dataset_id: str,
    dataset_version: str,
    root_dir: str | Path | None = None,
    source_metadata: dict[str, Any] | None = None,
    compute_image_stats: bool = False,
) -> dict[str, str]:
    """Write the complete deterministic Phase 2.0 data-quality report bundle."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "visual_samples").mkdir(exist_ok=True)

    manifest_sum = summarize_manifest(records)
    leakage_eval = evaluate_leakage_status(records)

    class_counts = manifest_sum["class_name_counts"] or manifest_sum["class_id_counts"]
    imbalance_ratio: float | None = None
    if len(class_counts) >= 2:
        vals = [v for v in class_counts.values() if v > 0]
        if vals:
            imbalance_ratio = round(max(vals) / min(vals), 3)

    img_stats: ImageStats | None = None
    img_rows: list[dict[str, Any]] = []
    if compute_image_stats and root_dir is not None:
        img_stats, img_rows = compute_image_quality_stats(records, root_dir)

    # Split x class breakdown
    split_class: dict[str, Counter[str]] = defaultdict(Counter)
    split_domain: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        sp = rec.assigned_split or rec.split or "unassigned"
        split_domain[sp][rec.source_domain or "unknown"] += 1
        for cname in rec.class_names or [str(c) for c in rec.class_ids]:
            split_class[sp][cname] += 1

    # Duplicate sha256 count
    hash_counter = Counter(r.sha256 for r in records if r.sha256)
    dup_hash_groups = sum(1 for v in hash_counter.values() if v > 1)

    issues_rows: list[dict[str, str]] = []
    for rec in records:
        for w in rec.warnings:
            issues_rows.append(
                {
                    "sample_id": rec.sample_id,
                    "severity": rec.validation_status.upper(),
                    "detail": w,
                }
            )

    if (
        any(r.validation_status == "error" for r in records)
        or (img_stats is not None and img_stats.unreadable_count > 0)
        or leakage_eval["status"] == "FAIL"
    ):
        overall_status = "FAIL"
    elif not records or issues_rows or leakage_eval["status"] == "WARNING":
        overall_status = "WARNING"
    else:
        overall_status = "PASS"

    summary_payload = {
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "overall_status": overall_status,
        "generated_at": utc_now_iso(),
        "manifest_summary": manifest_sum,
        "class_imbalance_ratio": imbalance_ratio,
        "duplicate_sha256_groups": dup_hash_groups,
        "leakage_evaluation": leakage_eval,
        "image_quality": (
            {
                "total_checked": img_stats.total_checked,
                "unreadable_count": img_stats.unreadable_count,
                "empty_file_count": img_stats.empty_file_count,
                "near_constant_count": img_stats.near_constant_count,
                "brightness_mean": img_stats.brightness_mean,
                "contrast_mean": img_stats.contrast_mean,
                "aspect_ratio_counts": img_stats.aspect_ratio_counts,
                "channel_counts": img_stats.channel_counts,
                "file_size_bytes_min": img_stats.file_size_bytes_min,
                "file_size_bytes_max": img_stats.file_size_bytes_max,
                "file_size_bytes_mean": img_stats.file_size_bytes_mean,
            }
            if img_stats is not None
            else None
        ),
        "source_metadata": source_metadata or {},
    }

    summary_json = out / "summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    leakage_json = out / "leakage_report.json"
    leakage_json.write_text(json.dumps(leakage_eval, indent=2), encoding="utf-8")

    ver_meta = out / "verification_metadata.json"
    ver_meta.write_text(
        json.dumps(
            {
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
                "generated_at": utc_now_iso(),
                "total_records": len(records),
                "image_stats_computed": compute_image_stats and root_dir is not None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    class_csv = out / "class_distribution.csv"
    with class_csv.open("w", encoding="utf-8", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["class_name", "count"])
        for k, v in sorted(class_counts.items()):
            writer.writerow([k, v])

    split_csv = out / "split_distribution.csv"
    with split_csv.open("w", encoding="utf-8", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["split", "class_counts", "domain_counts"])
        for sp in sorted(set(split_class.keys()) | set(split_domain.keys())):
            writer.writerow(
                [
                    sp,
                    json.dumps(dict(sorted(split_class[sp].items()))),
                    json.dumps(dict(sorted(split_domain[sp].items()))),
                ]
            )

    issues_csv = out / "integrity_issues.csv"
    with issues_csv.open("w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=["sample_id", "severity", "detail"])
        writer.writeheader()
        writer.writerows(issues_rows)

    img_csv = out / "image_statistics.csv"
    img_fields = [
        "sample_id",
        "relative_image_path",
        "readable",
        "file_size_bytes",
        "width",
        "height",
        "channels",
        "aspect_ratio",
        "mean_brightness",
        "std_contrast",
        "near_constant",
    ]
    with img_csv.open("w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=img_fields)
        writer.writeheader()
        writer.writerows(img_rows)

    md_lines = [
        f"# Data Quality Report — `{dataset_id}` (`{dataset_version}`)",
        "",
        f"- **Overall status:** `{overall_status}`",
        f"- **Total records:** {manifest_sum['total_records']}",
        f"- **Total annotations:** {manifest_sum['total_annotations']}",
        f"- **Class imbalance ratio:** `{imbalance_ratio}`",
        f"- **Duplicate SHA-256 groups:** {dup_hash_groups}",
        f"- **Leakage status:** `{leakage_eval['status']}` — {leakage_eval['reason']}",
        f"- **Total warnings/issues:** {len(issues_rows)}",
        "",
        "## Class Distribution",
        f"`{dict(sorted(class_counts.items()))}`",
        "",
        "## Split Counts",
        f"`{manifest_sum['assigned_split_counts']}`",
    ]
    summary_md = out / "summary.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "summary_json": str(summary_json),
        "summary_md": str(summary_md),
        "image_statistics_csv": str(img_csv),
        "class_distribution_csv": str(class_csv),
        "split_distribution_csv": str(split_csv),
        "integrity_issues_csv": str(issues_csv),
        "leakage_report_json": str(leakage_json),
        "verification_metadata_json": str(ver_meta),
    }
