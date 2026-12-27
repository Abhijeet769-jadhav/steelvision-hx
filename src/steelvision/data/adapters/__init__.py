"""Unified dataset adapter dispatcher and source-specific parsers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from steelvision.data.adapters.gc10_det import build_gc10_manifest
from steelvision.data.adapters.neu_det import build_neu_det_manifest
from steelvision.data.adapters.sd_saliency import build_sd_saliency_manifest
from steelvision.data.adapters.severstal import build_severstal_manifest
from steelvision.data.schemas import ManifestRecord


def build_dataset_manifest(
    dataset_id: str,
    extracted_dir: str | Path,
    *,
    dataset_version: str = "unknown",
    license_reference: str = "unknown",
    license_status: str = "review_required",
    inspect_images: bool = False,
    compute_sha256: bool = False,
    allow_disabled: bool = False,
    **kwargs: Any,
) -> list[ManifestRecord]:
    """Build normalized ``ManifestRecord`` entries for any registered dataset."""
    key = dataset_id.strip().lower()
    if key == "severstal":
        return build_severstal_manifest(
            extracted_dir,
            dataset_version=dataset_version,
            license_reference=license_reference,
            license_status=license_status,
            inspect_images=inspect_images,
            compute_sha256=compute_sha256,
        )
    if key == "gc10_det":
        return build_gc10_manifest(
            extracted_dir,
            dataset_version=dataset_version,
            license_reference=license_reference,
            license_status=license_status,
            inspect_images=inspect_images,
            compute_sha256=compute_sha256,
        )
    if key == "neu_det":
        return build_neu_det_manifest(
            extracted_dir,
            dataset_version=dataset_version,
            license_reference=license_reference,
            license_status=license_status,
            inspect_images=inspect_images,
            compute_sha256=compute_sha256,
        )
    if key == "sd_saliency":
        return build_sd_saliency_manifest(
            extracted_dir,
            dataset_version=dataset_version,
            license_reference=license_reference,
            license_status=license_status,
            inspect_images=inspect_images,
            compute_sha256=compute_sha256,
            allow_disabled=allow_disabled,
        )
    raise ValueError(
        f"No manifest adapter implemented for dataset '{dataset_id}'. "
        "Supported: severstal, gc10_det, neu_det, sd_saliency."
    )


__all__ = [
    "build_dataset_manifest",
    "build_gc10_manifest",
    "build_neu_det_manifest",
    "build_sd_saliency_manifest",
    "build_severstal_manifest",
]
