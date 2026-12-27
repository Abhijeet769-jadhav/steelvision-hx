"""Optional SD-saliency-900 layout inspector and gated manifest builder.

IMPORTANT: SD-saliency-900 provides binary saliency maps for 3 defect categories
(inclusion, patches, scratches). Never mix its binary saliency masks directly with
multi-class semantic defect IDs from Severstal or detection datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from steelvision.data.integrity import inspect_image
from steelvision.data.schemas import ManifestRecord
from steelvision.utils.hashing import file_sha256

RASTER_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def inspect_sd_saliency_layout(extracted_dir: str | Path) -> dict[str, Any]:
    """Read-only directory inspection for a locally imported SD-saliency-900 archive."""
    root = Path(extracted_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"SD-saliency-900 directory not found: {root}")

    top_entries = sorted(p.name for p in root.iterdir())
    images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in RASTER_EXTENSIONS]
    return {
        "root_dir": str(root),
        "top_level_entries": top_entries,
        "total_raster_files": len(images),
        "status": "inspection_only_disabled_by_default",
        "license_warning": (
            "Kaggle metadata lists license as Unknown. Verify terms before research or "
            "commercial use."
        ),
    }


def build_sd_saliency_manifest(
    extracted_dir: str | Path,
    *,
    dataset_version: str = "kaggle-alex000kim",
    license_reference: str = "unknown",
    license_status: str = "unknown",
    inspect_images: bool = False,
    compute_sha256: bool = False,
    allow_disabled: bool = False,
) -> list[ManifestRecord]:
    """Build inspection-only manifest records for SD-saliency-900 when explicitly enabled."""
    if not allow_disabled:
        raise ValueError(
            "SD-saliency-900 is disabled by default because license terms are unknown and "
            "binary saliency masks differ from semantic defect annotations. "
            "Pass allow_disabled=True only for explicit inspection."
        )

    root = Path(extracted_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"SD-saliency-900 directory not found: {root}")

    all_rasters = [
        p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in RASTER_EXTENSIONS
    ]
    source_images: list[Path] = []
    mask_by_stem: dict[str, Path] = {}
    for p in all_rasters:
        lower_parts = {part.lower() for part in p.relative_to(root).parts}
        if any(
            tok in lower_parts for tok in ("ground_truth", "ground truth", "mask", "masks", "gt")
        ):
            mask_by_stem.setdefault(p.stem, p)
        else:
            source_images.append(p)

    records: list[ManifestRecord] = []
    for img_path in source_images:
        rel_img = img_path.relative_to(root).as_posix()
        mask_path = mask_by_stem.get(img_path.stem)
        rel_mask = mask_path.relative_to(root).as_posix() if mask_path else None
        warnings = ["saliency_mask_not_semantic_defect_label", "license_unknown_verify_before_use"]
        if mask_path is None:
            warnings.append("missing_saliency_mask")
        status = "warning"
        width = height = channels = None
        img_digest = file_sha256(img_path) if compute_sha256 else None
        ann_digest = file_sha256(mask_path) if (compute_sha256 and mask_path) else None
        if inspect_images:
            ok, meta = inspect_image(img_path)
            if ok:
                width, height, channels = (
                    int(meta["width"]),
                    int(meta["height"]),
                    int(meta["channels"]),
                )
            else:
                warnings.append(f"corrupted_image:{meta.get('error', 'unknown')}")
                status = "error"

        records.append(
            ManifestRecord(
                sample_id=f"sd_saliency:{img_path.stem}",
                dataset_id="sd_saliency",
                dataset_version=dataset_version,
                source_image_id=img_path.name,
                parent_image_id=img_path.stem,
                relative_image_path=rel_img,
                relative_annotation_path=rel_mask,
                width=width,
                height=height,
                channels=channels,
                file_size_bytes=img_path.stat().st_size,
                sha256=img_digest,
                annotation_sha256=ann_digest,
                annotation_type="binary_saliency_mask",
                class_ids=[0, 1] if mask_path else [],
                class_names=["background", "salient_defect"] if mask_path else [],
                annotation_count=1 if mask_path else 0,
                has_defect=None,
                group_id=None,
                augmentation_status="unknown",
                source_domain="sd_saliency_900",
                license_reference=license_reference,
                license_status=license_status,
                validation_status=status,
                warnings=warnings,
            )
        )
    return records
