# Data Pipeline & Manifest Schema

## Pipeline Stages (Phase 1)

1. **Registry lookup** (`configs/datasets/*.yaml` via `DatasetRegistry`)
2. **Acquisition** (`scripts/download_dataset.py` or `01_dataset_acquisition.ipynb`) — records `acquisition_receipt.json` with SHA-256 and byte size.
3. **Safe extraction** (`safe_extract`) — extracts in a staging directory, blocks traversal/absolute paths/symlinks, writes `.extraction_complete.json`, preserves original archive.
4. **Manifest generation** (`ManifestRecord` schema v`1.0`) — JSONL + CSV summary under `manifests/<dataset_id>/`.
5. **Read-only integrity check** (`verify_dataset.py --mode quick|full`) — detects missing/corrupt images, invalid boxes/masks, duplicate filenames, and exact SHA-256 duplicates.
6. **Leakage-aware splitting** (`split.py`) — preserves official splits or groups by `group_id` -> `parent_image_id` -> `source_image_id`.
7. **Preprocessing foundation** (`preprocessing/`) — aspect-ratio resize, padding, overlapping tiling with parent provenance, synchronized image-mask tiling, and bounding-box clipping.

## Manifest Schema v1.0 Fields

`sample_id`, `dataset_id`, `dataset_version`, `source_image_id`, `parent_image_id`, `relative_image_path`, `relative_annotation_path`, `width`, `height`, `channels`, `file_size_bytes`, `sha256`, `annotation_type`, `class_ids`, `has_defect`, `split`, `group_id`, `augmentation_status`, `source_domain`, `license_reference`, `schema_version`.

Nullable fields stay `null` when unavailable — never fabricate provenance or `group_id`.
