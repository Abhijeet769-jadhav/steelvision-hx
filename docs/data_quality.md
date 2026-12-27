# Data Quality & Verification (Phase 2.0)

## Reusable Quality Engine (`src/steelvision/data/quality.py`)

Generates deterministic data-quality bundles under `<report_root>/data_quality/<dataset_id>/`:
- `summary.json` & `summary.md` — overall status (`PASS`, `WARNING`, `FAIL`), class imbalance ratio, duplicate SHA-256 groups, image stats, leakage outcome
- `image_statistics.csv` — per-image readability, file size, dimensions, channels, aspect ratio, mean brightness, std contrast, near-constant flag
- `class_distribution.csv` — observed class counts
- `split_distribution.csv` — split × class and split × domain breakdowns
- `integrity_issues.csv` — warnings and errors per sample
- `leakage_report.json` — explicit `PASS / WARNING / FAIL / NOT_CHECKABLE` (never claims leakage-free when `group_id` or `sha256` provenance is missing)
- `verification_metadata.json` — generation timestamp, record count, image-stats flag
- `figures/` & `visual_samples/` — directories for saved plots and annotation overlays

## CLI Commands

```powershell
python scripts/build_manifest.py --dataset neu_det --root <extracted-dir> --output <manifest.jsonl> --inspect-images --compute-sha256
python scripts/verify_dataset.py --dataset neu_det --root <extracted-dir> --mode full --write-manifest
python scripts/generate_data_report.py --dataset neu_det --manifest <manifest.jsonl> --root <extracted-dir> --compute-image-stats --output <report-dir>
```

## Tiling Verification Metrics (`src/steelvision/preprocessing/tiling.py`)

- `reconstruct_mask_from_tiles(tiles)` — exact discrete mask reconstruction (no averaging corruption).
- `tile_split_inheritance(tile, parent_split)` — explicit parent-split provenance.
- `summarize_tiling(tiles, ...)` — `source_image_count`, `tile_count`, `empty_tile_ratio`, `positive_tile_ratio`, `retained_annotation_ratio`, `reconstruction_error`, `invalid_transformed_annotation_count`.
