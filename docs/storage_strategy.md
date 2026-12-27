# Storage Strategy

## Google Drive (Persistent Canonical Storage)

```text
MyDrive/SteelVision-HX/
├── workspace/steelvision-hx/             # Optional repo copy before Git remote exists
├── incoming/                             # User-uploaded archives before import
│   ├── severstal/
│   ├── gc10_det/
│   ├── neu_det/
│   └── sd_saliency/
├── datasets/
│   ├── raw/<dataset_id>/<version>/       # Original archives + acquisition_receipt.json
│   ├── extracted/<dataset_id>/<version>/ # Used only by colab_drive profile
│   ├── processed/<dataset_id>/<version>/ # Future processed datasets (Phase 2+)
│   ├── manifests/<dataset_id>/           # Unified JSONL/CSV manifests
│   └── splits/<dataset_id>/              # Deterministic split manifests
├── cache/
├── experiments/                          # Logs, checkpoints, metrics (Phase 2+)
├── reports/data_quality/<dataset_id>/    # Integrity JSON/MD, CSVs, figures
├── checkpoints/
├── exports/
└── backups/
```

## Google Colab Runtime SSD (Fast Ephemeral Working Area)

```text
/content/steelvision-hx/                  # Code repository (if cloned/copied)
/content/steelvision-work/
├── extracted/<dataset_id>/<version>/     # Fast random reads (colab profile)
└── cache/                                # Temporary caches
```

## Supported Storage Profiles (`configs/storage.yaml`)

| Profile | Description |
|---|---|
| `local` | Relative paths under repo root (`data/`, `reports/`, `outputs/`) |
| `local_windows` | Local Windows profile (override `DATA_ROOT` to a high-capacity drive before real downloads) |
| `colab` | Recommended hybrid: persistent raw/manifests/reports on Drive + fast extracted cache on Colab SSD |
| `colab_runtime` | Ephemeral Colab SSD only (fast, lost on runtime reset) |
| `colab_drive` | Full persistence on Google Drive (requires `STEELVISION_WORKSPACE` env var) |
| `test` | Relative placeholder roots (tests override with `tmp_path`) |

## Safety Defaults (`configs/storage.yaml`)

- `minimum_free_gb: 2.0` (adjustable per command via `--safety-margin-gb`)
- `overwrite_existing: false`
- `verify_checksums: true`
- `safe_extraction: true`

## Environment Variable Overrides

`STEELVISION_PROFILE`, `STEELVISION_WORKSPACE`, `PROJECT_ROOT`, `DATA_ROOT`, `RAW_DATA_ROOT`, `EXTRACTED_DATA_ROOT`, `PROCESSED_DATA_ROOT`, `MANIFEST_ROOT`, `SPLIT_ROOT`, `OUTPUT_ROOT`, `CACHE_ROOT`, `REPORT_ROOT`.

## Local Disk Note

The machine inspected on `2026-12-27` had `8.44 GB` free on `C:` and `64.38 GB` free on `D:`. Do **not** download multi-gigabyte datasets to `C:`; override `DATA_ROOT` / `EXTRACTED_DATA_ROOT` to `D:\steelvision-data` or use Google Colab + Drive.
