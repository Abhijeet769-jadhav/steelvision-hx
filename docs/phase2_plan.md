# SteelVision-HX — Phase 2.0 Implementation Plan

**Objective:** Transform the synthetic-data-verified Phase 1.5 foundation into a cross-platform, reproducible, real-dataset-ready Google Colab workspace with rigorous data-quality auditing, calibration metadata scaffolding, tiling verification, and an explicit Phase 3 training readiness gate.

**Phase Boundary:** No full neural network training is performed in Phase 2.0.

## Incremental Workstreams

1. **Cross-platform storage correction (`configs/storage.yaml`, `src/steelvision/config/loader.py`, `src/steelvision/data/download.py`):**
   - Separate configured path strings from host-resolved paths using `PurePosixPath` / `PureWindowsPath` / `Path`.
   - Stop foreign-OS profiles (`colab`, `colab_runtime`, `colab_drive`) from resolving to `C:\content\...` on Windows.
   - Guard directory creation and disk-space probing against foreign-OS paths.
   - Update `local_windows` (`D:/steelvision-data`), `colab_runtime` (`/content/steelvision-data`), and `colab_drive` (`/content/drive/MyDrive/SteelVision-HX/data`).
2. **Reproducible dependencies & Git-based Colab bootstrap (`pyproject.toml`, `scripts/bootstrap_colab.py`):**
   - Add `colab` optional extra without touching preinstalled Torch/CUDA.
   - Add `--ref` branch/commit checkout, JSON execution metadata report (commit SHA, Python, Torch, CUDA, GPU, RAM, disk).
3. **Acquisition status model & unified manifest extensions (`src/steelvision/data/download.py`, `schemas.py`, `inventory.py`):**
   - Add explicit `AcquisitionStatus` enum (`NOT_CONFIGURED`, `BLOCKED_CREDENTIALS`, `BLOCKED_LICENSE_ACCEPTANCE`, `BLOCKED_STORAGE`, `AVAILABLE_ARCHIVE`, `DOWNLOADED`, `EXTRACTED`, `INVENTORIED`, `VERIFIED`, `VERIFICATION_FAILED`).
   - Add optional provenance/timestamp/manifest-SHA256 fields and deterministic ordering.
4. **Reusable real data quality engine (`src/steelvision/data/quality.py`):**
   - Image stats (dimensions, aspect ratios, channels, duplicates, corrupt, empty, near-constant, brightness/contrast).
   - Annotation stats (class counts, imbalance, missing/orphan/invalid, duplicate, mask coverage hooks).
   - Split leakage audit (`PASS`, `WARNING`, `FAIL`, `NOT_CHECKABLE`).
   - Report bundle under `reports/data_quality/<dataset>/`.
5. **Physical calibration config (`configs/calibration.example.yaml`, `src/steelvision/preprocessing/calibration.py`):**
   - Compute `mm_per_pixel_x`, `mm_per_pixel_y`, and `motion_blur_mm` when calibrated; return `"UNKNOWN"` otherwise.
6. **Tiling mask reconstruction & summary (`src/steelvision/preprocessing/tiling.py`, `validation.py`):**
   - Discrete `reconstruct_mask_from_tiles`, `summarize_tiling`, split inheritance metadata.
7. **Colab notebooks `00..06`:**
   - Enhance `00`–`05` and add `06_phase2_readiness_report.ipynb`.
8. **Targeted unit & integration tests:**
   - Cross-platform storage, acquisition statuses, manifest hashing, quality engine, calibration, mask tiling reconstruction, and offline-safe report generation.
9. **Verification, security scan & Phase 2 reports:**
   - Run `pytest`, `ruff`, `nbformat.validate`, CLI dry-runs, secret/binary scans; record exact observed status in `docs/phase2_validation.md` and `docs/phase2_completion_report.md`.
