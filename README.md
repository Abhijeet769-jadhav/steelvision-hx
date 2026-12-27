# SteelVision-HX

**Current Milestone:** Phase 1.5 — Production-Ready Dataset Engineering, Git Initialization & Colab Readiness  
**Package Namespace:** `steelvision` (`v0.1.0`)  
**Training Status:** No model training is performed in Phase 1 / 1.5.

SteelVision-HX is the foundation for an offline-capable industrial computer vision platform for detecting, localizing, segmenting, and eventually learning new surface defects on moving steel sheets (parent concept: *EdgeQ / VisionAI Edge Inspector*). The future physical defect target of **0.5 mm and larger** is a deployment requirement requiring calibrated optics, lighting, speed control, and physical validation — no public dataset guarantees 0.5 mm detection (see [docs/industrial_requirements.md](docs/industrial_requirements.md)).

## Supported Datasets (Registry)

| ID | Priority | Task | Format | Default | License Status |
|---|---|---|---|---|---|
| `severstal` | P1 | Segmentation (RLE) | `rle_csv` | Enabled | Requires verification |
| `gc10_det` | P2 | Object detection | `pascal_voc_xml` | Enabled | Requires verification |
| `neu_det` | P3 | Object detection | `coco_json` / VOC XML | Enabled | Requires verification |
| `sd_saliency` | P4 | Binary saliency masks | `binary_mask` | **Disabled** | Unknown |

See [docs/dataset_catalog.md](docs/dataset_catalog.md) and [docs/dataset_licenses.md](docs/dataset_licenses.md).

## Repository Structure

```text
steelvision-hx/
├── configs/            # YAML project, storage profiles, dataset specs, template configs
├── src/steelvision/    # Core CPU-safe Python package (data, preprocessing, visualization, stubs)
├── scripts/            # CLI tools (env check, acquire, import, verify, manifest, report)
├── notebooks/          # 6 ordered Google Colab notebooks (00 through 05)
├── tests/              # Offline synthetic-fixture pytest suite (incl. E2E integration)
├── docs/               # Architecture, catalog, licenses, manifest, Colab, Git, validation
├── data/               # Git-ignored local data workspace
├── reports/            # Git-ignored data quality & verification reports
└── outputs/            # Git-ignored outputs
```

## Quick Start (Local CPU)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/check_environment.py
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

Optional extras:
- `.[data]` — `opencv-python-headless`, `kaggle`, `roboflow`
- `.[visualization]` (alias `.[viz]`) — `matplotlib`, `opencv-python-headless` (`seaborn` in `viz`)
- `.[notebook]` — `nbformat`, `matplotlib`, `seaborn`, `opencv-python-headless`

## Key CLI Commands

```powershell
# Inspect dataset registry & metadata
python scripts/download_dataset.py --list
python scripts/download_dataset.py --show severstal

# Dry-run acquisition (checks disk space & credentials without downloading)
python scripts/download_dataset.py --dataset neu_det --storage-profile colab --dry-run

# Import a user-provided local archive safely (no credentials required)
python scripts/import_local_archive.py --dataset gc10_det --archive path/to/gc10_det.zip

# Authorized provider download (requires env vars / Colab Secrets)
python scripts/download_dataset.py --dataset severstal --storage-profile colab

# Unified manifest generation (schema v1.0)
python scripts/build_manifest.py --dataset severstal --root <extracted-dir> --inspect-images --compute-sha256

# Read-only verification + data-quality bundle
python scripts/verify_dataset.py --dataset severstal --root <extracted-dir> --mode full --write-manifest

# Consolidated data quality report
python scripts/generate_data_report.py --dataset severstal --manifest <manifest.jsonl> --output reports/data_quality/severstal
```

## Storage Configuration

Profiles in `configs/storage.yaml`: `local`, `local_windows`, `colab`, `colab_runtime`, `colab_drive`, and `test`. Override any path via environment variables (`PROJECT_ROOT`, `DATA_ROOT`, `RAW_DATA_ROOT`, `EXTRACTED_DATA_ROOT`, `PROCESSED_DATA_ROOT`, `MANIFEST_ROOT`, `SPLIT_ROOT`, `OUTPUT_ROOT`, `CACHE_ROOT`, `REPORT_ROOT`, `STEELVISION_WORKSPACE`). See [docs/storage_strategy.md](docs/storage_strategy.md).

## Google Colab Setup

Open `notebooks/00_colab_environment_setup.ipynb` in Google Colab. It supports both copying this repo to `MyDrive/SteelVision-HX/workspace/steelvision-hx` and cloning from a future authorized Git remote. See [docs/colab_setup.md](docs/colab_setup.md).

## Documentation Index

- [docs/architecture.md](docs/architecture.md)
- [docs/data_manifest.md](docs/data_manifest.md)
- [docs/dataset_acquisition.md](docs/dataset_acquisition.md)
- [docs/dataset_catalog.md](docs/dataset_catalog.md)
- [docs/dataset_licenses.md](docs/dataset_licenses.md)
- [docs/data_quality.md](docs/data_quality.md)
- [docs/storage_strategy.md](docs/storage_strategy.md)
- [docs/colab_setup.md](docs/colab_setup.md)
- [docs/git_workflow.md](docs/git_workflow.md)
- [docs/testing.md](docs/testing.md)
- [docs/industrial_requirements.md](docs/industrial_requirements.md)
- [docs/phase1_validation.md](docs/phase1_validation.md)
- [docs/phase1_5_completion_report.md](docs/phase1_5_completion_report.md)
- [docs/phase2_plan.md](docs/phase2_plan.md)
- [docs/phase2_validation.md](docs/phase2_validation.md)
- [docs/phase2_completion_report.md](docs/phase2_completion_report.md)
- [docs/troubleshooting.md](docs/troubleshooting.md)

## Validation Status (Summary)

- **Validated locally:** CPU-safe imports, config profiles, unified manifest adapters, synthetic E2E pipeline, unit tests, Ruff linting/formatting, notebook `nbformat` validation, secret/binary scans.
- **Not executed externally:** Real dataset downloads (credentials/storage authorization pending), live Google Colab GPU execution, and model training (out of scope).
