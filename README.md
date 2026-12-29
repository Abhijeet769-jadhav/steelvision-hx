# SteelVision-HX

**Current Milestone:** Phase 3.0 — Multi-Dataset Integration, Training Pipeline & Baseline Detector Development  
**Package Namespace:** `steelvision` (`v0.1.0`)

SteelVision-HX is a modular, offline-capable industrial computer vision platform for metallic surface defect inspection (parent concept: *EdgeQ / VisionAI Edge Inspector*). Physical **0.5 mm** defect detectability remains a future calibrated-rig requirement — never claimed from public datasets alone.

## Dataset Registry

| ID | Priority | Task | Format | Auth | Status |
|---|---|---|---|---|---|
| `severstal` | P1 | Segmentation (RLE) | `rle_csv` | Kaggle + rules | Registered (blocked: credentials) |
| `gc10_det` | P2 | Object detection | COCO JSON (HF v5 mirror) / VOC XML | No | **VERIFIED** (`2,294` imgs, `3,564` boxes; YOLO split ready on `D:`) |
| `neu_det` | P3 | Object detection | COCO JSON (Roboflow) | `ROBOFLOW_API_KEY` | Registered exact requested source (blocked: key) |
| `neu_det_corrected` | P3 | Object detection | VOC XML + YOLO (`ImageSets`) | No | **VERIFIED** (`1,797` imgs, `4,177` boxes, `200×200`; YOLO split ready on `D:`) |
| `sd_saliency` | P4 | Binary saliency | `binary_mask` | Kaggle | **Disabled** (unknown license) |
| `kolektor_sdd` | P5 | Seg / Det / Anomaly | `binary_mask` | No | Registered (CC BY-NC-SA 4.0, 399 imgs, 347 normal) |
| `kolektor_sdd2` | P5 | Seg / Det / Anomaly | `binary_mask` | No | Registered (CC BY-NC-SA 4.0, ~813 MB) |
| `neu_seg` | P6 | Segmentation | `segmentation_mask` | No | **Disabled** (license unknown) |
| `rsdds` | P6 | Saliency / Det | `binary_mask` | No | **Disabled** (verify mirror/terms) |

## Quick Start (Local CPU)

```powershell
python -m pip install -e ".[dev]"
python scripts/check_environment.py
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

## Phase 3.0 Training & Evaluation CLIs

```powershell
# Prepare deterministic GC10-DET 80/20 train/val split (preserving official test=229)
python scripts/prepare_training_data.py --dataset gc10_det --extracted-dir D:\steelvision-data\extracted\gc10_det\hf-lzhzj-v5 --manifest D:\steelvision-data\manifests\gc10_det\manifest.jsonl --output-dir D:\steelvision-data\yolo\gc10_det

# Dry-run or execute Baseline A (YOLO11n — AGPL-3.0 dual-licensed!)
python scripts/train_detector.py --config configs/experiments/gc10_yolo11n_baseline.yaml --dry-run
python scripts/train_detector.py --config configs/experiments/gc10_yolo11n_baseline.yaml

# Evaluate saved predictions JSON (mAP50, mAP50-95, P/R/F1, confusion matrix, pixel-area recall)
python scripts/evaluate_detector.py --dataset gc10_det --gt-coco <test_coco.json> --predictions <preds.json>

# Global or overlapping tiled inference + NMS
python scripts/predict.py --weights <best.pt> --source <images_dir> --mode tiled --tile-size 512 --overlap 0.20 --output <preds.json>
```

## Model Architectures & Licensing

- **`yolo11n` / `yolov8n` (`ultralytics`):** Baseline A & B lightweight detectors (**AGPL-3.0 dual-licensed**; commercial proprietary deployment requires an Ultralytics Enterprise License).
- **`steel_lite_p2` (`src/steelvision/models/p2_detector.py`):** Project-owned / Apache-2.0-compatible PyTorch-native lightweight P2/P3/P4 FPN with optional SE attention (no AGPL dependency).

## Verified Colab T4 Baselines (`yolo11n`, AGPL-3.0)

| Dataset | `imgsz` | Epochs | `val` `mAP50` / `50-95` | `test` `mAP50` / `50-95` | `.pt` / `.onnx` | GFLOPs |
|---|---:|---|---:|---:|---:|---:|
| `gc10_det` | 640 | 50 | 0.691 / **0.377** | **0.732** / **0.362** | 5.23 / 10.09 MB | 6.4 |
| `gc10_det` | 1024 | 81 (best 61) | **0.706** / 0.374 | 0.689 / 0.320 *(tiny-N noise)* | 5.27 / 10.24 MB | 16.8 |
| `neu_det_corrected` | 640 | 50 | **0.770** / **0.444** | **0.762** / **0.440** | 5.25 / 10.09 MB | 6.4 |

Full per-class AP breakdown, `N ≥ 10` variance analysis, and SHA-256 provenance: [docs/baseline_results.md](docs/baseline_results.md).

## GitHub -> Google Colab Workflow

**Repository:** `https://github.com/Abhijeet769-jadhav/steelvision-hx` (public, tracking `origin/main`)

| Notebook | Open in Colab |
|---|---|
| `00` Environment & Git Bootstrap | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/00_colab_environment_setup.ipynb) |
| `01` Dataset Acquisition | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/01_dataset_acquisition.ipynb) |
| `02` Dataset Inventory & Manifest | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/02_dataset_integrity_check.ipynb) |
| `03` Data Quality & Leakage | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/03_dataset_exploration.ipynb) |
| `04` Visual Annotation Verification | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/04_annotation_visualization.ipynb) |
| `05` Preprocessing & Tiling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/05_preprocessing_validation.ipynb) |
| `06` Phase 3 Readiness Gate | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/06_phase2_readiness_report.ipynb) |
| `07` **Central Training Console** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/07_steelvision_training_console.ipynb) |
| `08` Detection Baseline (Global vs Tiled) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/08_detection_baseline.ipynb) |
| `09` Model Evaluation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhijeet769-jadhav/steelvision-hx/blob/main/notebooks/09_model_evaluation.ipynb) |
