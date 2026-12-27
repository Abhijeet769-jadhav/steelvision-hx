# Architecture Overview (Phase 1.5)

## Data Flow

```text
Official Source / Local Archive
   -> acquisition / import (download.py, import_local_archive.py) -> raw/<dataset>/<version>/
   -> safe_extract (extract.py) -> extracted/<dataset>/<version>/ (immutable)
   -> unified adapter dispatcher (data/adapters/) -> normalized ManifestRecord (schema v1.0)
   -> atomic serialization (inventory.py) -> manifests/<dataset>/manifest.{jsonl,csv}
   -> integrity check & quality bundle (integrity.py, verify_dataset.py) -> reports/data_quality/<dataset>/
   -> leakage-aware split (split.py) -> splits/<dataset>/
   -> preprocessing & tiling (preprocessing/) -> [Phase 2 processed/]
   -> optional lazy visualization (visualization/) -> figures
```

## Package Responsibilities (`src/steelvision/`)

- `config/loader.py` — YAML config loading, safe `${VAR}` expansion, safety defaults, and env-var overrides (`local`, `local_windows`, `colab`, `colab_runtime`, `colab_drive`, `test`).
- `data/registry.py` — YAML-backed dataset registry and validation.
- `data/download.py` — Credential-safe, restartable acquisition (dry-run, disk safety margin, local archive import, Kaggle CLI, Roboflow API).
- `data/extract.py` — Traversal/symlink-safe ZIP and TAR extraction with staging dir and `.extraction_complete.json`.
- `data/schemas.py` — Unified `ManifestRecord` (schema v1.0), `normalize_relative_path`, validation helpers, `BoundingBox`, and future `SteelFlowMetadataSchema`.
- `data/inventory.py` — Directory scanner, atomic JSONL/CSV serialization, and manifest summary stats.
- `data/integrity.py` — Read-only image, bounding-box, YOLO-box, mask, duplicate, and split-leakage checks.
- `data/split.py` — Deterministic official-split preservation and transitive union-find grouping (`group_id` -> `parent_image_id` -> `source_image_id` -> `sha256`).
- `data/adapters/` — Unified dispatcher (`build_dataset_manifest`) plus `severstal.py`, `gc10_det.py`, `neu_det.py` (COCO + VOC XML), and `sd_saliency.py` (disabled by default).
- `preprocessing/` — Pillow/NumPy image I/O, aspect-ratio resize, padding, synchronized image-mask/box tiling, reconstruction, and validation.
- `visualization/` — Optional lazy-imported Matplotlib helpers (`annotations.py`, `distributions.py`, `tiling.py`, `reports.py`).
- `utils/` — Logging, path safety, streaming SHA-256 hashing, deterministic seeding.

## Reserved Future Hybrid Architecture (Stubs Only — Not Implemented in Phase 1.5)

- `models/` — Future supervised detectors (YOLO-family, RT-DETR-family), segmentation baselines (U-Net-family), and hybrid fusion interfaces.
- `training/` — Future reproducible training loops and experiment tracking.
- `anomaly/` — Future unsupervised/few-shot anomaly detection (PatchCore, EfficientAD, memory banks).
- `continual/` — Future continual/active learning with replay sets, versioned memory banks, distillation, and regression tests.
- `evaluation/` — Future calibrated metrics, cross-domain evaluation, and error analysis.
- `inference/` — Future offline edge inference (ONNX export, quantization, runtime benchmarking).

No architecture above is declared superior prior to controlled experiments.

## Key Design Trade-offs

- **Pillow + NumPy in core:** Guarantees CPU-only install and offline tests across Python 3.10–3.13 without replacing Colab's preinstalled CUDA/PyTorch stack.
- **Lazy optional visualization:** Prevents Matplotlib/OpenCV from breaking headless or minimal CPU environments.
- **Native layouts + normalized manifest:** Keeps raw third-party archives immutable while providing one consistent schema downstream.
