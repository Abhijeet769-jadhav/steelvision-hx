# Testing & Code Quality

## Running Tests

Core tests require only the lightweight CPU-safe dependencies (`numpy`, `pandas`, `Pillow`, `PyYAML`, `tqdm`, `pytest`, `nbformat`):

```powershell
python -m pytest
```

Test modules:
- `tests/test_config.py` — project and storage config profiles & env overrides
- `tests/test_registry.py` — YAML dataset registry loading and validation
- `tests/test_extraction.py` — safe ZIP/TAR extraction, traversal/absolute/symlink blocking, idempotency
- `tests/test_annotations.py` — Severstal RLE/CSV, GC10-DET VOC XML, NEU-DET COCO JSON parsing
- `tests/test_integrity.py` — image corruption, hashing, bbox/YOLO/mask checks, leakage detection
- `tests/test_splitting.py` — deterministic grouped splits, official split preservation
- `tests/test_tiling.py` — tile coverage, mask sync, box clipping, reconstruction, `nbformat` validation
- `tests/test_manifests_and_adapters.py` — schema v1.0 invariants, GC10/NEU/SD-saliency adapters, `sha256` grouping, dry-run & env placeholder checks
- `tests/test_e2e_pipeline.py` — synthetic archive → import → extract → inventory → manifest → integrity → split → tile → reconstruct integration test

## Linting & Formatting

```powershell
python -m ruff check .
python -m ruff format --check .
```

## Notebook Validation

```powershell
python -c "import glob, nbformat; [nbformat.validate(nbformat.read(p, as_version=4)) for p in sorted(glob.glob('notebooks/*.ipynb'))]; print('ALL VALID')"
```

## Python Compatibility Note

Locally tested on Windows 11 with **Python `3.13.2`**. Core packages (`numpy 2.3.4`, `pandas 2.3.3`, `Pillow 11.1.0`, `PyYAML 6.0.3`, `tqdm 4.67.1`, `pytest 9.1.1`, `nbformat 5.11.1`, `ruff 0.17.8`) work cleanly. If optional packages (e.g., `torch`, `roboflow`, or `opencv-python-headless`) encounter wheel issues on Python 3.13, create a dedicated Python 3.11 or 3.12 virtual environment without modifying system Python.
