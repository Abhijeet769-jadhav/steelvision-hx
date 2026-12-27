# Google Colab Setup Guide

1. Open [Google Colab](https://colab.research.google.com/) and upload or open `notebooks/00_colab_environment_setup.ipynb`.
2. *(Optional for Phase 2+)* Select **Runtime -> Change runtime type -> GPU**. Phase 1 / 1.5 runs cleanly on CPU.
3. Choose one repository loading option in cell 1:
   - **Option A (future authorized Git remote):** Set `REPO_URL`.
   - **Option B (no remote yet):** Upload/copy `steelvision-hx` to `/content/drive/MyDrive/SteelVision-HX/workspace/steelvision-hx` (notebook `00` detects it automatically when `MOUNT_DRIVE = True`).
4. Run `00_colab_environment_setup.ipynb` sequentially. Approve the interactive Google Drive mount dialog when prompted.
5. Configure credentials securely in **Colab Secrets** (left sidebar key icon — never paste keys into cells):
   - `KAGGLE_USERNAME` and `KAGGLE_KEY` (for Severstal / SD-saliency-900)
   - `ROBOFLOW_API_KEY` (for NEU-DET)
6. Accept Kaggle competition rules in your browser before live Severstal download:
   https://www.kaggle.com/competitions/severstal-steel-defect-detection/rules
7. Execute notebooks in order:
   - `01_dataset_acquisition.ipynb` (defaults to `DRY_RUN = True`; set `DRY_RUN = False` and `AUTHORIZE_DOWNLOAD = True` or set `LOCAL_ARCHIVE_PATH` when ready)
   - `02_dataset_integrity_check.ipynb` (unified inventory, manifest generation, integrity check)
   - `03_dataset_exploration.ipynb` (EDA from `manifest.jsonl` + optional charts)
   - `04_annotation_visualization.ipynb` (Severstal masks, GC10-DET VOC boxes, NEU-DET COCO boxes)
   - `05_preprocessing_validation.ipynb` (tiling, box clipping, mask sync, reconstruction MAE)

> **Note:** No Colab runtime or Google Drive mount was executed inside the local Windows IDE session.
