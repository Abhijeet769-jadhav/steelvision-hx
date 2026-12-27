# Troubleshooting Guide

- **Kaggle authentication failure:** Confirm `KAGGLE_USERNAME` and `KAGGLE_KEY` exist in environment / Colab Secrets, or `~/.kaggle/kaggle.json` exists with restricted permissions. Never print credentials.
- **Kaggle 403 / competition terms not accepted:** Open `https://www.kaggle.com/competitions/severstal-steel-defect-detection/rules` in your browser and accept the competition rules.
- **Missing `ROBOFLOW_API_KEY`:** Set it in environment or Colab Secrets before running Roboflow download.
- **Drive mount failure in Colab:** Re-run the mount cell and complete the interactive OAuth dialog; ensure `MOUNT_DRIVE = True`.
- **Insufficient Drive / local disk storage:** Check `python scripts/check_environment.py`. Locally, point `DATA_ROOT` and `EXTRACTED_DATA_ROOT` to a drive with sufficient space (e.g., `D:\steelvision-data`).
- **No GPU assigned:** Phase 1 runs fully on CPU. For Phase 2+ select a GPU runtime in Colab.
- **Incompatible package versions:** Do not force-downgrade Colab's preinstalled `torch`/CUDA. Install only `pip install -e ".[viz]"` (or `.[data,viz]`).
- **Corrupted or unsafe archive:** `safe_extract` rejects traversal, absolute paths, and symlinks without touching the destination. Re-download the official archive and pass `--force`.
- **Missing annotations / unexpected CSV columns:** Inspect the raw directory with `scripts/inspect_dataset.py --dataset <id>` without modifying files.
- **Notebook import errors (`ModuleNotFoundError: steelvision`):** Ensure you ran `pip install -e .` from the repo root in notebook `00`.
- **Interrupted downloads:** Re-run `download_dataset.py`; existing complete archives and `.extraction_complete.json` markers prevent redundant work.
- **Repository not yet published:** Upload/extract the local `steelvision-hx` directory directly to `/content/steelvision-hx` instead of setting `REPO_URL`.
