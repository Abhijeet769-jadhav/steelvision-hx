# Google Colab Setup Guide (Phase 2.0 — Git-Based Workspace)

## Recommended Architecture

- **Code (source of truth):** Git repository cloned into `/content/steelvision-hx` (or uploaded to `MyDrive/SteelVision-HX/workspace/steelvision-hx` before a remote exists).
- **Persistent data & reports:** Google Drive (`/content/drive/MyDrive/SteelVision-HX/data`).
- **Temporary high-I/O extraction/cache:** Colab runtime SSD (`/content/steelvision-data`).

## Setup Steps

1. Open `notebooks/00_colab_environment_setup.ipynb` in Google Colab.
2. *(Optional)* Select a GPU runtime when needed; Phase 2.0 dataset engineering works on CPU.
3. Configure cell 1:
   - Set `REPO_URL` (public or user-authenticated) and optional `REPO_REF` (branch/tag/commit SHA), **or** upload the repo to `DRIVE_REPO_DIR`.
   - Choose `STORAGE_PROFILE = "colab"` (hybrid), `"colab_runtime"`, or `"colab_drive"`.
   - Keep `INSTALL_EXTRAS = "colab"` (installs `opencv-python-headless`, `matplotlib`, `seaborn`, `nbformat`, `kaggle`, `roboflow` **without** replacing Colab's preinstalled PyTorch/CUDA).
4. Run `00_colab_environment_setup.ipynb`. Never paste GitHub PATs or API keys into cells.
5. Configure dataset credentials in **Colab Secrets**: `KAGGLE_USERNAME`, `KAGGLE_KEY`, `ROBOFLOW_API_KEY`.
6. Run notebooks in order: `00` → `01` (`DRY_RUN=True` first!) → `02` → `03` → `04` → `05` → `06` (Phase 3 readiness gate).

## Private GitHub Remote Setup (Manual — Only When Authorized)

```powershell
# After creating a private GitHub repository:
git remote add origin https://github.com/<your-user>/steelvision-hx.git
git push -u origin main
```

Never put GitHub PATs in notebooks, source files, YAML, logs, or reports.

> **Status:** No live Google Colab runtime or Drive mount has been executed inside this local Windows environment.
