# Dataset Acquisition Guide

> **Disk-space safety:** On the local development machine inspected on `2026-12-27`, `C:` had only `~8.44 GB` free while `D:` had `~64.38 GB` free. Always pass `--dry-run` first and set `DATA_ROOT` / `EXTRACTED_DATA_ROOT` to a high-capacity drive (e.g., `D:\steelvision-data`) or use Google Colab + Drive.

## Mode A — Dry-Run (No Download, No Writes)

```powershell
python scripts/download_dataset.py --dataset neu_det --storage-profile colab --dry-run
```

## Mode B — Authorized Provider Download

Requires credentials supplied via environment variables or Google Colab Secrets (never commit keys):

- **Kaggle (`severstal`, `sd_saliency`):** `KAGGLE_USERNAME` and `KAGGLE_KEY` (or `~/.kaggle/kaggle.json`) plus accepting rules at the competition/dataset page.
- **Roboflow (`neu_det`):** `ROBOFLOW_API_KEY`.

```powershell
python scripts/download_dataset.py --dataset severstal --storage-profile colab
```

Optional acquisition extras:

```powershell
python -m pip install -e ".[data]"
```

## Mode C — Local Archive Import (No Credentials Required)

```powershell
python scripts/import_local_archive.py --dataset gc10_det --archive path/to/gc10_det.zip --storage-profile colab
```

## Mode D — Inspect an Existing Extracted Directory

```powershell
python scripts/verify_dataset.py --dataset neu_det --root path/to/neu_det --mode full --write-manifest
```

## Safety Guarantees

- Never overwrites existing archives or extracted files unless `--force` is explicitly passed.
- Uses staging directories and `steelvision.data.extract.safe_extract` (blocks traversal, absolute paths, null bytes, symlinks, hardlinks).
- Writes `.extraction_complete.json` and `acquisition_receipt.json` with SHA-256 and byte sizes.
- `sd_saliency` requires `--allow-disabled` because its Kaggle license is listed as Unknown.
