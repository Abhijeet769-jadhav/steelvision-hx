# Data Directory

This directory is excluded from Git (except this `README.md` and `.gitkeep`).

Never commit raw archives, extracted images, processed datasets, or manifests
containing private/licensed third-party data.

## Expected local structure

```text
data/
├── raw/<dataset_id>/<version>/
├── extracted/<dataset_id>/<version>/
├── processed/<dataset_id>/<version>/
├── manifests/<dataset_id>/
├── splits/<dataset_id>/
└── cache/
```

On Google Colab, persistent raw/processed data should live on Google Drive
(`MyDrive/SteelVision-HX/datasets/`) while active extraction/cache use the
runtime-local SSD (`/content/steelvision-work/`). See `docs/storage_strategy.md`.
