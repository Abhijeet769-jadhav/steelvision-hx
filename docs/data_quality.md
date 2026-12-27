# Data Quality & Verification

## Verification CLI

```powershell
python scripts/verify_dataset.py --dataset severstal --root <extracted-dir> --mode full --write-manifest
```

Modes:
- `quick`: checks file existence, non-zero byte size, annotation presence, and manifest schema invariants.
- `full`: decodes every image with Pillow, records exact dimensions/channels, computes streaming SHA-256 digests, and detects exact duplicate files.

## Generated Data-Quality Bundle

Under `<report_root>/data_quality/<dataset_id>/`:
- `verification.json` — machine-readable integrity report + split leakage dict
- `verification.md` — concise human-readable summary
- `class_distribution.csv` — observed class counts
- `manifest_summary.json` — normalized manifest summary
- `errors.csv` — missing/corrupted images and invalid annotations
- `warnings.csv` — duplicate filenames/hashes and non-fatal issues

## Consolidated Report Generator

```powershell
python scripts/generate_data_report.py --dataset severstal --manifest <manifest.jsonl> --output <report-dir> --integrity-json <verification.json>
```

Reports explicitly separate registry documentation metadata from directly observed manifest statistics.

## Optional Visualization Helpers (`src/steelvision/visualization/`)

Install optional plotting dependencies only when needed:

```powershell
python -m pip install -e ".[visualization]"
```

Available modules (lazy Matplotlib import using non-interactive `Agg` backend):
- `annotations.py` — bounding-box overlays, multi-class/binary mask overlays, class legends
- `distributions.py` — class and image-resolution bar charts
- `tiling.py` — tile grid overlays and original vs reconstructed MAE plots
- `reports.py` — safe figure saving
