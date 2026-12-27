# Phase 2.1 Validation Report

**Date:** `2026-12-27`  
**Environment:** Windows 11, Python `3.13.2`, CPU-only (`CUDA: available=False`), `D:` free `~64.08 GB` (post-download), `C:` free `~8.30 GB`.

## Real Dataset Execution Summary — GC10-DET (`lzhzj/gc10-det`, v5)

- **Acquisition:** `EXECUTED AND PASSED` — `2,299 / 2,299` files (`299.2 MB`, `0` failures) downloaded from public non-gated CC BY 4.0 mirror to `D:\steelvision-data\extracted\gc10_det\hf-lzhzj-v5`.
- **Actual format:** COCO JSON (`train/_annotations.coco.json`, `test/_annotations.coco.json`); `No image augmentation techniques were applied.` per mirror `README.roboflow.txt`.
- **Key SHA-256s:**
  - `train/_annotations.coco.json`: `f04ce169660fa443e69d4a7f6cc24ab95a4e89c9466b30df55d231effe7334e7`
  - `test/_annotations.coco.json`: `31f8771252383a67606091d020db881e19f27a7325b255a5c74c5fa74e15bcc1`
  - `manifest.jsonl`: `61d4a7aedcd34584dd7128ffb3cf7e9943537a63621c63483ee8a883d2b2d736`
- **Observed counts:** `2,294` images (`train=2,065`, `test=229`, `val=0`), `3,564` bounding boxes (`2,292` defective, `2` normal), `0` corrupted, `0` empty, `0` near-constant, `0` duplicate SHA-256 groups.
- **Dimensions & photometry:** `100%` `2048×1000` (3-channel RGB, AR `2.05`), mean brightness `85.678`, mean contrast `24.999`, file size `50,963–373,768 B` (mean `136,415.0 B`).
- **Class counts (image-level):** `6_siban=734`, `2_hanfeng=512`, `1_chongkong=329`, `4_shuiban=310`, `3_yueyawan=264`, `5_youban=250`, `7_yiwu=201`, `10_yaozhed=141`, `9_zhehen=53`, `8_yahen=46` (imbalance ratio `15.957×`).
- **Leakage check:** `WARNING` (`parent_image_leakage=0`, `sha256_leakage=0`, `group_id_leakage=0`, `unknown_group_provenance_count=2294`).
- **Real visual overlays inspected:** Saved 6 deterministic PNG overlays under `D:\steelvision-data\reports\data_quality\gc10_det\visual_samples\`; visually verified `6_siban` and `9_zhehen` boxes align tightly with visible defects (and observed dark off-sheet background regions on edge frames).
- **Real-image tiling (20 images, 20% overlap):**
  - `256×256`: `1,000` tiles, `empty=0.926`, `pos=0.074`, `MAE=0.0`, `invalid=0`, `bounds=0`, `retained_ratio=2.1622`
  - `512×512`: `300` tiles, `empty=0.7167`, `pos=0.2833`, `MAE=0.0`, `invalid=0`, `bounds=0`, `retained_ratio=3.0811`
  - `640×640`: `160` tiles, `empty=0.6312`, `pos=0.3688`, `MAE=0.0`, `invalid=0`, `bounds=0`, `retained_ratio=2.1622`
  *(Ratios > 1.0 occur because large defect boxes intersect multiple overlapping tiles.)*

## Blocked / Not Executed

- `neu_det`: `BLOCKED` (`ROBOFLOW_API_KEY` missing)
- `severstal`: `BLOCKED` (Kaggle credentials missing & competition rules not accepted)
- `sd_saliency`: `BLOCKED` (disabled by default; unknown license)
- Live Google Colab / Drive / GPU: `NOT_EXECUTED`
