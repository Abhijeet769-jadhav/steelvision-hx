# Verified Colab T4 Baseline Results (Validation Split)

> **Important:** All metrics below are **directly observed validation-split results** produced on a live Google Colab **Tesla T4 (`14,913 MiB` VRAM)** (`Python 3.13.18`, `torch 2.14.1+cu130`, `Ultralytics 8.4.263`, commit `c193c78fb6a39f0c198c3f6d5dc5e8980158fd0b`). Held-out `test` sets (`gc10_det`: `229`, `neu_det_corrected`: `180`) were **not** used for training or model selection.
>
> **License note:** `yolo11n` uses Ultralytics **AGPL-3.0** dual licensing (requires Enterprise License for proprietary commercial/edge use).
> **Physical claim boundary:** These metrics do **not** validate 0.5 mm physical defect detection.

## Summary Comparison (Validation Split)

| Experiment | Dataset | Model | `imgsz` | Epochs | Batch | Time | Params (fused) | Weights | Latency (T4/img) | `P` | `R` | `mAP50` | `mAP50-95` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gc10_yolo11n_smoke_5ep` | `gc10_det` | `yolo11n` | 640 | 5 | 16 | 0.053 h | 2,599,238 | 5.5 MB | — | 0.573 | 0.521 | 0.530 | 0.264 |
| `gc10_yolo11n_640_baseline` | `gc10_det` | `yolo11n` | 640 | 50 | 16 | 0.527 h | 2,599,238 | 5.5 MB | 1.5 ms inf (3.7 ms total) | 0.652 | **0.678** | 0.691 | **0.377** |
| `gc10_yolo11n_1024_100ep` *(resumed ep 51→81, best ep 61)* | `gc10_det` | `yolo11n` | 1024 | 81 (early stop, best 61) | 8 | ~0.576 h (ep 51–81) | 2,599,238 | 5.5 MB | 4.2 ms inf (7.5 ms total) | **0.730** | 0.674 | **0.706** | 0.374 |
| `neu_det_corrected_yolo11n_640_baseline` | `neu_det_corrected` | `yolo11n` | 640 | 50 | 32 | 0.268 h | 2,598,266 | 5.5 MB | 2.2 ms inf (4.3 ms total) | **0.696** | **0.743** | **0.770** | **0.444** |

### `gc10_det` Resolution Ablation: `640` vs `1024` (`val`: 413 images, 647 instances)

*(Observed `gc10_yolo11n_1024_100ep` run used `Ultralytics 8.4.264`, `cos_lr=True`, `patience=20`, `lr0=0.000714`, `AdamW`; exact metrics: `P=0.730485`, `R=0.673554`, `mAP50=0.705628`, `mAP50-95=0.374163`.)*

| Class | `640` `mAP50` | `1024` `mAP50` | `Δ mAP50` | `640` `mAP50-95` | `1024` `mAP50-95` |
|---|---:|---:|---:|---:|---:|
| `1_chongkong` | **0.974** | 0.967 | -0.007 | 0.577 | **0.610** |
| `2_hanfeng` | 0.975 | **0.991** | +0.016 | 0.529 | **0.566** |
| `3_yueyawan` | 0.847 | **0.850** | +0.003 | **0.612** | 0.601 |
| `4_shuiban` | 0.805 | **0.831** | +0.026 | **0.480** | 0.437 |
| `5_youban` | 0.753 | **0.776** | +0.023 | 0.366 | **0.378** |
| `6_siban` | 0.633 | **0.646** | +0.013 | **0.286** | 0.279 |
| **`7_yiwu`** *(small inclusions)* | 0.263 | **0.380** | **+0.117** | 0.0986 | **0.119** |
| `8_yahen` *(4 val imgs)* | **0.369** | 0.337 | -0.032 | **0.147** | 0.0947 |
| **`9_zhehen`** *(thin creases)* | 0.383 | **0.426** | **+0.043** | 0.170 | **0.181** |
| `10_yaozhed` | **0.914** | 0.851 | -0.063 | **0.506** | 0.476 |

## Exact `data.yaml` SHA-256 & Drive Artifacts

- `gc10_yolo11n_640_baseline`:
  - `data_yaml_sha256`: `a7177ad6716d30e7ed8a06326fb7e54f84b14adeff2e54b525f0c73f6418c216`
  - `best_weights`: `/content/drive/MyDrive/SteelVision-HX/experiments/gc10_yolo11n_640_baseline/weights/best.pt`
  - Exact metrics: `precision=0.651737`, `recall=0.677915`, `mAP50=0.691465`, `mAP50-95=0.377346`
- `neu_det_corrected_yolo11n_640_baseline`:
  - `data_yaml_sha256`: `8ed01b2f52e297386b9afa3599b2fe457b10a3cf012ca7941b80a98ce137099d`
  - `best_weights`: `/content/drive/MyDrive/SteelVision-HX/experiments/neu_det_corrected_yolo11n_640_baseline/weights/best.pt`
  - Exact metrics: `precision=0.696176`, `recall=0.743442`, `mAP50=0.770200`, `mAP50-95=0.443904`

## Per-Class Validation AP

### `gc10_det` (`val`: 413 images, 647 instances)

| Class | Images | Instances | `P` | `R` | `mAP50` | `mAP50-95` |
|---|---:|---:|---:|---:|---:|---:|
| `1_chongkong` | 64 | 64 | 0.932 | 0.953 | 0.974 | 0.577 |
| `2_hanfeng` | 93 | 93 | 0.896 | 1.000 | 0.975 | 0.529 |
| `3_yueyawan` | 37 | 38 | 0.678 | 0.943 | 0.847 | 0.612 |
| `4_shuiban` | 48 | 53 | 0.732 | 0.755 | 0.805 | 0.480 |
| `5_youban` | 55 | 115 | 0.695 | 0.678 | 0.753 | 0.366 |
| `6_siban` | 117 | 135 | 0.634 | 0.565 | 0.633 | 0.286 |
| `7_yiwu` | 42 | 84 | 0.402 | 0.240 | **0.263** | **0.0986** |
| `8_yahen` | 4 | 7 | 0.367 | 0.429 | **0.369** | **0.147** |
| `9_zhehen` | 15 | 24 | 0.448 | 0.306 | **0.383** | **0.170** |
| `10_yaozhed` | 34 | 34 | 0.733 | 0.912 | 0.914 | 0.506 |

### `neu_det_corrected` (`val`: 180 images, 441 instances)

| Class | Images | Instances | `P` | `R` | `mAP50` | `mAP50-95` |
|---|---:|---:|---:|---:|---:|---:|
| `crazing` | 30 | 70 | 0.552 | 0.429 | **0.494** | **0.192** |
| `inclusion` | 39 | 111 | 0.763 | 0.829 | 0.879 | 0.496 |
| `patches` | 33 | 99 | 0.825 | 0.909 | 0.929 | 0.646 |
| `pitted_surface` | 30 | 40 | 0.808 | 0.843 | 0.877 | 0.541 |
| `rolled-in_scale` | 30 | 65 | 0.534 | 0.523 | **0.529** | **0.255** |
| `scratches` | 30 | 56 | 0.695 | 0.929 | 0.914 | 0.533 |

## Key Engineering Insights

1. **Both baselines were still improving at Epoch 50** (no early stopping triggered; GC10-DET `mAP50-95` rose through epoch 50, NEU-DET-corrected through epoch 49).
2. **`7_yiwu` (`mAP50=0.263`), `8_yahen` (`0.369`), `9_zhehen` (`0.383`)** dominate GC10-DET error — classic small/low-contrast/under-represented defects hurt by `2048×1000 → 640` global downsampling and `15.96×` class imbalance (`8_yahen` has only 4 val images!).
3. **`crazing` (`mAP50=0.494`) and `rolled-in_scale` (`0.529`)** dominate NEU-DET-corrected error — fine micro-crack textures requiring higher resolution, stronger contrast/CLAHE-aware experiments, or P2 feature preservation.
4. Next experiments: held-out `test` evaluation, ONNX export size check, `gc10_det` higher-resolution (`imgsz=1024`, 100 ep) / tiled inference comparison, and `SteelLiteP2Detector` GPU smoke test.
