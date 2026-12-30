# Verified Colab T4 Baseline & Held-Out Test Results

> **Important:** Validation and held-out `test` metrics are kept strictly separated below. All metrics were **directly observed** on a live Google Colab **Tesla T4 (`14,913 MiB` VRAM)** (`Python 3.13.18`, `torch 2.14.1+cu130`, `Ultralytics 8.4.263` for initial 640 training / `8.4.264` for resumed 1024 training and held-out `test` eval, commit `c193c78fb6a39f0c198c3f6d5dc5e8980158fd0b`). Held-out `test` sets (`gc10_det`: `229`, `neu_det_corrected`: `180`) were **never** used for training or model selection.
>
> **License note:** `yolo11n` uses Ultralytics **AGPL-3.0** dual licensing (requires Enterprise License for proprietary commercial/edge use).
> **Physical claim boundary:** These metrics do **not** validate 0.5 mm physical defect detection.

## 1. Summary Comparison (Validation Split)

| Experiment | Dataset | Model | `imgsz` | Epochs | Batch | Time | Params (fused) | Weights | Latency (T4/img) | `P` | `R` | `mAP50` | `mAP50-95` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gc10_yolo11n_smoke_5ep` | `gc10_det` | `yolo11n` | 640 | 5 | 16 | 0.053 h | 2,599,238 | 5.5 MB | — | 0.573 | 0.521 | 0.530 | 0.264 |
| `gc10_yolo11n_640_baseline` | `gc10_det` | `yolo11n` | 640 | 50 | 16 | 0.527 h | 2,599,238 | 5.5 MB | 1.5 ms inf (3.7 ms total) | 0.652 | **0.678** | 0.691 | **0.377** |
| `gc10_yolo11n_1024_100ep` *(resumed ep 51→81, best ep 61)* | `gc10_det` | `yolo11n` | 1024 | 81 (early stop, best 61) | 8 | ~0.576 h (ep 51–81) | 2,599,238 | 5.5 MB | 4.2 ms inf (7.5 ms total) | **0.730** | 0.674 | **0.706** | 0.374 |
| `neu_det_corrected_yolo11n_640_baseline` | `neu_det_corrected` | `yolo11n` | 640 | 50 | 32 | 0.268 h | 2,598,266 | 5.5 MB | 2.2 ms inf (4.3 ms total) | 0.696 | 0.743 | 0.770 | 0.444 |
| `neu_det_corrected_yolo11s_640_ft` *(120 ep, AdamW, cos_lr, flipud)* | `neu_det_corrected` | `yolo11s` | 640 | 120 | 16 | 0.969 h | 9,415,122 | 19.2 MB | 4.0 ms inf (7.4 ms total) | 0.692 | **0.767** | **0.774** | **0.448** |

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

## 2. Held-Out `test` Evaluation & ONNX Export (`Ultralytics 8.4.264`, `onnx 1.24.0`, opset 18)

*(Evaluated on Colab Tesla T4; ONNX graphs exported on CPU with `simplify=True`, `355 → 320` nodes, FP32. Artifacts saved under `/content/drive/MyDrive/SteelVision-HX/experiments/test_eval_summary/` and each run's `weights/best.onnx`.)*

| Experiment | Split (`imgs` / `inst`) | `imgsz` | GFLOPs | `.pt` MB | `.onnx` MB (output shape) | Eval Speed (T4/img) | `P` | `R` | `mAP50` | `mAP50-95` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gc10_yolo11n_640_baseline` | `test` (229 / 358) | 640 | 6.4 | 5.230 | 10.094 `(1, 14, 8400)` | 4.1 ms inf (7.9 ms total) | **0.657** | 0.740 | **0.732** | **0.362** |
| `gc10_yolo11n_1024_100ep` | `test` (229 / 358) | 1024 | 16.8 | 5.273 | 10.244 `(1, 14, 21504)` | 6.0 ms inf (11.2 ms total) | 0.582 | **0.763** | 0.689 | 0.320 |
| `neu_det_corrected_yolo11n_640_baseline` | `test` (180 / 420) | 640 | 6.4 | 5.253 | 10.090 `(1, 10, 8400)` | 4.6 ms inf (7.4 ms total) | 0.680 | 0.736 | 0.762 | 0.440 |
| `neu_det_corrected_yolo11s_640_ft` *(std)* | `test` (180 / 420) | 640 | 21.4 | 19.2 | — | 9.7 ms inf (14.1 ms total) | **0.711** | 0.718 | 0.765 | 0.434 |
| `neu_det_corrected_yolo11s_640_ft` *(TTA)* | `test` (180 / 420) | 640 | 21.4 | 19.2 | — | 22.6 ms inf (25.3 ms total) | 0.672 | **0.754** | **0.769** | **0.450** |

Exact held-out `test` metrics:
- `gc10_yolo11n_640_baseline`: `P=0.657460`, `R=0.740008`, `mAP50=0.732185`, `mAP50-95=0.361564`, `speed_ms={pre: 1.562, inf: 4.100, loss: 0.001, post: 2.254}`
- `gc10_yolo11n_1024_100ep`: `P=0.582012`, `R=0.763042`, `mAP50=0.688791`, `mAP50-95=0.320028`, `speed_ms={pre: 3.549, inf: 6.039, loss: 0.002, post: 1.571}`
- `neu_det_corrected_yolo11n_640_baseline`: `P=0.679709`, `R=0.735535`, `mAP50=0.761642`, `mAP50-95=0.439851`, `speed_ms={pre: 1.643, inf: 4.607, loss: 0.002, post: 1.101}`

### Operating-Point Detection Accuracy (`conf=0.25`, `IoU=0.50`, `Ultralytics 8.4.267` Re-Verification)

*(Re-verified on held-out `test` splits; `mAP50`/`mAP50-95`/`P`/`R` matched the initial evaluation to 4 decimal places. Because public `test` splits have `0` defect-free background images, clean-steel false-positive rate cannot be measured here. Shareable visual bundle saved on Google Drive: `/content/drive/MyDrive/SteelVision-HX/showcase_outputs/steelvision_demo_pack.zip`, `9.9 MB`.)*

| Experiment | Macro `F1` (`2·P·R/(P+R)`) | `TP` | `FP` | `FN` | `P@0.25` | `R@0.25` | `F1@0.25` | `DetAcc = TP/(TP+FP+FN)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gc10_yolo11n_640_baseline` | 0.6963 | **242** | **78** | **116** | **0.7562** | **0.6760** | **0.7139** | **0.5550** |
| `gc10_yolo11n_1024_100ep` | 0.6603 | 232 | 99 | 126 | 0.7009 | 0.6480 | 0.6734 | 0.5077 |
| `neu_det_corrected_yolo11n_640_baseline` | 0.7065 | 301 | 124 | 119 | 0.7082 | 0.7167 | 0.7124 | 0.5533 |

### Per-Class Held-Out `test` AP — `gc10_det` (`229` images, `358` instances)

| Class | Images | Instances | `640` `mAP50` | `1024` `mAP50` | `Δ mAP50` | `640` `mAP50-95` | `1024` `mAP50-95` | `Δ mAP50-95` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_chongkong` | 36 | 36 | 0.970 | **0.989** | +0.018 | 0.507 | **0.565** | +0.058 |
| `2_hanfeng` | 41 | 41 | 0.962 | **0.975** | +0.012 | 0.488 | **0.502** | +0.014 |
| `3_yueyawan` | 14 | 14 | 0.976 | **0.985** | +0.009 | 0.566 | **0.582** | +0.017 |
| `4_shuiban` | 60 | 70 | 0.808 | **0.822** | +0.014 | **0.437** | 0.414 | -0.023 |
| `5_youban` | 23 | 46 | **0.630** | 0.608 | -0.021 | **0.341** | 0.324 | -0.017 |
| `6_siban` | 70 | 91 | **0.587** | 0.544 | -0.043 | **0.245** | 0.195 | -0.049 |
| `7_yiwu` *(small inclusions)* | 28 | 36 | 0.315 | **0.345** | +0.030 | 0.086 | **0.102** | +0.016 |
| `8_yahen` | 12 | 21 | **0.321** | 0.286 | -0.035 | **0.142** | 0.093 | -0.049 |
| `9_zhehen` *(only 2 inst!)* | 2 | 2 | **0.752** | 0.333 | **-0.419** | 0.105 | **0.123** | +0.019 |
| `10_yaozhed` *(only 1 inst!)* | 1 | 1 | 1.000 | 1.000 | 0.000 | **0.700** | 0.300 | **-0.400** |
| **Mean (`N ≥ 10`, 8 classes)** | — | 355 | **0.696** | 0.694 | -0.002 | **0.351** | 0.347 | -0.004 |

### Per-Class Held-Out `test` AP — `neu_det_corrected` (`180` images, `420` instances)

| Class | Images | Instances | `11n` `mAP50` (`50-95`) | `11s std` `mAP50` (`50-95`) | `11s TTA` `mAP50` (`50-95`) |
|---|---:|---:|---:|---:|---:|
| `crazing` | 30 | 64 | **0.439** (`0.166`) | 0.424 (`0.132`) | 0.406 (`0.145`) |
| `inclusion` | 40 | 109 | 0.826 (`0.449`) | 0.825 (**`0.464`**) | **0.848** (`0.452`) |
| `patches` | 35 | 79 | 0.890 (`0.622`) | 0.915 (`0.617`) | **0.920** (**`0.623`**) |
| `pitted_surface` | 30 | 44 | **0.826** (`0.512`) | 0.810 (`0.547`) | 0.795 (**`0.576`**) |
| `rolled-in_scale` | 30 | 72 | 0.648 (`0.303`) | 0.680 (`0.316`) | **0.707** (**`0.322`**) |
| `scratches` | 30 | 52 | **0.941** (**`0.586`**) | 0.935 (`0.527`) | **0.941** (`0.582`) |
| **Mean (5 classes excl. `crazing`)** | — | 356 | 0.826 | 0.833 | **0.842** |

## 3. Exact `data.yaml` SHA-256 & Drive Artifacts

- `gc10_yolo11n_640_baseline`:
  - `data_yaml_sha256`: `a7177ad6716d30e7ed8a06326fb7e54f84b14adeff2e54b525f0c73f6418c216`
  - `best_weights`: `/content/drive/MyDrive/SteelVision-HX/experiments/gc10_yolo11n_640_baseline/weights/best.pt`
  - Exact `val` metrics: `precision=0.651737`, `recall=0.677915`, `mAP50=0.691465`, `mAP50-95=0.377346`
- `gc10_yolo11n_1024_100ep`:
  - `best_weights`: `/content/drive/MyDrive/SteelVision-HX/experiments/gc10_yolo11n_1024_100ep/weights/best.pt`
  - Exact `val` metrics: `precision=0.730485`, `recall=0.673554`, `mAP50=0.705628`, `mAP50-95=0.374163`
- `neu_det_corrected_yolo11n_640_baseline`:
  - `data_yaml_sha256`: `8ed01b2f52e297386b9afa3599b2fe457b10a3cf012ca7941b80a98ce137099d`
  - `best_weights`: `/content/drive/MyDrive/SteelVision-HX/experiments/neu_det_corrected_yolo11n_640_baseline/weights/best.pt`
  - Exact `val` metrics: `precision=0.696176`, `recall=0.743442`, `mAP50=0.770200`, `mAP50-95=0.443904`
- `neu_det_corrected_yolo11s_640_ft`:
  - `best_weights`: `/content/drive/MyDrive/SteelVision-HX/experiments/neu_det_corrected_yolo11s_640_ft/weights/best.pt` (`19.2 MB`, `val_best_conf=0.223`)
  - Exact `val` metrics: `mAP50=0.7735`, `mAP50-95=0.4481`; `test` std: `P=0.7113`, `R=0.7181`, `mAP50=0.7650`, `mAP50-95=0.4339`; `test` TTA: `P=0.6716`, `R=0.7543`, `mAP50=0.7694`, `mAP50-95=0.4501`
  - **Overfitting diagnostic:** Peaked at epoch ~101 (`val mAP50=0.773, mAP50-95=0.448`), then degraded immediately when mosaic closed at epoch 106 (`0.771 → 0.756`, `mAP50-95: 0.446 → 0.435`). Scaling `2.6M → 9.4M` params gave only `+0.0034` `mAP50` — confirming a `crazing`/label-granularity data ceiling rather than a model-capacity bottleneck.

## 4. Per-Class Validation AP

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

## 5. Key Engineering Insights

1. **`gc10_det` official `test` split suffers severe tiny-sample variance:** `9_zhehen` has only **2** test instances and `10_yaozhed` has only **1** test instance. Single-class swings on those two classes explain **96.6%** (`-0.0419` of `-0.0434`) of the `1024` vs `640` macro `mAP50` drop and **96.3%** (`-0.0400` of `-0.0415`) of the `mAP50-95` drop. Across the 8 classes with `N ≥ 10` instances, `640` and `1024` are effectively tied (`mAP50`: `0.696` vs `0.694`; `mAP50-95`: `0.351` vs `0.347`).
2. **`1024` specifically helped small-inclusion recall (`7_yiwu`):** on `test`, `7_yiwu` recall jumped `0.335 → 0.611` (`+0.276`, `mAP50`: `0.315 → 0.345`), and `1_chongkong`, `2_hanfeng`, `3_yueyawan`, `4_shuiban` all edged up — at `2.6×` compute (`16.8` vs `6.4` GFLOPs) and lower overall `test` precision (`0.657 → 0.582`).
3. **`neu_det_corrected` generalized cleanly:** `val → test` `mAP50` changed `0.770 → 0.762` (`-0.008`) and `mAP50-95` `0.444 → 0.440` (`-0.004`). `crazing` (`0.439` test `mAP50`) remains the hardest class; `rolled-in_scale` improved (`0.529 val → 0.648 test`).
4. **ONNX artifacts are edge-sized (`~10.1–10.2 MB` FP32 simplified, opset 18):** FP16/INT8 export can further halve/quarter size once edge target hardware is fixed (still subject to Ultralytics AGPL-3.0 licensing unless using `SteelLiteP2Detector` or an Enterprise License).
5. **Next experiments:** `SteelLiteP2Detector` 5-epoch T4 smoke test (non-AGPL PyTorch-native P2 head), Baseline B overlapping `512×512` tiled training + NMS-merged inference on `gc10_det`, and 5-fold stratified group CV on `gc10_det` (keeping official `test` untouched as a reporting anchor) to reduce `9_zhehen`/`10_yaozhed` variance.
