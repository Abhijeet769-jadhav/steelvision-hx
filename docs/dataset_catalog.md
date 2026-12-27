# Dataset Catalog

> **Verification date:** `2026-12-27` (`gc10_det` mirror downloaded & verified locally on `D:\steelvision-data`; other datasets inspected via public docs only).

| Field | Severstal | GC10-DET (`lzhzj/gc10-det`) | NEU-DET (Roboflow) | SD-saliency-900 | SteelFlow-0.5 (Future) |
|---|---|---|---|---|---|
| **Official source** | https://www.kaggle.com/competitions/severstal-steel-defect-detection/data | https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets | https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263269/list/index.htm | https://www.kaggle.com/datasets/alex000kim/sdsaliency900 | Internal future conveyor data |
| **Selected source** | Official Kaggle competition | https://huggingface.co/datasets/lzhzj/gc10-det (Roboflow v5 CC BY 4.0 mirror) | https://universe.roboflow.com/neudet-kroft/neu-det-0gjxj/dataset/1 | Kaggle mirror | Not collected yet |
| **Version** | `competition-2019` | `hf-lzhzj-v5` (**VERIFIED**) | `roboflow-v1` | `kaggle-alex000kim` | N/A |
| **Task** | Multi-class segmentation | Object detection | Object detection | Binary saliency segmentation | Multi-task + anomaly |
| **Annotation format** | RLE CSV (`order='F'`, 1-based) | **COCO JSON** (mirror) / VOC XML (upstream) | COCO JSON (preferred export) | Binary masks | TBD |
| **Verified counts/classes** | `ClassId` 1–4 (unverified locally) | **2,294 images (`train=2,065`, `test=229`), 3,564 boxes, `2048×1000` RGB, 10 classes incl. `10_yaozhed`** | Unverified locally (`ROBOFLOW_API_KEY` needed) | Unverified locally (disabled) | N/A |
| **Auth required** | Yes (Kaggle + accept rules) | **No** (public non-gated HF mirror) | Yes (`ROBOFLOW_API_KEY`) | Yes (Kaggle) | Internal |
| **Default enabled** | Yes | Yes | Yes | **No (disabled)** | N/A |
| **Known limitations** | No coil/batch metadata; `test_images/` unlabeled | No `val` split; `15.96×` class imbalance; missing `group_id`; upstream repo license unstated | Possible resizing/pre-augmentation | License unknown; binary saliency != semantic | Does not exist yet |
