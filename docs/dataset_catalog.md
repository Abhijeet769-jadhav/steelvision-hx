# Dataset Catalog

> **Verification date:** `2026-12-27` (public web documentation inspected; no real archives downloaded locally during Phase 1).

| Field | Severstal | GC10-DET | NEU-DET (Roboflow) | SD-saliency-900 | SteelFlow-0.5 (Future) |
|---|---|---|---|---|---|
| **Official source** | https://www.kaggle.com/competitions/severstal-steel-defect-detection/data | https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets | https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263269/list/index.htm | https://www.kaggle.com/datasets/alex000kim/sdsaliency900 | Internal future conveyor data |
| **Selected source** | Official Kaggle competition | GitHub repo / mirror TBD (candidate: `lzhzj/gc10-det`) | https://universe.roboflow.com/neudet-kroft/neu-det-0gjxj/dataset/1 | Kaggle mirror | Not collected yet |
| **Version** | `competition-2019` | `v1-unverified-mirror` | `roboflow-v1` | `kaggle-alex000kim` | N/A |
| **Task** | Multi-class segmentation | Object detection | Object detection | Binary saliency segmentation | Multi-task + anomaly |
| **Annotation format** | RLE CSV (`order='F'`, 1-based) | Pascal VOC XML | COCO JSON (preferred export) | Binary masks | TBD (boxes/masks) |
| **Verified classes** | `ClassId` 1–4 (do not invent semantic names) | 10 pinyin classes (`1_chongkong` .. `10_yaozhe`) | Search snippet returned 5 classes (`scratches`, `patches`, `crazing`, `inclusion`, `pitted_surface`); verify whether `rolled-in_scale` is present | 3 categories (`inclusion`, `patches`, `scratches`) mapped to binary saliency | N/A |
| **Auth required** | Yes (Kaggle + accept rules) | No (varies by mirror) | Yes (`ROBOFLOW_API_KEY`) | Yes (Kaggle) | Internal |
| **Default enabled** | Yes | Yes | Yes | **No (disabled)** | N/A |
| **Known limitations** | No coil/batch metadata; `test_images/` unlabeled | Mirrors may differ in splits/labels; external image hosting | Possible resizing/pre-augmentation; class completeness unverified | License unknown; binary saliency != semantic classes | Does not exist yet |
