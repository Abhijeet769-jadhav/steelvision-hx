# Dataset Catalog (Phase 3.0 — Verified `2026-12-27`)

| ID | Source | License Listed | Format | Auth | Verified Locally | Notes |
|---|---|---|---|---|---|---|
| `severstal` | [Kaggle competition](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data) | Kaggle Competition Rules | RLE CSV (`order='F'`) | Yes + rules | No (`BLOCKED`) | Primary segmentation dataset |
| `gc10_det` | [HF `lzhzj/gc10-det`](https://huggingface.co/datasets/lzhzj/gc10-det) (upstream: [GitHub](https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets)) | Mirror: CC BY 4.0; upstream: None | COCO JSON / VOC XML | No | **Yes** (`2,294` imgs, `3,564` boxes, `2048×1000` RGB) | `train=2,065`→`1,652/413`, `test=229`; class 10 = `10_yaozhed`; only 2 normal imgs |
| `neu_det` | [Roboflow `neudet-kroft/neu-det-0gjxj/1`](https://universe.roboflow.com/neudet-kroft/neu-det-0gjxj/dataset/1) | CC BY 4.0 (Roboflow) | COCO JSON | `ROBOFLOW_API_KEY` | No (`BLOCKED`) | Exact requested Roboflow export; never silently substituted |
| `neu_det_corrected` | [HF `KeenForgeAI/NEU-DET-corrected`](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected) (DOI `10.57967/hf/10536`) | Mods CC BY 4.0; upstream unstated | VOC XML + YOLO + `ImageSets` | No | **Yes** (`1,797` imgs, `4,177` boxes, `200×200`) | Distinct cleaned public mirror (`train=1,437`, `val=180`, `test=180`); all 6 classes incl. `rolled-in_scale` |
| `sd_saliency` | [Kaggle `alex000kim/sdsaliency900`](https://www.kaggle.com/datasets/alex000kim/sdsaliency900) | Unknown | Binary saliency | Yes | No (`DISABLED`) | Disabled by default |
| `kolektor_sdd` | [ViCoS Lab](https://www.vicos.si/resources/kolektorsdd/) | **CC BY-NC-SA 4.0** | Binary masks / boxes | No | No (registered) | `399` imgs (`52` defective, `347` normal) — strong future anomaly candidate |
| `kolektor_sdd2` | [ViCoS Lab](https://www.vicos.si/resources/kolektorsdd2/) ([zip ~813 MB](https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip)) | **CC BY-NC-SA 4.0** | Binary masks | No | No (registered) | Small/low-contrast defects + normal surfaces |
| `neu_seg` | [HF `Adamscc/NEU_Seg-main`](https://huggingface.co/datasets/Adamscc/NEU_Seg-main) | Unknown | Tar archive / masks | No | No (`DISABLED`) | Disabled pending license & archive review |
| `rsdds` | [GitHub `neu-rail-rsdds/rsdds`](https://github.com/neu-rail-rsdds/rsdds) | Academic / non-commercial | Masks | No | No (`DISABLED`) | Rail surface domain; disabled pending mirror verification |
