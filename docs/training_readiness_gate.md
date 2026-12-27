# Phase 3 Training Readiness Gate

**Evaluation Date:** `2026-12-27`  
**Verdict:** **`PARTIALLY READY`** *(ready for controlled GC10-DET baseline detection experiments **after** creating a train/val split from `train`, verifying upstream commercial license rights if used commercially, and running Colab GPU bootstrap; **NOT** yet ready for Severstal segmentation or uncalibrated 0.5 mm industrial claims.)*

## Readiness Criteria Evaluation

| Criterion | Status | Observed Evidence |
|---|---|---|
| At least one real dataset acquired | `PASS` | `gc10_det` (`lzhzj/gc10-det` v5): `2,299` files, `299.2 MB`, `0` failures on `D:\steelvision-data` |
| At least one real dataset verified | `PASS` | `2,294` images decoded, `0` corrupt, `0` empty, `0` near-constant, `0` duplicate SHA-256 |
| Unified manifest generated from real files | `PASS` | `D:\steelvision-data\manifests\gc10_det\manifest.jsonl` (`0` schema issues, SHA-256 `61d4a7ae...`) |
| Annotation overlays visually inspected | `PASS` | Real `6_siban` & `9_zhehen` overlays inspected visually; boxes align accurately with defects |
| Image and annotation integrity checked | `PASS` | `3,564` COCO bounding boxes, `0` invalid/out-of-bounds/missing errors |
| Leakage audit executed | `WARNING` | `0` observed parent/SHA-256 leaks across `train`/`test`; `2,294` missing coil/batch `group_id` |
| Unknown provenance documented | `PASS` | Missing `group_id` reported explicitly as `WARNING` (not `PASS`) |
| Tiling verified on real images | `PASS` | 20 real `2048×1000` images tested at `256`, `512`, `640` (`20%` overlap), `MAE=0.0`, `0` invalid boxes |
| Mask reconstruction verified | `PASS` (synthetic) / `NOT_EXECUTED` (real) | Real Severstal masks blocked by missing Kaggle credentials |
| Colab environment executed | `NOT_EXECUTED` | Local Windows CPU session only |
| Dependencies reproducible | `PASS` | Core + `matplotlib 3.11.2` + `ruff 0.17.8` tested on Python `3.13.2`; `.[colab]` extra defined |
| Dataset licensing reviewed | `WARNING` | Mirror lists CC BY 4.0; upstream GitHub repo lists `license: None` |
| No credentials committed | `PASS` | Security/binary scan clean |
| All critical tests passing | `PASS` | `pytest`, `ruff`, `nbformat` verified in final check |

## Exact Remaining Blockers for Full Phase 3

1. **No `val` split in GC10-DET mirror** (`train=2,065`, `test=229`, `val=0`) — carve a deterministic grouped `val` split out of `train` before model training.
2. **No live Google Colab GPU execution** (CUDA unavailable locally).
3. **`neu_det` and `severstal` blocked** by missing `ROBOFLOW_API_KEY` / Kaggle credentials & rule acceptance.
4. **Commercial license verification pending** for GC10-DET upstream terms.
5. **Class imbalance (`15.96×`)** in GC10-DET (`6_siban=734` vs `8_yahen=46`) and mirror class spelling `10_yaozhed`.
