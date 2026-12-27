# Phase 2.1 Completion Report

**Date:** `2026-12-27`  
**Phase 2.1 Status:** **`PARTIAL`** — real-data acquisition, unified manifest, full integrity/quality/leakage reporting, real visual annotation inspection, and real-image tiling verification **EXECUTED AND PASSED** on **`gc10_det`** (`lzhzj/gc10-det` v5, `2,294` images, `3,564` boxes). Blocked datasets (`neu_det`, `severstal`, `sd_saliency`) and live Google Colab GPU execution remain **`BLOCKED` / `NOT_EXECUTED`**.  
**Training Readiness Verdict:** **`PARTIALLY READY`** (see [docs/training_readiness_gate.md](training_readiness_gate.md)).

## Key Achievements

- Audited Phase 2.0 implementation (`docs/phase2_0_final_verification.md`) — zero regressions.
- Extended `src/steelvision/data/adapters/gc10_det.py` to support the actual Hugging Face mirror COCO JSON format (alongside Pascal VOC XML) with Roboflow `.rf.<hash>` parent-ID normalization.
- Installed `matplotlib 3.11.2` locally on Python `3.13.2` and generated real distribution charts, tiling grids, reconstruction comparisons, and 6 bounding-box sample overlays.
- Acquired real `lzhzj/gc10-det` (`2,299` files, `299.2 MB`, `0` failures) to `D:\steelvision-data` (`C:` untouched).
- Executed full real-data pipeline (`build_manifest.py` → `generate_data_report.py` → visual overlays → tiling verification across `256`, `512`, `640` with `20%` overlap) and saved execution metadata to `D:\steelvision-data\reports\execution\gc10_det_phase2_1_execution.json`.
- Caught real data nuances: mirror spells class 10 as `10_yaozhed` (not `10_yaozhe`), `train=2,065`/`test=229` (no `val` split), `15.957×` class imbalance, `2` normal images, dark off-sheet regions on edge frames, and `retained_annotation_ratio > 1.0` under overlapping tiling.

## GitHub Remote Setup (Manual — Do Not Auto-Push)

```powershell
# After creating a private GitHub repository named steelvision-hx:
git remote add origin https://github.com/<your-username>/steelvision-hx.git
git push -u origin main
```

## Remaining Blockers

- Missing `ROBOFLOW_API_KEY` (`neu_det`) and Kaggle credentials / rule acceptance (`severstal`).
- `sd_saliency` disabled by default (unknown license).
- GC10-DET upstream GitHub repo license unstated (`lzhzj/gc10-det` mirror lists CC BY 4.0).
- No live Google Colab / Drive / CUDA GPU session executed yet.
