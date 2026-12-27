# SteelVision-HX — Phase 2.1 Execution Plan

**Goal:** Execute real-dataset acquisition and validation on permitted accessible data, run real annotation visualizations and tiling verification, document GitHub/Colab readiness honestly, and produce an evidence-backed Phase 3 training readiness gate.

## Steps

1. Audit current repo, Git, tests, lint, notebooks, storage (`C:` `8.30 GB`, `D:` `64.38 GB`), and credentials (`kaggle=False`, `roboflow=False`).
2. Record Phase 2.0 final verification in `docs/phase2_0_final_verification.md` (leave Phase 2.0 changes uncommitted for review).
3. Document GitHub private remote creation & Colab Git bootstrap instructions without inventing a username or pushing remotely.
4. Probe dataset access:
   - `neu_det` (`neudet-kroft/neu-det-0gjxj/1`): `BLOCKED_CREDENTIALS` (requires `ROBOFLOW_API_KEY`).
   - `severstal` (`severstal-steel-defect-detection`): `BLOCKED_CREDENTIALS` (requires Kaggle credentials + rule acceptance).
   - `sd_saliency` (`alex000kim/sdsaliency900`): `BLOCKED_LICENSE_ACCEPTANCE` (disabled by default; license unknown).
   - `gc10_det` (`https://huggingface.co/datasets/lzhzj/gc10-det`): public, non-gated, CC BY 4.0 mirror (~300 MB, COCO JSON export of Roboflow `gc10-det-zukta` v5; upstream GitHub repo license unstated — caveat documented).
5. Extend `gc10_det` adapter to handle COCO JSON (actual mirror layout) alongside Pascal VOC XML, acquire `lzhzj/gc10-det` into `D:\steelvision-data`, and execute the full real-data pipeline: inventory → unified manifest → integrity → duplicates → leakage → image/annotation stats → real visual overlays & distribution charts → real-image tiling (`256`, `512`, `640`, 20% overlap).
6. Produce `reports/data_quality/gc10_det/` bundle and `docs/training_readiness_gate.md`.
7. Run final `pytest`, `ruff`, `nbformat`, and security/large-file scans.
