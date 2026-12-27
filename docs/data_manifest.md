# Unified Dataset Manifest (`schema_version = "1.0"`)

All supported datasets serialize to the same normalized `ManifestRecord` schema in JSONL (canonical) and CSV (tabular summary), written atomically via temp file + `os.replace`.

## Core Fields

| Field | Type | Description |
|---|---|---|
| `schema_version` | `str` | Always `"1.0"` |
| `dataset_id` | `str` | Registry identifier (`severstal`, `gc10_det`, `neu_det`, `sd_saliency`) |
| `dataset_version` | `str` | Tracked dataset version string |
| `sample_id` | `str` | Stable unique identifier (`<dataset_id>:<id>`) |
| `source_image_id` | `str` | Original filename or image ID |
| `parent_image_id` | `str \| None` | Parent image for derivative/tiled lineage |
| `group_id` | `str \| None` | Production coil/batch/session ID when available (never fabricated) |
| `relative_image_path` | `str` | Normalized POSIX relative path (blocks absolute paths & `..`) |
| `relative_annotation_path` | `str \| None` | Normalized POSIX relative path to annotation file |
| `width`, `height`, `channels` | `int \| None` | Verified image dimensions (when inspected) |
| `file_size_bytes` | `int \| None` | File size in bytes |
| `sha256`, `annotation_sha256` | `str \| None` | Optional streaming SHA-256 hex digests |
| `annotation_type` | `str \| None` | `rle_segmentation`, `bbox_pascal_voc`, `bbox_coco`, or `binary_saliency_mask` |
| `class_ids`, `class_names` | `list` | Preserved source class IDs and names (never invented) |
| `annotation_count` | `int` | Count of boxes/RLEs/masks attached to the sample |
| `has_defect` | `bool \| None` | `True`/`False` when known, `None` when unknown |
| `official_split` | `str \| None` | Original dataset split (`train`, `val`, `test`) preserved verbatim |
| `assigned_split`, `split` | `str \| None` | Effective split assigned by leakage-aware splitter |
| `augmentation_status` | `str` | `raw_original` or `unknown` (never inferred without evidence) |
| `source_domain` | `str \| None` | Domain identifier for cross-domain tracking |
| `license_reference`, `license_status` | `str` | Tracked license text and verification status |
| `validation_status` | `str` | `pending`, `valid`, `warning`, or `error` |
| `warnings` | `list[str]` | Machine-readable warning codes |

## Supported Adapters (`src/steelvision/data/adapters/`)

- `severstal.py` — RLE CSV (`ImageId_ClassId, EncodedPixels` or `ImageId, ClassId, EncodedPixels`), optional RLE decoding validation.
- `gc10_det.py` — Pascal VOC XML bounding boxes, verbatim pinyin class names, duplicate/out-of-bounds/missing checks.
- `neu_det.py` — Auto-detects COCO JSON (`_annotations.coco.json`) or Pascal VOC XML; preserves official splits; warns if class count != 6.
- `sd_saliency.py` — Disabled by default; requires `allow_disabled=True`; warns that binary saliency != semantic defect labels.

## Leakage-Prevention Split Hierarchy

`assign_group_splits()` preserves official splits when present, and otherwise transitively unions records sharing any of:
1. `group_id`
2. `parent_image_id`
3. `source_image_id`
4. `sha256` checksum

## Validation Scope Definitions

- **In-dataset validation:** Split within one public dataset (cannot detect camera/line shift).
- **Cross-dataset validation:** Train on one public dataset (e.g., Severstal), evaluate on another (e.g., GC10-DET/NEU-DET).
- **Cross-domain generalization:** Evaluation across distinct steel grades, lighting, optics, or mills.
- **Independent industrial deployment validation:** Physical validation on the target conveyor rig with calibrated optics (required before claiming 0.5 mm defect detection).

## CLI Usage

```powershell
python scripts/build_manifest.py --dataset severstal --root <extracted-dir> --inspect-images --compute-sha256
```
