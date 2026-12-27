"""Dataset-specific class taxonomies, safe YOLO conversion, and grouped train/val splitting."""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from steelvision.data.adapters.gc10_det import (
    _extract_gc10_parent_id,
    _parse_coco_file,
    parse_pascal_voc_xml,
)
from steelvision.data.integrity import check_split_leakage
from steelvision.data.schemas import BoundingBox, ManifestRecord
from steelvision.data.split import _UnionFind
from steelvision.utils.hashing import file_sha256
from steelvision.utils.reproducibility import utc_now_iso

# Separate immutable taxonomies per dataset — NEVER blindly merge incompatible defect classes.
DATASET_TAXONOMIES: dict[str, dict[int, str]] = {
    "gc10_det": {
        0: "1_chongkong",
        1: "2_hanfeng",
        2: "3_yueyawan",
        3: "4_shuiban",
        4: "5_youban",
        5: "6_siban",
        6: "7_yiwu",
        7: "8_yahen",
        8: "9_zhehen",
        9: "10_yaozhed",  # Exact observed spelling in verified lzhzj/gc10-det v5 mirror
    },
    "neu_det_corrected": {
        0: "crazing",
        1: "inclusion",
        2: "patches",
        3: "pitted_surface",
        4: "rolled-in_scale",
        5: "scratches",
    },
    "severstal": {
        0: "class_1",
        1: "class_2",
        2: "class_3",
        3: "class_4",
    },
}


def get_taxonomy(dataset_id: str) -> dict[int, str]:
    """Return a copy of the registered class taxonomy for ``dataset_id``."""
    if dataset_id not in DATASET_TAXONOMIES:
        raise KeyError(
            f"No taxonomy registered for '{dataset_id}'. Available: {sorted(DATASET_TAXONOMIES)}"
        )
    return dict(DATASET_TAXONOMIES[dataset_id])


def compute_class_weights(class_counts: dict[str, int], *, power: float = 0.5) -> dict[str, float]:
    """Compute tempered inverse-frequency class weights normalized to mean 1.0."""
    positive = {k: v for k, v in class_counts.items() if v > 0}
    if not positive:
        return {}
    total = float(sum(positive.values()))
    raw = {k: (total / v) ** power for k, v in positive.items()}
    mean_w = sum(raw.values()) / len(raw)
    return {k: round(v / mean_w, 4) for k, v in sorted(raw.items())}


def compute_image_sampling_weights(
    records: list[ManifestRecord],
    class_weights: dict[str, float],
    *,
    normal_weight: float = 1.0,
) -> list[float]:
    """Assign each training image a defect-aware sampling weight (max class weight)."""
    weights: list[float] = []
    for rec in records:
        if not rec.class_names:
            weights.append(float(normal_weight))
            continue
        w = max(class_weights.get(name, 1.0) for name in rec.class_names)
        weights.append(round(float(w), 4))
    return weights


def box_to_yolo_line(
    class_idx: int,
    box: BoundingBox,
    img_width: int,
    img_height: int,
) -> str:
    """Convert pixel ``BoundingBox`` to normalized YOLO line ``cls cx cy w h`` (clamped to [0, 1])."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")
    x0 = max(0.0, min(float(img_width), box.x_min))
    y0 = max(0.0, min(float(img_height), box.y_min))
    x1 = max(0.0, min(float(img_width), box.x_max))
    y1 = max(0.0, min(float(img_height), box.y_max))
    bw = x1 - x0
    bh = y1 - y0
    if bw <= 0 or bh <= 0:
        raise ValueError(f"Degenerate box after clipping: {box}")
    cx = (x0 + x1) / (2.0 * img_width)
    cy = (y0 + y1) / (2.0 * img_height)
    nw = bw / img_width
    nh = bh / img_height
    return f"{class_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def create_train_val_split_preserving_test(
    records: list[ManifestRecord],
    *,
    val_ratio: float = 0.20,
    seed: int = 42,
    dataset_id: str = "gc10_det",
) -> dict[str, Any]:
    """Preserve official ``test`` records untouched and split ``train`` into grouped train/val.

    Uses union-find across ``group_id``, ``parent_image_id``, ``source_image_id``, and ``sha256``
    so duplicates or derivatives never cross train/val. Never uses test data for selection.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    train_pool = [r for r in records if (r.official_split or r.split) == "train"]
    test_pool = [r for r in records if (r.official_split or r.split) == "test"]
    other_val = [r for r in records if (r.official_split or r.split) == "val"]
    if other_val:
        raise ValueError(
            "Dataset already contains an official 'val' split; preserve it instead of re-splitting."
        )

    uf = _UnionFind([r.sample_id for r in train_pool])
    key_owner: dict[str, str] = {}
    for rec in train_pool:
        keys = [f"source:{rec.source_image_id}"]
        if rec.group_id:
            keys.append(f"group:{rec.group_id}")
        if rec.parent_image_id:
            keys.append(f"parent:{rec.parent_image_id}")
        if rec.sha256:
            keys.append(f"sha256:{rec.sha256}")
        for key in keys:
            if key in key_owner:
                uf.union(rec.sample_id, key_owner[key])
            else:
                key_owner[key] = rec.sample_id

    groups: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in train_pool:
        groups[uf.find(rec.sample_id)].append(rec)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_val_groups = max(1, int(round(len(group_keys) * val_ratio))) if len(group_keys) >= 2 else 0
    val_group_set = set(group_keys[:n_val_groups])

    assignments: dict[str, str] = {}
    counts: Counter[str] = Counter()
    class_dist: dict[str, Counter[str]] = defaultdict(Counter)

    for gkey, items in groups.items():
        target = "val" if gkey in val_group_set else "train"
        for rec in items:
            rec.split = target
            rec.assigned_split = target
            assignments[rec.sample_id] = target
            counts[target] += 1
            for cname in rec.class_names:
                class_dist[target][cname] += 1

    for rec in test_pool:
        rec.split = "test"
        rec.assigned_split = "test"
        assignments[rec.sample_id] = "test"
        counts["test"] += 1
        for cname in rec.class_names:
            class_dist["test"][cname] += 1

    leakage = check_split_leakage(records)
    missing_group_id = sum(1 for r in records if not r.group_id)
    warnings: list[str] = []
    if missing_group_id > 0:
        warnings.append(
            f"{missing_group_id}/{len(records)} records lack coil/batch/session group_id; "
            "parent_image_id + sha256 grouping cannot guarantee production-domain independence."
        )
    for k, v in leakage.items():
        if v:
            warnings.append(f"LEAKAGE DETECTED in {k}: {len(v)} shared keys.")

    return {
        "dataset_id": dataset_id,
        "seed": seed,
        "val_ratio_of_train_pool": val_ratio,
        "created_at_utc": utc_now_iso(),
        "split_counts": dict(sorted(counts.items())),
        "class_distributions": {k: dict(sorted(v.items())) for k, v in sorted(class_dist.items())},
        "leakage": leakage,
        "missing_group_id_count": missing_group_id,
        "warnings": warnings,
        "assignments": assignments,
    }


def export_gc10_coco_to_yolo(
    extracted_dir: str | Path,
    output_dir: str | Path,
    split_assignments: dict[str, str],
    *,
    copy_images: bool = True,
) -> dict[str, Any]:
    """Export verified GC10-DET COCO mirror into YOLO directory layout + ``data.yaml``."""
    src_root = Path(extracted_dir).resolve()
    out_root = Path(output_dir).resolve()
    taxonomy = get_taxonomy("gc10_det")
    name_to_idx = {name: idx for idx, name in taxonomy.items()}

    for sp in ("train", "val", "test"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    box_counts: Counter[str] = Counter()
    skipped_boxes = 0

    for coco_name in ("train", "test"):
        coco_path = src_root / coco_name / "_annotations.coco.json"
        if not coco_path.is_file():
            continue
        parsed = _parse_coco_file(coco_path)
        for img_id, img_meta in sorted(parsed["images"].items()):
            fname = str(img_meta["file_name"])
            sample_id = f"gc10_det:{coco_name}:{Path(fname).stem}"
            target_split = split_assignments.get(sample_id, coco_name)
            src_img = src_root / coco_name / fname
            if not src_img.is_file():
                continue
            dst_img = out_root / "images" / target_split / fname
            dst_lbl = out_root / "labels" / target_split / f"{Path(fname).stem}.txt"
            if copy_images and not dst_img.exists():
                shutil.copy2(src_img, dst_img)
            w = int(img_meta.get("width") or 0)
            h = int(img_meta.get("height") or 0)
            lines: list[str] = []
            for box in parsed["boxes_by_image"].get(img_id, []):
                label = str(box.label or "")
                if label not in name_to_idx:
                    skipped_boxes += 1
                    continue
                try:
                    lines.append(box_to_yolo_line(name_to_idx[label], box, w, h))
                    box_counts[target_split] += 1
                except ValueError:
                    skipped_boxes += 1
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[target_split] += 1

    yaml_payload = {
        "path": out_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(taxonomy),
        "names": taxonomy,
    }
    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    # Track split metadata hash for reproducibility
    split_sha = file_sha256(data_yaml)
    return {
        "dataset_id": "gc10_det",
        "output_dir": str(out_root),
        "data_yaml": str(data_yaml),
        "data_yaml_sha256": split_sha,
        "image_counts": dict(sorted(counts.items())),
        "box_counts": dict(sorted(box_counts.items())),
        "skipped_boxes": skipped_boxes,
        "names": taxonomy,
        "parent_id_sample": _extract_gc10_parent_id("img_01_001_jpg.rf.abc123.jpg"),
    }


def export_voc_imagesets_to_yolo(
    extracted_dir: str | Path,
    output_dir: str | Path,
    dataset_id: str,
    *,
    copy_images: bool = True,
) -> dict[str, Any]:
    """Export a Pascal VOC + ``ImageSets/{train,val,test}.txt`` dataset to YOLO layout."""
    src_root = Path(extracted_dir).resolve()
    out_root = Path(output_dir).resolve()
    taxonomy = get_taxonomy(dataset_id)
    name_to_idx = {name: idx for idx, name in taxonomy.items()}

    counts: Counter[str] = Counter()
    box_counts: Counter[str] = Counter()
    skipped_boxes = 0

    for sp in ("train", "val", "test"):
        list_file = src_root / "ImageSets" / f"{sp}.txt"
        if not list_file.is_file():
            continue
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)
        stems = [
            ln.strip() for ln in list_file.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        for stem in stems:
            xml_path = src_root / "annotations" / f"{stem}.xml"
            img_path = src_root / "images" / sp / f"{stem}.jpg"
            if not img_path.is_file():
                img_path = src_root / "images" / f"{stem}.jpg"
            if not img_path.is_file():
                continue
            dst_img = out_root / "images" / sp / img_path.name
            dst_lbl = out_root / "labels" / sp / f"{stem}.txt"
            if copy_images and not dst_img.exists():
                shutil.copy2(img_path, dst_img)
            lines: list[str] = []
            if xml_path.is_file():
                parsed = parse_pascal_voc_xml(xml_path)
                w, h = int(parsed["width"]), int(parsed["height"])
                for box in parsed["boxes"]:
                    label = str(box.label or "")
                    if label not in name_to_idx:
                        skipped_boxes += 1
                        continue
                    try:
                        lines.append(box_to_yolo_line(name_to_idx[label], box, w, h))
                        box_counts[sp] += 1
                    except ValueError:
                        skipped_boxes += 1
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[sp] += 1

    yaml_payload = {
        "path": out_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(taxonomy),
        "names": taxonomy,
    }
    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")
    return {
        "dataset_id": dataset_id,
        "output_dir": str(out_root),
        "data_yaml": str(data_yaml),
        "image_counts": dict(sorted(counts.items())),
        "box_counts": dict(sorted(box_counts.items())),
        "skipped_boxes": skipped_boxes,
    }


def compute_pixel_size_bucket(area_px: float) -> str:
    """Bucket a bounding-box pixel area for small-defect recall reporting."""
    if area_px < 32 * 32:
        return "tiny_<32sq"
    if area_px < 96 * 96:
        return "small_32_96sq"
    if area_px < 256 * 256:
        return "medium_96_256sq"
    return "large_>=256sq"


def summarize_box_areas(boxes: list[BoundingBox]) -> dict[str, int]:
    """Count bounding boxes across pixel-area buckets."""
    counts: Counter[str] = Counter()
    for b in boxes:
        counts[compute_pixel_size_bucket(b.area)] += 1
    return dict(sorted(counts.items()))


def load_split_json(path: str | Path) -> dict[str, Any]:
    """Load a saved split manifest JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_split_json(payload: dict[str, Any], path: str | Path) -> Path:
    """Persist a split manifest JSON file cleanly."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def compute_array_stats(image: np.ndarray) -> dict[str, float]:
    """Return min/max/mean/std quick stats for augmentation sanity tests."""
    arr = image.astype(np.float32)
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }
