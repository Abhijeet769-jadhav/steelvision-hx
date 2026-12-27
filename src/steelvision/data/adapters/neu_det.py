"""NEU-DET adapter supporting COCO JSON and Pascal VOC XML layouts.

Before using a Roboflow export in Phase 2 training, verify:
- Exact class list (original university NEU-DET has 6 classes; verify whether
  ``rolled-in_scale`` is present in the selected Roboflow version).
- Whether Roboflow preprocessing resized images or added pre-generated augmentations.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

from steelvision.data.adapters.gc10_det import parse_pascal_voc_xml
from steelvision.data.integrity import inspect_image, validate_bounding_box
from steelvision.data.schemas import BoundingBox, ManifestRecord
from steelvision.utils.hashing import file_sha256

EXPECTED_ORIGINAL_CLASS_COUNT = 6
NEU_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_coco_annotations(json_path: str | Path) -> dict[str, Any]:
    """Parse a COCO JSON annotation file into categories, images, and per-image ``BoundingBox`` list."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("images", "annotations", "categories"):
        if key not in payload:
            raise ValueError(f"Invalid COCO JSON {path}: missing top-level key '{key}'.")

    categories = {int(c["id"]): str(c["name"]) for c in payload["categories"]}
    images = {int(img["id"]): img for img in payload["images"]}
    boxes_by_image: dict[int, list[BoundingBox]] = defaultdict(list)
    unknown_category_anns: list[int] = []
    orphan_image_anns: list[int] = []

    for ann in payload["annotations"]:
        img_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
        if img_id not in images:
            orphan_image_anns.append(int(ann.get("id", -1)))
        if cat_id not in categories:
            unknown_category_anns.append(cat_id)
        x, y, w, h = (float(v) for v in ann["bbox"])
        boxes_by_image[img_id].append(
            BoundingBox(
                class_id=cat_id,
                x_min=x,
                y_min=y,
                x_max=x + w,
                y_max=y + h,
                label=categories.get(cat_id, f"unknown_cat_{cat_id}"),
            )
        )

    return {
        "categories": categories,
        "images": images,
        "boxes_by_image": dict(boxes_by_image),
        "image_count": len(images),
        "annotation_count": len(payload["annotations"]),
        "unknown_category_ids": sorted(set(unknown_category_anns)),
        "orphan_annotation_ids": orphan_image_anns,
    }


def inspect_neu_det_layout(extracted_dir: str | Path) -> dict[str, Any]:
    """Inspect an extracted NEU-DET directory across train/valid/test or root layouts."""
    root = Path(extracted_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"NEU-DET directory not found: {root}")

    split_summaries: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "valid", "test"):
        split_dir = root / split_name
        if not split_dir.is_dir():
            continue
        coco_file = split_dir / "_annotations.coco.json"
        xml_files = list(split_dir.rglob("*.xml"))
        if coco_file.is_file():
            parsed = parse_coco_annotations(coco_file)
            split_summaries[split_name] = {
                "format": "coco_json",
                "image_count": parsed["image_count"],
                "annotation_count": parsed["annotation_count"],
                "categories": parsed["categories"],
            }
        elif xml_files:
            imgs = [
                p
                for p in split_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in NEU_IMAGE_EXTENSIONS
            ]
            split_summaries[split_name] = {
                "format": "pascal_voc_xml",
                "image_count": len(imgs),
                "xml_count": len(xml_files),
            }
        else:
            imgs = [
                p
                for p in split_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in NEU_IMAGE_EXTENSIONS
            ]
            split_summaries[split_name] = {
                "format": "unknown_non_coco",
                "image_count": len(imgs),
            }

    if not split_summaries:
        root_coco = list(root.glob("*.json"))
        root_xml = list(root.rglob("*.xml"))
        root_imgs = [
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in NEU_IMAGE_EXTENSIONS
        ]
        split_summaries["root"] = {
            "format": "coco_json"
            if root_coco
            else ("pascal_voc_xml" if root_xml else "unrecognized"),
            "image_count": len(root_imgs),
            "json_files": [p.name for p in root_coco],
            "xml_count": len(root_xml),
        }

    return {
        "root_dir": str(root),
        "splits": split_summaries,
        "notes": (
            "Confirm class count (6 in original NEU-DET), image dimensions, and whether "
            "pre-augmented copies exist across train/valid/test."
        ),
    }


def _canonical_split_name(raw_split: str) -> str:
    return "val" if raw_split == "valid" else raw_split


def build_neu_det_manifest(
    extracted_dir: str | Path,
    *,
    dataset_version: str = "roboflow-v1",
    license_reference: str = "CC BY 4.0 (as listed on Roboflow Universe; verify upstream terms)",
    license_status: str = "requires_verification",
    inspect_images: bool = False,
    compute_sha256: bool = False,
) -> list[ManifestRecord]:
    """Build normalized ``ManifestRecord`` entries from COCO JSON or VOC XML NEU-DET layout."""
    root = Path(extracted_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"NEU-DET directory not found: {root}")

    coco_candidates: list[tuple[str | None, Path, Path]] = []
    for split_name in ("train", "valid", "test"):
        split_dir = root / split_name
        coco_file = split_dir / "_annotations.coco.json"
        if coco_file.is_file():
            coco_candidates.append((_canonical_split_name(split_name), split_dir, coco_file))
    if not coco_candidates and (root / "_annotations.coco.json").is_file():
        coco_candidates.append((None, root, root / "_annotations.coco.json"))

    if coco_candidates:
        return _build_from_coco(
            root,
            coco_candidates,
            dataset_version=dataset_version,
            license_reference=license_reference,
            license_status=license_status,
            inspect_images=inspect_images,
            compute_sha256=compute_sha256,
        )

    xml_files = sorted(root.rglob("*.xml"))
    if xml_files:
        return _build_from_voc(
            root,
            xml_files,
            dataset_version=dataset_version,
            license_reference=license_reference,
            license_status=license_status,
            inspect_images=inspect_images,
            compute_sha256=compute_sha256,
        )

    raise ValueError(
        f"No supported NEU-DET annotation files found under {root} "
        "(expected COCO _annotations.coco.json or Pascal VOC *.xml)."
    )


def _build_from_coco(
    root: Path,
    coco_candidates: list[tuple[str | None, Path, Path]],
    *,
    dataset_version: str,
    license_reference: str,
    license_status: str,
    inspect_images: bool,
    compute_sha256: bool,
) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    for official_split, split_dir, coco_file in coco_candidates:
        parsed = parse_coco_annotations(coco_file)
        rel_ann = coco_file.relative_to(root).as_posix()
        ann_digest = file_sha256(coco_file) if compute_sha256 else None
        categories: dict[int, str] = parsed["categories"]
        valid_cat_ids = set(categories.keys())
        class_count_warning = (
            f"category_count_{len(categories)}_differs_from_original_{EXPECTED_ORIGINAL_CLASS_COUNT}"
            if len(categories) != EXPECTED_ORIGINAL_CLASS_COUNT
            else None
        )

        for img_id, img_meta in sorted(parsed["images"].items()):
            file_name = str(img_meta["file_name"])
            img_path = split_dir / file_name
            rel_img = (
                img_path.relative_to(root).as_posix()
                if img_path.is_file()
                else (split_dir.relative_to(root) / file_name).as_posix()
            )
            warnings: list[str] = []
            if class_count_warning:
                warnings.append(class_count_warning)
            status = "pending"
            width = int(img_meta.get("width") or 0) or None
            height = int(img_meta.get("height") or 0) or None
            channels: int | None = None
            size_bytes: int | None = None
            img_digest: str | None = None

            if not img_path.is_file():
                warnings.append("missing_image_file")
                status = "error"
            else:
                size_bytes = img_path.stat().st_size
                if inspect_images:
                    ok, meta = inspect_image(img_path)
                    if ok:
                        actual_w, actual_h = int(meta["width"]), int(meta["height"])
                        if width and height and (width != actual_w or height != actual_h):
                            warnings.append(
                                f"coco_dimension_mismatch:json={width}x{height}_img={actual_w}x{actual_h}"
                            )
                        width, height = actual_w, actual_h
                        channels = int(meta["channels"])
                        status = "valid"
                    else:
                        warnings.append(f"corrupted_image:{meta.get('error', 'unknown')}")
                        status = "error"
                if compute_sha256:
                    img_digest = file_sha256(img_path)

            boxes = parsed["boxes_by_image"].get(img_id, [])
            class_ids = sorted({b.class_id for b in boxes})
            class_names = sorted({str(b.label or b.class_id) for b in boxes})
            for box in boxes:
                if box.class_id not in valid_cat_ids:
                    warnings.append(f"unknown_category_id:{box.class_id}")
                    status = "error"
                if width and height:
                    for issue in validate_bounding_box(box, width, height, valid_cat_ids):
                        warnings.append(f"bbox_issue:{box.class_id}:{issue}")
                        if issue in {"non_finite_coordinate", "non_positive_box_size"}:
                            status = "error"

            if warnings and status in {"pending", "valid"}:
                status = "warning"

            split_tag = official_split or "root"
            records.append(
                ManifestRecord(
                    sample_id=f"neu_det:{split_tag}:{Path(file_name).stem}",
                    dataset_id="neu_det",
                    dataset_version=dataset_version,
                    source_image_id=file_name,
                    parent_image_id=Path(file_name).stem,
                    relative_image_path=rel_img,
                    relative_annotation_path=rel_ann,
                    width=width,
                    height=height,
                    channels=channels,
                    file_size_bytes=size_bytes,
                    sha256=img_digest,
                    annotation_sha256=ann_digest,
                    annotation_type="bbox_coco",
                    class_ids=class_ids,
                    class_names=class_names,
                    annotation_count=len(boxes),
                    has_defect=len(boxes) > 0,
                    split=official_split,
                    official_split=official_split,
                    assigned_split=official_split,
                    group_id=None,
                    augmentation_status="unknown",  # Never infer without verified evidence
                    source_domain="neu_det_roboflow",
                    license_reference=license_reference,
                    license_status=license_status,
                    validation_status=status,
                    warnings=warnings,
                )
            )
    return records


def _build_from_voc(
    root: Path,
    xml_files: list[Path],
    *,
    dataset_version: str,
    license_reference: str,
    license_status: str,
    inspect_images: bool,
    compute_sha256: bool,
) -> list[ManifestRecord]:
    imgs_by_stem: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in NEU_IMAGE_EXTENSIONS:
            imgs_by_stem.setdefault(p.stem, p)

    records: list[ManifestRecord] = []
    for xml_file in xml_files:
        rel_ann = xml_file.relative_to(root).as_posix()
        ann_digest = file_sha256(xml_file) if compute_sha256 else None
        parts = set(xml_file.relative_to(root).parts)
        official_split = (
            "train"
            if "train" in parts
            else (
                "val"
                if ("val" in parts or "valid" in parts)
                else ("test" if "test" in parts else None)
            )
        )
        warnings: list[str] = []
        status = "pending"
        try:
            parsed = parse_pascal_voc_xml(xml_file)
        except (ET.ParseError, ValueError) as exc:
            records.append(
                ManifestRecord(
                    sample_id=f"neu_det:{xml_file.stem}",
                    dataset_id="neu_det",
                    dataset_version=dataset_version,
                    source_image_id=xml_file.stem,
                    parent_image_id=xml_file.stem,
                    relative_image_path=f"__missing__/{xml_file.stem}.jpg",
                    relative_annotation_path=rel_ann,
                    annotation_sha256=ann_digest,
                    annotation_type="bbox_pascal_voc",
                    official_split=official_split,
                    split=official_split,
                    assigned_split=official_split,
                    source_domain="neu_det_voc",
                    license_reference=license_reference,
                    license_status=license_status,
                    validation_status="error",
                    warnings=[f"xml_parse_error:{exc}"],
                )
            )
            continue

        img_path = imgs_by_stem.get(Path(str(parsed["filename"])).stem) or imgs_by_stem.get(
            xml_file.stem
        )
        width = int(parsed["width"]) or None
        height = int(parsed["height"]) or None
        channels = int(parsed["depth"]) or None
        size_bytes = None
        img_digest = None
        if img_path is None:
            rel_img = f"__missing__/{parsed['filename'] or xml_file.stem}"
            warnings.append("missing_image_file")
            status = "error"
        else:
            rel_img = img_path.relative_to(root).as_posix()
            size_bytes = img_path.stat().st_size
            img_digest = file_sha256(img_path) if compute_sha256 else None
            if inspect_images:
                ok, meta = inspect_image(img_path)
                if ok:
                    width, height, channels = (
                        int(meta["width"]),
                        int(meta["height"]),
                        int(meta["channels"]),
                    )
                    status = "valid"
                else:
                    warnings.append(f"corrupted_image:{meta.get('error', 'unknown')}")
                    status = "error"

        boxes = parsed["boxes"]
        class_names = sorted({str(b.label or b.class_id) for b in boxes})
        for box in boxes:
            if width and height:
                for issue in validate_bounding_box(box, width, height):
                    warnings.append(f"bbox_issue:{box.class_id}:{issue}")
        if warnings and status in {"pending", "valid"}:
            status = "warning"

        records.append(
            ManifestRecord(
                sample_id=f"neu_det:{official_split or 'root'}:{xml_file.stem}",
                dataset_id="neu_det",
                dataset_version=dataset_version,
                source_image_id=str(parsed["filename"] or xml_file.stem),
                parent_image_id=xml_file.stem,
                relative_image_path=rel_img,
                relative_annotation_path=rel_ann,
                width=width,
                height=height,
                channels=channels,
                file_size_bytes=size_bytes,
                sha256=img_digest,
                annotation_sha256=ann_digest,
                annotation_type="bbox_pascal_voc",
                class_ids=class_names,
                class_names=class_names,
                annotation_count=len(boxes),
                has_defect=len(boxes) > 0,
                split=official_split,
                official_split=official_split,
                assigned_split=official_split,
                group_id=None,
                augmentation_status="unknown",
                source_domain="neu_det_voc",
                license_reference=license_reference,
                license_status=license_status,
                validation_status=status,
                warnings=warnings,
            )
        )
    return records
