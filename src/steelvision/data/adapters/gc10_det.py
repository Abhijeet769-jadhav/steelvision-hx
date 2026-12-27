"""GC10-DET inspection, Pascal VOC XML / COCO JSON parser, and normalized manifest builder.

Keep GC10-DET in a separate dataset namespace. The original GitHub repo distributes
metadata/annotations in Pascal VOC XML format across 10 defect classes, while the
public Hugging Face mirror ``lzhzj/gc10-det`` (Roboflow v5 export) distributes COCO JSON.
This adapter supports both layouts directly without fabricating missing metadata.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

from steelvision.data.integrity import inspect_image, validate_bounding_box
from steelvision.data.schemas import BoundingBox, ManifestRecord
from steelvision.utils.hashing import file_sha256

GC10_CLASS_NAMES: tuple[str, ...] = (
    "1_chongkong",
    "2_hanfeng",
    "3_yueyawan",
    "4_shuiban",
    "5_youban",
    "6_siban",
    "7_yiwu",
    "8_yahen",
    "9_zhehen",
    "10_yaozhe",
)

GC10_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_pascal_voc_xml(xml_path: str | Path) -> dict[str, Any]:
    """Parse a Pascal VOC XML annotation file into dimensions and ``BoundingBox`` list."""
    path = Path(xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Annotation XML not found: {path}")

    tree = ET.parse(path)
    root = tree.getroot()

    filename_el = root.find("filename")
    size_el = root.find("size")
    width = int(size_el.findtext("width", "0")) if size_el is not None else 0
    height = int(size_el.findtext("height", "0")) if size_el is not None else 0
    depth = int(size_el.findtext("depth", "0")) if size_el is not None else 0

    boxes: list[BoundingBox] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if not name or bnd is None:
            continue
        x_min = float(bnd.findtext("xmin", "nan"))
        y_min = float(bnd.findtext("ymin", "nan"))
        x_max = float(bnd.findtext("xmax", "nan"))
        y_max = float(bnd.findtext("ymax", "nan"))
        boxes.append(
            BoundingBox(
                class_id=name,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                label=name,
            )
        )

    return {
        "filename": filename_el.text.strip()
        if filename_el is not None and filename_el.text
        else path.stem,
        "width": width,
        "height": height,
        "depth": depth,
        "boxes": boxes,
    }


def _parse_coco_file(json_path: Path) -> dict[str, Any]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for key in ("images", "annotations", "categories"):
        if key not in payload:
            raise ValueError(f"Invalid COCO JSON {json_path}: missing '{key}'.")
    categories = {int(c["id"]): str(c["name"]) for c in payload["categories"]}
    images = {int(img["id"]): img for img in payload["images"]}
    boxes_by_image: dict[int, list[BoundingBox]] = defaultdict(list)
    for ann in payload["annotations"]:
        img_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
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
        "annotation_count": len(payload["annotations"]),
    }


def _index_images(root: Path) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    by_name: dict[str, Path] = {}
    by_stem: dict[str, list[Path]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in GC10_IMAGE_EXTENSIONS:
            by_name.setdefault(p.name, p)
            by_stem.setdefault(p.stem, []).append(p)
    return by_name, by_stem


def _resolve_xml_image(
    xml_path: Path,
    parsed_filename: str,
    by_name: dict[str, Path],
    by_stem: dict[str, list[Path]],
) -> Path | None:
    if parsed_filename and parsed_filename in by_name:
        return by_name[parsed_filename]
    stem_candidates = [xml_path.stem]
    if parsed_filename:
        stem_candidates.insert(0, Path(parsed_filename).stem)
    for stem in stem_candidates:
        matches = by_stem.get(stem, [])
        if matches:
            return matches[0]
    return None


def _extract_gc10_parent_id(filename: str) -> str:
    """Strip Roboflow hash suffix (``.rf.<hex>``) when present to expose original image stem."""
    if ".rf." in filename:
        return filename.split(".rf.", 1)[0]
    return Path(filename).stem


def inspect_gc10_layout(extracted_dir: str | Path) -> dict[str, Any]:
    """Inspect an extracted GC10-DET directory to verify actual files and annotation format."""
    root = Path(extracted_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"GC10-DET directory not found: {root}")

    coco_files = sorted(root.rglob("_annotations.coco.json"))
    xml_files = sorted(root.rglob("*.xml"))
    txt_files = sorted(root.rglob("*.txt"))
    img_files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in GC10_IMAGE_EXTENSIONS
    ]
    sample_classes: set[str] = set()
    detected_format = "unrecognized"
    if coco_files:
        detected_format = "coco_json"
        for cf in coco_files:
            try:
                parsed = _parse_coco_file(cf)
                sample_classes.update(parsed["categories"].values())
            except (json.JSONDecodeError, ValueError):
                continue
    elif xml_files:
        detected_format = "pascal_voc_xml"
        for xml_file in xml_files[:50]:
            try:
                parsed = parse_pascal_voc_xml(xml_file)
            except ET.ParseError:
                continue
            for box in parsed["boxes"]:
                sample_classes.add(str(box.class_id))
    elif txt_files:
        detected_format = "text_or_unknown"

    return {
        "root_dir": str(root),
        "image_count": len(img_files),
        "coco_annotation_files": [p.relative_to(root).as_posix() for p in coco_files],
        "xml_annotation_count": len(xml_files),
        "txt_file_count": len(txt_files),
        "sampled_classes": sorted(sample_classes),
        "detected_format": detected_format,
        "notes": (
            "Verify mirror provenance and class-name consistency before building train/val/test splits."
        ),
    }


def _build_gc10_from_coco(
    root: Path,
    coco_files: list[Path],
    *,
    dataset_version: str,
    license_reference: str,
    license_status: str,
    inspect_images: bool,
    compute_sha256: bool,
) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    for coco_file in coco_files:
        split_dir = coco_file.parent
        raw_split = split_dir.name if split_dir != root else None
        official_split = "val" if raw_split == "valid" else raw_split
        rel_ann = coco_file.relative_to(root).as_posix()
        ann_digest = file_sha256(coco_file) if compute_sha256 else None
        parsed = _parse_coco_file(coco_file)
        categories: dict[int, str] = parsed["categories"]
        valid_cat_ids = set(categories.keys())

        for img_id, img_meta in sorted(parsed["images"].items()):
            file_name = str(img_meta["file_name"])
            img_path = split_dir / file_name
            rel_img = (
                img_path.relative_to(root).as_posix()
                if img_path.is_file()
                else (split_dir.relative_to(root) / file_name).as_posix()
            )
            parent_id = _extract_gc10_parent_id(file_name)
            warnings: list[str] = []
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

            boxes: list[BoundingBox] = parsed["boxes_by_image"].get(img_id, [])
            class_ids = sorted({b.class_id for b in boxes})
            class_names = sorted({str(b.label or b.class_id) for b in boxes})
            seen_boxes: set[tuple[str, float, float, float, float]] = set()
            for box in boxes:
                bkey = (str(box.class_id), box.x_min, box.y_min, box.x_max, box.y_max)
                if bkey in seen_boxes:
                    warnings.append(f"duplicate_bbox:{box.class_id}")
                else:
                    seen_boxes.add(bkey)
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
                    sample_id=f"gc10_det:{split_tag}:{Path(file_name).stem}",
                    dataset_id="gc10_det",
                    dataset_version=dataset_version,
                    source_image_id=file_name,
                    parent_image_id=parent_id,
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
                    augmentation_status="raw_original",
                    source_domain="gc10_industrial_strip",
                    license_reference=license_reference,
                    license_status=license_status,
                    validation_status=status,
                    warnings=warnings,
                )
            )
    return sorted(records, key=lambda r: r.sample_id)


def build_gc10_manifest(
    extracted_dir: str | Path,
    *,
    dataset_version: str = "v1-unverified-mirror",
    license_reference: str = "Unspecified on GitHub repository (verify mirror terms)",
    license_status: str = "requires_verification",
    inspect_images: bool = False,
    compute_sha256: bool = False,
) -> list[ManifestRecord]:
    """Build normalized ``ManifestRecord`` entries from GC10-DET COCO JSON or VOC XML layout."""
    root = Path(extracted_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"GC10-DET directory not found: {root}")

    coco_files = sorted(root.rglob("_annotations.coco.json"))
    if coco_files:
        return _build_gc10_from_coco(
            root,
            coco_files,
            dataset_version=dataset_version,
            license_reference=license_reference,
            license_status=license_status,
            inspect_images=inspect_images,
            compute_sha256=compute_sha256,
        )

    xml_files = sorted(root.rglob("*.xml"))
    by_name, by_stem = _index_images(root)
    matched_images: set[Path] = set()
    records: list[ManifestRecord] = []

    for xml_file in xml_files:
        rel_ann = xml_file.relative_to(root).as_posix()
        warnings: list[str] = []
        status = "pending"
        ann_digest = file_sha256(xml_file) if compute_sha256 else None

        try:
            parsed = parse_pascal_voc_xml(xml_file)
        except (ET.ParseError, ValueError) as exc:
            records.append(
                ManifestRecord(
                    sample_id=f"gc10_det:{xml_file.stem}",
                    dataset_id="gc10_det",
                    dataset_version=dataset_version,
                    source_image_id=xml_file.stem,
                    parent_image_id=xml_file.stem,
                    relative_image_path=f"__missing__/{xml_file.stem}.jpg",
                    relative_annotation_path=rel_ann,
                    annotation_sha256=ann_digest,
                    annotation_type="bbox_pascal_voc",
                    has_defect=None,
                    group_id=None,
                    augmentation_status="unknown",
                    source_domain="gc10_industrial_strip",
                    license_reference=license_reference,
                    license_status=license_status,
                    validation_status="error",
                    warnings=[f"xml_parse_error:{exc}"],
                )
            )
            continue

        img_path = _resolve_xml_image(xml_file, str(parsed["filename"]), by_name, by_stem)
        if img_path is None:
            rel_img = f"__missing__/{parsed['filename'] or xml_file.stem}"
            warnings.append("missing_image_file")
            status = "error"
            size_bytes = None
            width = int(parsed["width"]) or None
            height = int(parsed["height"]) or None
            channels = int(parsed["depth"]) or None
            img_digest = None
            source_id = str(parsed["filename"] or xml_file.stem)
        else:
            matched_images.add(img_path)
            rel_img = img_path.relative_to(root).as_posix()
            size_bytes = img_path.stat().st_size
            source_id = img_path.name
            width = int(parsed["width"]) or None
            height = int(parsed["height"]) or None
            channels = int(parsed["depth"]) or None
            img_digest = file_sha256(img_path) if compute_sha256 else None
            if inspect_images:
                ok, meta = inspect_image(img_path)
                if ok:
                    actual_w, actual_h = int(meta["width"]), int(meta["height"])
                    if width and height and (width != actual_w or height != actual_h):
                        warnings.append(
                            f"xml_dimension_mismatch:xml={width}x{height}_img={actual_w}x{actual_h}"
                        )
                    width = actual_w
                    height = actual_h
                    channels = int(meta["channels"])
                    status = "valid"
                else:
                    warnings.append(f"corrupted_image:{meta.get('error', 'unknown')}")
                    status = "error"

        boxes: list[BoundingBox] = parsed["boxes"]
        class_names = sorted({str(b.label or b.class_id) for b in boxes})
        seen_boxes: set[tuple[str, float, float, float, float]] = set()
        for box in boxes:
            key = (str(box.class_id), box.x_min, box.y_min, box.x_max, box.y_max)
            if key in seen_boxes:
                warnings.append(f"duplicate_bbox:{box.class_id}")
            else:
                seen_boxes.add(key)
            if width and height:
                for issue in validate_bounding_box(box, width, height):
                    warnings.append(f"bbox_issue:{box.class_id}:{issue}")
                    if issue in {"non_finite_coordinate", "non_positive_box_size"}:
                        status = "error"
            if box.label not in GC10_CLASS_NAMES:
                warnings.append(f"non_canonical_class_name:{box.label}")

        if warnings and status in {"pending", "valid"}:
            status = "warning"

        records.append(
            ManifestRecord(
                sample_id=f"gc10_det:{Path(source_id).stem}",
                dataset_id="gc10_det",
                dataset_version=dataset_version,
                source_image_id=source_id,
                parent_image_id=source_id,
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
                split=None,
                official_split=None,
                assigned_split=None,
                group_id=None,
                augmentation_status="unknown",
                source_domain="gc10_industrial_strip",
                license_reference=license_reference,
                license_status=license_status,
                validation_status=status,
                warnings=warnings,
            )
        )

    for img_path in sorted(by_name.values()):
        if img_path in matched_images:
            continue
        rel_img = img_path.relative_to(root).as_posix()
        width = height = channels = None
        img_digest = file_sha256(img_path) if compute_sha256 else None
        warnings = ["missing_xml_annotation"]
        status = "warning"
        if inspect_images:
            ok, meta = inspect_image(img_path)
            if ok:
                width = int(meta["width"])
                height = int(meta["height"])
                channels = int(meta["channels"])
            else:
                warnings.append(f"corrupted_image:{meta.get('error', 'unknown')}")
                status = "error"
        records.append(
            ManifestRecord(
                sample_id=f"gc10_det:{img_path.stem}",
                dataset_id="gc10_det",
                dataset_version=dataset_version,
                source_image_id=img_path.name,
                parent_image_id=img_path.name,
                relative_image_path=rel_img,
                relative_annotation_path=None,
                width=width,
                height=height,
                channels=channels,
                file_size_bytes=img_path.stat().st_size,
                sha256=img_digest,
                annotation_type="bbox_pascal_voc",
                class_ids=[],
                class_names=[],
                annotation_count=0,
                has_defect=None,
                group_id=None,
                augmentation_status="unknown",
                source_domain="gc10_industrial_strip",
                license_reference=license_reference,
                license_status=license_status,
                validation_status=status,
                warnings=warnings,
            )
        )

    seen: dict[str, int] = {}
    for rec in records:
        if rec.sample_id in seen:
            seen[rec.sample_id] += 1
            rec.sample_id = f"{rec.sample_id}_{seen[rec.sample_id]}"
            rec.warnings.append("disambiguated_duplicate_sample_id")
        else:
            seen[rec.sample_id] = 0

    return sorted(records, key=lambda r: r.sample_id)
