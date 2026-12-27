"""GC10-DET inspection, Pascal VOC XML parser, and normalized manifest builder.

Keep GC10-DET in a separate dataset namespace. Official GitHub repo distributes
metadata/annotations in Pascal VOC XML format across 10 defect classes; mirror
layouts vary, so this module provides an XML parser, a layout inspector, and a
normalized manifest builder that never assumes unverified archive structures.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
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
    # Check stem of parsed filename or xml filename
    stem_candidates = [xml_path.stem]
    if parsed_filename:
        stem_candidates.insert(0, Path(parsed_filename).stem)
    for stem in stem_candidates:
        matches = by_stem.get(stem, [])
        if matches:
            return matches[0]
    return None


def inspect_gc10_layout(extracted_dir: str | Path) -> dict[str, Any]:
    """Inspect an extracted GC10-DET directory to verify actual files and annotation format."""
    root = Path(extracted_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"GC10-DET directory not found: {root}")

    xml_files = sorted(root.rglob("*.xml"))
    txt_files = sorted(root.rglob("*.txt"))
    img_files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in GC10_IMAGE_EXTENSIONS
    ]
    sample_classes: set[str] = set()
    for xml_file in xml_files[:50]:
        try:
            parsed = parse_pascal_voc_xml(xml_file)
        except ET.ParseError:
            continue
        for box in parsed["boxes"]:
            sample_classes.add(str(box.class_id))

    return {
        "root_dir": str(root),
        "image_count": len(img_files),
        "xml_annotation_count": len(xml_files),
        "txt_file_count": len(txt_files),
        "sampled_xml_classes": sorted(sample_classes),
        "detected_format": (
            "pascal_voc_xml" if xml_files else ("text_or_unknown" if txt_files else "unrecognized")
        ),
        "notes": (
            "Verify mirror provenance and class-name consistency before building train/val/test splits."
        ),
    }


def build_gc10_manifest(
    extracted_dir: str | Path,
    *,
    dataset_version: str = "v1-unverified-mirror",
    license_reference: str = "Unspecified on GitHub repository (verify mirror terms)",
    license_status: str = "requires_verification",
    inspect_images: bool = False,
    compute_sha256: bool = False,
) -> list[ManifestRecord]:
    """Build normalized ``ManifestRecord`` entries from a GC10-DET directory with VOC XMLs."""
    root = Path(extracted_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"GC10-DET directory not found: {root}")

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

    # Also register images with no matching XML (orphan images / potential normal samples)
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

    # Deduplicate sample_ids deterministically if stem collided across subdirs
    seen: dict[str, int] = {}
    for rec in records:
        if rec.sample_id in seen:
            seen[rec.sample_id] += 1
            rec.sample_id = f"{rec.sample_id}_{seen[rec.sample_id]}"
            rec.warnings.append("disambiguated_duplicate_sample_id")
        else:
            seen[rec.sample_id] = 0

    return sorted(records, key=lambda r: r.sample_id)
