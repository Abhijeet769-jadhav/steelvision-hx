"""Tests for Severstal RLE decoding/encoding, CSV normalization, VOC XML, and COCO JSON."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from steelvision.data.adapters.gc10_det import parse_pascal_voc_xml
from steelvision.data.adapters.neu_det import parse_coco_annotations
from steelvision.data.adapters.severstal import (
    build_multiclass_mask,
    decode_rle,
    encode_rle,
    load_severstal_train_df,
)


def test_rle_empty_and_single_pixel() -> None:
    empty = decode_rle("", height=4, width=5)
    assert empty.shape == (4, 5)
    assert int(empty.sum()) == 0
    assert decode_rle(float("nan"), height=4, width=5).sum() == 0
    assert decode_rle(None, height=4, width=5).sum() == 0

    # Column-major 1-based: pixel 1 is (row=0, col=0); pixel 5 is (row=0, col=1)
    m1 = decode_rle("1 1", height=4, width=5)
    assert m1[0, 0] == 1 and m1.sum() == 1
    m5 = decode_rle("5 1", height=4, width=5)
    assert m5[0, 1] == 1 and m5.sum() == 1


def test_rle_multiple_runs_boundary_and_roundtrip() -> None:
    rle = "1 3 18 3"  # first col rows 0..2, last col rows 1..3 in (4,5) -> 20 px max
    mask = decode_rle(rle, height=4, width=5)
    assert mask[0:3, 0].tolist() == [1, 1, 1]
    assert mask[1:4, 4].tolist() == [1, 1, 1]
    assert encode_rle(mask) == rle


def test_rle_invalid_raises() -> None:
    with pytest.raises(ValueError):
        decode_rle("1 2 3", height=4, width=5)
    with pytest.raises(ValueError):
        decode_rle("0 2", height=4, width=5)
    with pytest.raises(ValueError):
        decode_rle("19 5", height=4, width=5)


def test_multiclass_mask_detects_overlap() -> None:
    mask, warnings = build_multiclass_mask({1: "1 4", 3: "3 4"}, height=4, width=5)
    assert mask.shape == (4, 5)
    assert len(warnings) == 1
    assert "overlaps" in warnings[0]
    assert int(mask[2, 0]) == 3


def test_severstal_csv_both_schemas(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.csv"
    legacy.write_text(
        "ImageId_ClassId,EncodedPixels\nimg1.jpg_1,1 2\nimg1.jpg_2,\n", encoding="utf-8"
    )
    df1 = load_severstal_train_df(legacy)
    assert list(df1.columns) == ["ImageId", "ClassId", "EncodedPixels"]
    assert df1.loc[0, "ImageId"] == "img1.jpg"
    assert int(df1.loc[0, "ClassId"]) == 1

    modern = tmp_path / "modern.csv"
    modern.write_text("ImageId,ClassId,EncodedPixels\nimg1.jpg,3,2 4\n", encoding="utf-8")
    df2 = load_severstal_train_df(modern)
    assert df2.loc[0, "ImageId"] == "img1.jpg"
    assert int(df2.loc[0, "ClassId"]) == 3


def test_parse_pascal_voc_xml(tmp_path: Path) -> None:
    xml_file = tmp_path / "sample.xml"
    xml_file.write_text(
        """<annotation>
          <filename>sample.jpg</filename>
          <size><width>200</width><height>100</height><depth>1</depth></size>
          <object>
            <name>1_chongkong</name>
            <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50</xmax><ymax>60</ymax></bndbox>
          </object>
        </annotation>""",
        encoding="utf-8",
    )
    parsed = parse_pascal_voc_xml(xml_file)
    assert parsed["width"] == 200 and parsed["height"] == 100
    assert len(parsed["boxes"]) == 1
    assert parsed["boxes"][0].class_id == "1_chongkong"


def test_parse_coco_annotations(tmp_path: Path) -> None:
    coco_file = tmp_path / "_annotations.coco.json"
    coco_file.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 200}],
                "categories": [{"id": 0, "name": "scratches"}],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 0, "bbox": [10, 20, 30, 40]}
                ],
            }
        ),
        encoding="utf-8",
    )
    parsed = parse_coco_annotations(coco_file)
    assert parsed["image_count"] == 1
    assert parsed["annotation_count"] == 1
    box = parsed["boxes_by_image"][1][0]
    assert np.isclose(box.x_max, 40.0) and np.isclose(box.y_max, 60.0)
