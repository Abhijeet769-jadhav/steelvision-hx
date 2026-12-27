# Annotation Formats

## Severstal (`rle_csv`)

- **CSV schemas supported:**
  - Legacy: `ImageId_ClassId`, `EncodedPixels` (e.g. `0002cc93b.jpg_1`)
  - Split: `ImageId`, `ClassId`, `EncodedPixels`
- **Image dimensions:** `height=256`, `width=1600` (verify per image in `full` mode).
- **RLE convention:** 1-based start index + run length, flattened in column-major order (`order='F'`).
- **Empty/NaN `EncodedPixels`:** Decodes to an all-zero mask.
- **Test set:** `test_images/` is unlabeled competition input — never include as supervised training data.

## GC10-DET (`pascal_voc_xml`)

- Standard Pascal VOC XML `<size>` + `<object><name>...<bndbox><xmin/ymin/xmax/ymax>`.
- Original pinyin class names (`1_chongkong` .. `10_yaozhe`) are preserved verbatim.
- Mirror archives can vary; run `inspect_dataset.py --dataset gc10_det` first.

## NEU-DET Roboflow (`coco_json`)

- Preferred export format: COCO JSON (`_annotations.coco.json` inside `train/`, `valid/`, `test/`).
- Bounding box format in COCO is `[x_min, y_min, width, height]`, converted to `BoundingBox(x_min, y_min, x_min + width, y_min + height)`.
- Confirm whether all 6 original university classes (`rolled-in_scale` included) are present after download.

## SD-saliency-900 (`binary_mask`)

- Binary foreground/background saliency maps (`0`/`1` or `0`/`255`).
- Do **not** mix saliency labels with semantic defect class IDs.
