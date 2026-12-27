"""Pure NumPy object-detection evaluation metrics (never fabricates scores)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from steelvision.data.schemas import BoundingBox
from steelvision.data.taxonomy import compute_pixel_size_bucket
from steelvision.models.interfaces import DetectionPrediction


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between ``(N, 4)`` and ``(M, 4)`` xyxy arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float64)
    x0 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y0 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x1 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y1 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_ap_voc(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute all-point interpolated Average Precision (AP)."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


def evaluate_detections(
    ground_truth: dict[str, list[BoundingBox]],
    predictions: dict[str, list[DetectionPrediction]],
    *,
    num_classes: int,
    class_names: dict[int, str] | None = None,
    conf_threshold: float = 0.25,
    iou_thresholds: tuple[float, ...] = tuple(np.round(np.arange(0.50, 0.96, 0.05), 2)),
) -> dict[str, Any]:
    """Compute mAP50, mAP50-95, P/R/F1, per-class AP, confusion matrix, and size-bucket recall."""
    all_images = sorted(set(ground_truth.keys()) | set(predictions.keys()))
    names = class_names or {i: f"class_{i}" for i in range(num_classes)}

    def _ap_for_class_at_iou(cls_id: int, iou_thr: float) -> float:
        gt_by_img: dict[str, np.ndarray] = {}
        matched: dict[str, np.ndarray] = {}
        total_gt = 0
        for img_id in all_images:
            gts = [b for b in ground_truth.get(img_id, []) if int(b.class_id) == cls_id]
            if gts:
                arr = np.array(
                    [[b.x_min, b.y_min, b.x_max, b.y_max] for b in gts], dtype=np.float64
                )
                gt_by_img[img_id] = arr
                matched[img_id] = np.zeros(len(gts), dtype=bool)
                total_gt += len(gts)

        if total_gt == 0:
            return 0.0

        preds: list[tuple[float, str, np.ndarray]] = []
        for img_id in all_images:
            for p in predictions.get(img_id, []):
                if p.class_id == cls_id:
                    preds.append(
                        (
                            float(p.score),
                            img_id,
                            np.array([[p.x_min, p.y_min, p.x_max, p.y_max]], dtype=np.float64),
                        )
                    )
        if not preds:
            return 0.0

        preds.sort(key=lambda item: item[0], reverse=True)
        tp = np.zeros(len(preds), dtype=np.float64)
        fp = np.zeros(len(preds), dtype=np.float64)
        for i, (_, img_id, pbox) in enumerate(preds):
            gboxes = gt_by_img.get(img_id)
            if gboxes is None:
                fp[i] = 1.0
                continue
            ious = compute_iou_matrix(pbox, gboxes)[0]
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thr and not matched[img_id][best_j]:
                tp[i] = 1.0
                matched[img_id][best_j] = True
            else:
                fp[i] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        rec = cum_tp / float(total_gt)
        prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        return compute_ap_voc(rec, prec)

    present_classes = sorted({int(b.class_id) for boxes in ground_truth.values() for b in boxes})
    per_class_ap50: dict[str, float] = {}
    ap_matrix: list[float] = []
    for cid in present_classes:
        ap50 = _ap_for_class_at_iou(cid, 0.50)
        per_class_ap50[names.get(cid, str(cid))] = round(ap50, 5)
        ap_matrix.extend(_ap_for_class_at_iou(cid, thr) for thr in iou_thresholds)

    map50 = float(np.mean(list(per_class_ap50.values()))) if per_class_ap50 else 0.0
    map50_95 = float(np.mean(ap_matrix)) if ap_matrix else 0.0

    # Operating-point confusion matrix (+ background index = num_classes), TP/FP/FN, size buckets
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    bucket_gt: dict[str, int] = defaultdict(int)
    bucket_tp: dict[str, int] = defaultdict(int)
    total_tp = total_fp = total_fn = 0

    for img_id in all_images:
        gts = ground_truth.get(img_id, [])
        preds = [p for p in predictions.get(img_id, []) if p.score >= conf_threshold]
        preds.sort(key=lambda p: p.score, reverse=True)
        gt_matched = [False] * len(gts)

        gt_arr = (
            np.array([[b.x_min, b.y_min, b.x_max, b.y_max] for b in gts], dtype=np.float64)
            if gts
            else np.zeros((0, 4), dtype=np.float64)
        )
        for p in preds:
            if len(gts) == 0:
                total_fp += 1
                if 0 <= p.class_id < num_classes:
                    cm[num_classes, p.class_id] += 1
                continue
            p_arr = np.array([[p.x_min, p.y_min, p.x_max, p.y_max]], dtype=np.float64)
            ious = compute_iou_matrix(p_arr, gt_arr)[0]
            best_j = int(np.argmax(ious))
            if ious[best_j] >= 0.50 and not gt_matched[best_j]:
                gt_cls = int(gts[best_j].class_id)
                gt_matched[best_j] = True
                if 0 <= gt_cls < num_classes and 0 <= p.class_id < num_classes:
                    cm[gt_cls, p.class_id] += 1
                if gt_cls == p.class_id:
                    total_tp += 1
                    bucket_tp[compute_pixel_size_bucket(gts[best_j].area)] += 1
                else:
                    total_fp += 1
                    total_fn += 1
            else:
                total_fp += 1
                if 0 <= p.class_id < num_classes:
                    cm[num_classes, p.class_id] += 1

        for j, b in enumerate(gts):
            bucket_gt[compute_pixel_size_bucket(b.area)] += 1
            if not gt_matched[j]:
                total_fn += 1
                gt_cls = int(b.class_id)
                if 0 <= gt_cls < num_classes:
                    cm[gt_cls, num_classes] += 1

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = (2 * precision * recall) / max(1e-12, precision + recall)
    size_recall = {
        bucket: round(bucket_tp[bucket] / bucket_gt[bucket], 5)
        for bucket in sorted(bucket_gt.keys())
        if bucket_gt[bucket] > 0
    }

    return {
        "map50": round(map50, 5),
        "map50_95": round(map50_95, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "conf_threshold": conf_threshold,
        "per_class_ap50": per_class_ap50,
        "small_defect_recall_by_pixel_area": size_recall,
        "confusion_matrix": cm.tolist(),
        "evaluated_images": len(all_images),
    }
