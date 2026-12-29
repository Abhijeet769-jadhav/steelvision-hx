"""PyTorch-native dataset, anchor-free target encoder/decoder, loss, and trainer for SteelLiteP2Detector.

Pure NumPy target encoding and box decoding run without PyTorch so unit tests stay CPU-safe.
Training uses lazy ``torch`` imports with automatic CUDA AMP / CPU fallback.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from steelvision.data.schemas import BoundingBox
from steelvision.inference.tiling_infer import non_max_suppression
from steelvision.models.interfaces import DetectionPrediction
from steelvision.models.p2_detector import (
    P2DetectorConfig,
    _require_torch,
    build_steel_lite_p2_model,
    count_parameters,
    load_p2_checkpoint,
    save_p2_checkpoint,
)
from steelvision.preprocessing.augmentation import augment_sample
from steelvision.preprocessing.image_io import load_image
from steelvision.training.config import TrainingConfig

LEVEL_STRIDES: dict[str, int] = {"p2": 4, "p3": 8, "p4": 16}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def load_yolo_label_file(label_path: Path, img_w: int, img_h: int) -> list[BoundingBox]:
    """Load YOLO normalized labels (``cls cx cy w h``) as pixel ``BoundingBox`` list."""
    if not label_path.is_file():
        return []
    boxes: list[BoundingBox] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(v) for v in parts[1:])
        px_w = bw * img_w
        px_h = bh * img_h
        x0 = cx * img_w - px_w / 2.0
        y0 = cy * img_h - px_h / 2.0
        boxes.append(
            BoundingBox(
                class_id=cls_id,
                x_min=max(0.0, x0),
                y_min=max(0.0, y0),
                x_max=min(float(img_w), x0 + px_w),
                y_max=min(float(img_h), y0 + px_h),
            )
        )
    return boxes


def assign_level(box_max_dim_px: float, *, use_p2_head: bool = True) -> str:
    """Assign a defect box to a feature pyramid level based on its maximum pixel span."""
    if box_max_dim_px < 48.0:
        return "p2" if use_p2_head else "p3"
    if box_max_dim_px < 128.0:
        return "p3"
    return "p4"


def encode_p2_targets(
    boxes: list[BoundingBox],
    *,
    img_size: int,
    num_classes: int,
    use_p2_head: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Encode pixel bounding boxes into anchor-free multi-scale NumPy target tensors.

    Target layout per level ``L`` with grid ``(G, G)`` where ``G = img_size // stride``:
    - ``obj``: ``(1, G, G)`` float32 binary objectness
    - ``cls``: ``(num_classes, G, G)`` float32 one-hot class target
    - ``box``: ``(4, G, G)`` float32 ``(dx, dy, log(w/stride), log(h/stride))``
    """
    levels = ("p2", "p3", "p4") if use_p2_head else ("p3", "p4")
    targets: dict[str, dict[str, np.ndarray]] = {}
    for lvl in levels:
        stride = LEVEL_STRIDES[lvl]
        grid = max(1, img_size // stride)
        targets[lvl] = {
            "obj": np.zeros((1, grid, grid), dtype=np.float32),
            "cls": np.zeros((num_classes, grid, grid), dtype=np.float32),
            "box": np.zeros((4, grid, grid), dtype=np.float32),
        }

    for box in boxes:
        bw = box.width
        bh = box.height
        if bw <= 0.0 or bh <= 0.0:
            continue
        cls_id = int(box.class_id)
        if not (0 <= cls_id < num_classes):
            continue
        lvl = assign_level(max(bw, bh), use_p2_head=use_p2_head)
        stride = LEVEL_STRIDES[lvl]
        grid = targets[lvl]["obj"].shape[1]

        cx = (box.x_min + box.x_max) * 0.5
        cy = (box.y_min + box.y_max) * 0.5
        gx_f = cx / stride
        gy_f = cy / stride
        gx = int(min(grid - 1, max(0, math.floor(gx_f))))
        gy = int(min(grid - 1, max(0, math.floor(gy_f))))

        targets[lvl]["obj"][0, gy, gx] = 1.0
        targets[lvl]["cls"][:, gy, gx] = 0.0
        targets[lvl]["cls"][cls_id, gy, gx] = 1.0
        targets[lvl]["box"][0, gy, gx] = float(gx_f - gx)
        targets[lvl]["box"][1, gy, gx] = float(gy_f - gy)
        targets[lvl]["box"][2, gy, gx] = float(math.log(max(bw / stride, 1e-4)))
        targets[lvl]["box"][3, gy, gx] = float(math.log(max(bh / stride, 1e-4)))

    return targets


def decode_p2_predictions(
    outputs: dict[str, dict[str, np.ndarray]],
    *,
    img_size: int,
    conf_threshold: float = 0.25,
    nms_iou_threshold: float = 0.50,
    already_sigmoid: bool = False,
) -> list[DetectionPrediction]:
    """Decode single-image multi-scale ``SteelLiteP2Detector`` outputs into global boxes."""
    raw: list[DetectionPrediction] = []
    for lvl, tensors in outputs.items():
        if lvl not in LEVEL_STRIDES:
            continue
        stride = LEVEL_STRIDES[lvl]
        obj_map = tensors["obj"][0] if already_sigmoid else _sigmoid(tensors["obj"][0])
        cls_map = tensors["cls"] if already_sigmoid else _sigmoid(tensors["cls"])
        box_map = tensors["box"]

        ys, xs = np.where(obj_map >= conf_threshold)
        for gy, gx in zip(ys.tolist(), xs.tolist(), strict=True):
            obj_score = float(obj_map[gy, gx])
            cls_probs = cls_map[:, gy, gx]
            cls_id = int(np.argmax(cls_probs))
            score = obj_score * float(cls_probs[cls_id])
            if score < conf_threshold:
                continue
            dx, dy, log_w, log_h = (float(box_map[k, gy, gx]) for k in range(4))
            cx = (gx + dx) * stride
            cy = (gy + dy) * stride
            bw = math.exp(min(max(log_w, -6.0), 6.0)) * stride
            bh = math.exp(min(max(log_h, -6.0), 6.0)) * stride
            x0 = max(0.0, min(float(img_size), cx - bw * 0.5))
            y0 = max(0.0, min(float(img_size), cy - bh * 0.5))
            x1 = max(0.0, min(float(img_size), cx + bw * 0.5))
            y1 = max(0.0, min(float(img_size), cy + bh * 0.5))
            if x1 > x0 and y1 > y0:
                raw.append(
                    DetectionPrediction(
                        class_id=cls_id,
                        score=score,
                        x_min=x0,
                        y_min=y0,
                        x_max=x1,
                        y_max=y1,
                    )
                )
    return non_max_suppression(raw, iou_threshold=nms_iou_threshold, score_threshold=conf_threshold)


def _letterbox_boxes(boxes: list[BoundingBox], meta: dict[str, float | int]) -> list[BoundingBox]:
    scale = float(meta["scale"])
    pad_l = float(meta["pad_left"])
    pad_t = float(meta["pad_top"])
    return [
        BoundingBox(
            class_id=b.class_id,
            x_min=b.x_min * scale + pad_l,
            y_min=b.y_min * scale + pad_t,
            x_max=b.x_max * scale + pad_l,
            y_max=b.y_max * scale + pad_t,
            label=b.label,
        )
        for b in boxes
    ]


def _compute_p2_loss(
    outputs: dict[str, dict[str, Any]],
    targets: dict[str, dict[str, Any]],
    *,
    torch_mod: Any,
    nn_mod: Any,
    box_weight: float = 2.0,
    cls_weight: float = 1.0,
    obj_weight: float = 1.0,
) -> tuple[Any, dict[str, float]]:
    bce = nn_mod.BCEWithLogitsLoss(reduction="mean")
    smooth_l1 = nn_mod.SmoothL1Loss(reduction="mean")
    total_obj = 0.0
    total_cls = 0.0
    total_box = 0.0
    device = next(iter(outputs.values()))["obj"].device
    loss_acc = torch_mod.zeros((), device=device)

    for lvl, pred in outputs.items():
        tgt = targets[lvl]
        obj_tgt = tgt["obj"].to(device)
        cls_tgt = tgt["cls"].to(device)
        box_tgt = tgt["box"].to(device)

        obj_loss = bce(pred["obj"], obj_tgt)
        pos_mask = obj_tgt.squeeze(1) > 0.5  # (B, H, W)
        if bool(pos_mask.any()):
            cls_pred_pos = pred["cls"].permute(0, 2, 3, 1)[pos_mask]
            cls_tgt_pos = cls_tgt.permute(0, 2, 3, 1)[pos_mask]
            cls_loss = bce(cls_pred_pos, cls_tgt_pos)
            box_pred_pos = pred["box"].permute(0, 2, 3, 1)[pos_mask]
            box_tgt_pos = box_tgt.permute(0, 2, 3, 1)[pos_mask]
            box_loss = smooth_l1(box_pred_pos, box_tgt_pos)
        else:
            cls_loss = torch_mod.zeros((), device=device)
            box_loss = torch_mod.zeros((), device=device)

        loss_acc = loss_acc + obj_weight * obj_loss + cls_weight * cls_loss + box_weight * box_loss
        total_obj += float(obj_loss.detach().cpu())
        total_cls += float(cls_loss.detach().cpu())
        total_box += float(box_loss.detach().cpu())

    n_lvl = float(max(1, len(outputs)))
    return loss_acc, {
        "loss": float(loss_acc.detach().cpu()),
        "obj_loss": total_obj / n_lvl,
        "cls_loss": total_cls / n_lvl,
        "box_loss": total_box / n_lvl,
    }


def _collate_p2_batch(
    batch: list[tuple[Any, dict[str, dict[str, Any]]]],
) -> tuple[Any, dict[str, dict[str, Any]]]:
    torch, _ = _require_torch()
    imgs = torch.stack([item[0] for item in batch], dim=0)
    levels = list(batch[0][1].keys())
    batched_targets: dict[str, dict[str, Any]] = {}
    for lvl in levels:
        batched_targets[lvl] = {
            key: torch.stack([item[1][lvl][key] for item in batch], dim=0)
            for key in ("obj", "cls", "box")
        }
    return imgs, batched_targets


def _prepare_p2_sample(
    image: np.ndarray,
    boxes: list[BoundingBox],
    *,
    imgsz: int,
    split_key: str,
    seed: int,
    pad_value: int = 0,
) -> tuple[np.ndarray, list[BoundingBox]]:
    """Resize first, augment only real pixels (no padded-border artifacts), then letterbox pad."""
    orig_h, orig_w = image.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Invalid image shape: {image.shape}")

    scale = min(imgsz / orig_w, imgsz / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = np.array(
        Image.fromarray(image).resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    )
    scaled_boxes = [
        BoundingBox(
            class_id=b.class_id,
            x_min=b.x_min * scale,
            y_min=b.y_min * scale,
            x_max=b.x_max * scale,
            y_max=b.y_max * scale,
            label=b.label,
        )
        for b in boxes
    ]

    aug_img, aug_boxes, _ = augment_sample(
        resized,
        scaled_boxes,
        split=split_key,
        seed=seed,
    )

    pad_top = (imgsz - new_h) // 2
    pad_bottom = imgsz - new_h - pad_top
    pad_left = (imgsz - new_w) // 2
    pad_right = imgsz - new_w - pad_left
    pad_spec = (
        ((pad_top, pad_bottom), (pad_left, pad_right))
        if aug_img.ndim == 2
        else ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
    )
    canvas = np.pad(aug_img, pad_spec, mode="constant", constant_values=pad_value)
    final_boxes = [
        BoundingBox(
            class_id=b.class_id,
            x_min=b.x_min + pad_left,
            y_min=b.y_min + pad_top,
            x_max=b.x_max + pad_left,
            y_max=b.y_max + pad_top,
            label=b.label,
        )
        for b in (aug_boxes or [])
    ]
    return canvas, final_boxes


class _YoloDetectionDataset:
    """Module-level picklable dataset for ``SteelLiteP2Detector`` training/validation."""

    def __init__(
        self,
        *,
        data_root: Path,
        rel_img_dir: str,
        split_key: str,
        imgsz: int,
        num_classes: int,
        use_p2_head: bool,
        base_seed: int,
    ) -> None:
        self.split_key = split_key
        self.imgsz = imgsz
        self.num_classes = num_classes
        self.use_p2_head = use_p2_head
        self.base_seed = base_seed
        self.epoch = 0
        img_dir = data_root / rel_img_dir
        lbl_dir = data_root / rel_img_dir.replace("images", "labels", 1)
        self.samples: list[tuple[Path, Path]] = []
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                self.samples.append((p, lbl_dir / f"{p.stem}.txt"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Any, dict[str, dict[str, Any]]]:
        torch, _ = _require_torch()
        img_path, lbl_path = self.samples[idx]
        img = load_image(img_path, mode="RGB")
        orig_h, orig_w = img.shape[:2]
        boxes = load_yolo_label_file(lbl_path, orig_w, orig_h)
        canvas, final_boxes = _prepare_p2_sample(
            img,
            boxes,
            imgsz=self.imgsz,
            split_key=self.split_key,
            seed=self.base_seed + self.epoch * 100_000 + idx,
        )
        raw_targets = encode_p2_targets(
            final_boxes,
            img_size=self.imgsz,
            num_classes=self.num_classes,
            use_p2_head=self.use_p2_head,
        )
        img_tensor = torch.from_numpy(canvas.transpose(2, 0, 1).copy()).float() / 255.0
        tgt_tensors = {
            lvl: {k: torch.from_numpy(v) for k, v in td.items()} for lvl, td in raw_targets.items()
        }
        return img_tensor, tgt_tensors


def run_p2_training(cfg: TrainingConfig) -> dict[str, Any]:
    """Train ``SteelLiteP2Detector`` on a YOLO-formatted dataset with AMP/CPU fallback."""
    torch, nn = _require_torch()
    from torch.utils.data import DataLoader

    data_cfg = yaml.safe_load(Path(cfg.data_yaml).read_text(encoding="utf-8"))
    data_root = Path(data_cfg.get("path", Path(cfg.data_yaml).parent))
    names = data_cfg.get("names", {})
    num_classes = int(data_cfg.get("nc", len(names)))
    use_p2_head = bool(cfg.extra.get("use_p2_head", True))
    use_se_attention = bool(cfg.extra.get("use_se_attention", False))

    train_ds = _YoloDetectionDataset(
        data_root=data_root,
        rel_img_dir=data_cfg["train"],
        split_key="train",
        imgsz=cfg.imgsz,
        num_classes=num_classes,
        use_p2_head=use_p2_head,
        base_seed=cfg.seed,
    )
    val_ds = _YoloDetectionDataset(
        data_root=data_root,
        rel_img_dir=data_cfg["val"],
        split_key="val",
        imgsz=cfg.imgsz,
        num_classes=num_classes,
        use_p2_head=use_p2_head,
        base_seed=cfg.seed,
    )
    if len(train_ds) == 0:
        raise ValueError(f"No training images found for {cfg.data_yaml}")

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    default_workers = 2 if device.type == "cuda" else 0
    num_workers = int(cfg.extra.get("num_workers", default_workers))
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_collate_p2_batch,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_collate_p2_batch,
        )
        if len(val_ds) > 0
        else None
    )

    if cfg.resume_checkpoint:
        model, model_cfg, _ = load_p2_checkpoint(cfg.resume_checkpoint, map_location=str(device))
    else:
        model_cfg = P2DetectorConfig(
            num_classes=num_classes,
            use_p2_head=use_p2_head,
            use_se_attention=use_se_attention,
        )
        model = build_steel_lite_p2_model(model_cfg)
    model = model.to(device)
    param_count = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr0, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    print(
        f"[P2] device={device} | amp={use_amp} | workers={num_workers} | "
        f"train={len(train_ds)} | val={len(val_ds)} | imgsz={cfg.imgsz} | "
        f"batch={cfg.batch_size} | params={param_count:,}",
        flush=True,
    )

    save_dir = Path(cfg.output_root) / cfg.experiment_name
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    csv_log = save_dir / "results.csv"

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    with csv_log.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "epoch_seconds"])

        for epoch in range(1, cfg.epochs + 1):
            train_ds.epoch = epoch
            t0 = time.perf_counter()
            model.train()
            train_loss_sum = 0.0
            n_train_batches = len(train_loader)
            for step, (imgs, targets) in enumerate(train_loader, start=1):
                imgs = imgs.to(device, non_blocking=pin_memory)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    outputs = model(imgs)
                    loss, stats = _compute_p2_loss(outputs, targets, torch_mod=torch, nn_mod=nn)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                train_loss_sum += stats["loss"]
                if epoch == 1 and (step == 1 or step % 50 == 0):
                    print(
                        f"[P2] Epoch 1/{cfg.epochs} batch {step}/{n_train_batches} | "
                        f"loss={stats['loss']:.4f} | {time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

            train_loss = train_loss_sum / max(1, n_train_batches)
            val_loss = train_loss
            if val_loader is not None:
                model.eval()
                val_sum = 0.0
                with torch.no_grad():
                    for imgs, targets in val_loader:
                        imgs = imgs.to(device, non_blocking=pin_memory)
                        outputs = model(imgs)
                        _, vstats = _compute_p2_loss(outputs, targets, torch_mod=torch, nn_mod=nn)
                        val_sum += vstats["loss"]
                val_loss = val_sum / max(1, len(val_loader))

            cur_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            elapsed = time.perf_counter() - t0
            print(
                f"[P2] Epoch {epoch}/{cfg.epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | lr={cur_lr:.6f} | {elapsed:.1f}s",
                flush=True,
            )
            writer.writerow(
                [
                    epoch,
                    round(train_loss, 6),
                    round(val_loss, 6),
                    round(cur_lr, 8),
                    round(elapsed, 3),
                ]
            )
            handle.flush()
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "lr": cur_lr,
                }
            )

            save_p2_checkpoint(
                model,
                model_cfg,
                weights_dir / "last.pt",
                metadata={"epoch": epoch, "val_loss": val_loss},
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_no_improve = 0
                save_p2_checkpoint(
                    model,
                    model_cfg,
                    weights_dir / "best.pt",
                    metadata={"epoch": epoch, "val_loss": val_loss},
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= cfg.patience:
                    break

    return {
        "model_id": cfg.model_id,
        "device": str(device),
        "amp_enabled": use_amp,
        "parameters": count_parameters(model),
        "save_dir": str(save_dir),
        "best_weights": str(weights_dir / "best.pt"),
        "last_weights": str(weights_dir / "last.pt"),
        "results_csv": str(csv_log),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "epochs_completed": len(history),
        "history_tail": history[-5:],
    }
