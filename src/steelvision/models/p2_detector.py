"""Configurable PyTorch-native lightweight P2 small-defect detector (no AGPL dependency).

Uses lazy ``torch`` imports so the SteelVision-HX core package remains CPU-safe and importable
when PyTorch is not installed. Designed for controlled ablation studies:
- Baseline feature pyramid (P3/P4) vs high-resolution P2 head (stride 4) for small defects.
- Optional lightweight Squeeze-and-Excitation (SE) channel attention fusion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class P2DetectorConfig:
    """Architecture hyperparameters for ``SteelLiteP2Detector``."""

    num_classes: int = 10
    in_channels: int = 3
    base_channels: int = 24
    use_p2_head: bool = True
    use_se_attention: bool = False
    anchors_per_location: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_torch() -> Any:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "SteelLiteP2Detector requires PyTorch. Run on Google Colab or install torch separately."
        ) from exc
    return torch, nn


def build_steel_lite_p2_model(cfg: P2DetectorConfig | None = None) -> Any:
    """Build a ``torch.nn.Module`` multi-scale anchor-free P2/P3/P4 detection backbone+head."""
    config = cfg or P2DetectorConfig()
    torch, nn = _require_torch()

    class ConvBNAct(nn.Module):
        def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=k // 2, bias=False),
                nn.BatchNorm2d(c_out),
                nn.SiLU(inplace=True),
            )

        def forward(self, x: Any) -> Any:
            return self.block(x)

    class SEBlock(nn.Module):
        def __init__(self, channels: int, reduction: int = 4) -> None:
            super().__init__()
            hidden = max(4, channels // reduction)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Conv2d(channels, hidden, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, channels, kernel_size=1),
                nn.Sigmoid(),
            )

        def forward(self, x: Any) -> Any:
            return x * self.fc(self.pool(x))

    class DetectionHead(nn.Module):
        def __init__(self, channels: int, num_classes: int) -> None:
            super().__init__()
            self.stem = ConvBNAct(channels, channels, k=3, s=1)
            self.cls_out = nn.Conv2d(channels, num_classes, kernel_size=1)
            self.box_out = nn.Conv2d(channels, 4, kernel_size=1)
            self.obj_out = nn.Conv2d(channels, 1, kernel_size=1)

        def forward(self, feat: Any) -> dict[str, Any]:
            h = self.stem(feat)
            return {"cls": self.cls_out(h), "box": self.box_out(h), "obj": self.obj_out(h)}

    class SteelLiteP2Detector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = config
            c1 = config.base_channels
            c2 = c1 * 2
            c3 = c1 * 4
            c4 = c1 * 8

            # Lightweight stride-2 stem -> P2(stride 4) -> P3(stride 8) -> P4(stride 16)
            self.stem = ConvBNAct(config.in_channels, c1, k=3, s=2)
            self.stage2 = nn.Sequential(ConvBNAct(c1, c2, s=2), ConvBNAct(c2, c2, s=1))
            self.stage3 = nn.Sequential(ConvBNAct(c2, c3, s=2), ConvBNAct(c3, c3, s=1))
            self.stage4 = nn.Sequential(ConvBNAct(c3, c4, s=2), ConvBNAct(c4, c4, s=1))

            fpn_c = c2
            self.lat4 = nn.Conv2d(c4, fpn_c, kernel_size=1)
            self.lat3 = nn.Conv2d(c3, fpn_c, kernel_size=1)
            self.lat2 = nn.Conv2d(c2, fpn_c, kernel_size=1)

            self.smooth3 = ConvBNAct(fpn_c, fpn_c, k=3, s=1)
            self.smooth2 = ConvBNAct(fpn_c, fpn_c, k=3, s=1) if config.use_p2_head else None

            self.attn4 = SEBlock(fpn_c) if config.use_se_attention else nn.Identity()
            self.attn3 = SEBlock(fpn_c) if config.use_se_attention else nn.Identity()
            self.attn2 = (
                SEBlock(fpn_c)
                if (config.use_se_attention and config.use_p2_head)
                else nn.Identity()
            )

            self.head4 = DetectionHead(fpn_c, config.num_classes)
            self.head3 = DetectionHead(fpn_c, config.num_classes)
            self.head2 = DetectionHead(fpn_c, config.num_classes) if config.use_p2_head else None

        def forward(self, x: Any) -> dict[str, dict[str, Any]]:
            c1 = self.stem(x)
            c2 = self.stage2(c1)  # P2 (H/4, W/4)
            c3 = self.stage3(c2)  # P3 (H/8, W/8)
            c4 = self.stage4(c3)  # P4 (H/16, W/16)

            p4 = self.attn4(self.lat4(c4))
            p3 = self.attn3(
                self.smooth3(
                    self.lat3(c3)
                    + torch.nn.functional.interpolate(p4, size=c3.shape[-2:], mode="nearest")
                )
            )
            outputs: dict[str, dict[str, Any]] = {
                "p3": self.head3(p3),
                "p4": self.head4(p4),
            }
            if self.config.use_p2_head and self.smooth2 is not None and self.head2 is not None:
                p2 = self.attn2(
                    self.smooth2(
                        self.lat2(c2)
                        + torch.nn.functional.interpolate(p3, size=c2.shape[-2:], mode="nearest")
                    )
                )
                outputs["p2"] = self.head2(p2)
            return outputs

    return SteelLiteP2Detector()


def count_parameters(model: Any) -> int:
    """Return total trainable parameter count for a PyTorch model."""
    return int(sum(p.numel() for p in model.parameters()))


def save_p2_checkpoint(
    model: Any,
    cfg: P2DetectorConfig,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a portable SteelLiteP2Detector checkpoint dictionary."""
    torch, _ = _require_torch()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        out,
    )
    return out


def load_p2_checkpoint(
    path: str | Path, *, map_location: str = "cpu"
) -> tuple[Any, P2DetectorConfig, dict[str, Any]]:
    """Load a SteelLiteP2Detector checkpoint safely."""
    torch, _ = _require_torch()
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
    cfg = P2DetectorConfig(**ckpt["config"])
    model = build_steel_lite_p2_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model, cfg, dict(ckpt.get("metadata") or {})
