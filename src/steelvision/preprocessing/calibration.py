"""Optional optical calibration metadata and physical-scale calculations.

Never estimate physical defect sizes from public datasets lacking verified optics metadata.
Unset values always report ``"UNKNOWN"``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from steelvision.config.loader import load_yaml

UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class OpticalCalibration:
    """Optional physical camera/conveyor calibration metadata."""

    dataset_or_rig_id: str = "uncalibrated"
    sensor_width_px: int | None = None
    sensor_height_px: int | None = None
    field_width_mm: float | None = None
    field_height_mm: float | None = None
    lens: str | None = None
    working_distance_mm: float | None = None
    conveyor_speed_mm_per_s: float | None = None
    exposure_seconds: float | None = None
    frame_rate_fps: float | None = None
    calibration_date: str | None = None
    calibration_method: str | None = None
    notes: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path) -> OpticalCalibration:
        """Load calibration metadata from a YAML file containing a ``calibration`` mapping."""
        data = load_yaml(path)
        block = data.get("calibration", data)
        if not isinstance(block, dict):
            raise ValueError(f"Expected a mapping in calibration config: {path}")
        return cls(
            dataset_or_rig_id=str(block.get("dataset_or_rig_id") or "uncalibrated"),
            sensor_width_px=(
                int(block["sensor_width_px"]) if block.get("sensor_width_px") is not None else None
            ),
            sensor_height_px=(
                int(block["sensor_height_px"])
                if block.get("sensor_height_px") is not None
                else None
            ),
            field_width_mm=(
                float(block["field_width_mm"]) if block.get("field_width_mm") is not None else None
            ),
            field_height_mm=(
                float(block["field_height_mm"])
                if block.get("field_height_mm") is not None
                else None
            ),
            lens=str(block["lens"]) if block.get("lens") is not None else None,
            working_distance_mm=(
                float(block["working_distance_mm"])
                if block.get("working_distance_mm") is not None
                else None
            ),
            conveyor_speed_mm_per_s=(
                float(block["conveyor_speed_mm_per_s"])
                if block.get("conveyor_speed_mm_per_s") is not None
                else None
            ),
            exposure_seconds=(
                float(block["exposure_seconds"])
                if block.get("exposure_seconds") is not None
                else None
            ),
            frame_rate_fps=(
                float(block["frame_rate_fps"]) if block.get("frame_rate_fps") is not None else None
            ),
            calibration_date=(
                str(block["calibration_date"])
                if block.get("calibration_date") is not None
                else None
            ),
            calibration_method=(
                str(block["calibration_method"])
                if block.get("calibration_method") is not None
                else None
            ),
            notes=str(block.get("notes") or "").strip(),
        )

    def mm_per_pixel_x(self) -> float | str:
        """Return horizontal mm/pixel if field width and sensor width are calibrated."""
        if not self.field_width_mm or not self.sensor_width_px:
            return UNKNOWN
        if self.field_width_mm <= 0 or self.sensor_width_px <= 0:
            raise ValueError("Calibration width values must be positive.")
        return self.field_width_mm / self.sensor_width_px

    def mm_per_pixel_y(self) -> float | str:
        """Return vertical mm/pixel if field height and sensor height are calibrated."""
        if not self.field_height_mm or not self.sensor_height_px:
            return UNKNOWN
        if self.field_height_mm <= 0 or self.sensor_height_px <= 0:
            raise ValueError("Calibration height values must be positive.")
        return self.field_height_mm / self.sensor_height_px

    def motion_blur_mm(self) -> float | str:
        """Return theoretical linear motion blur in mm if speed and exposure are known."""
        if self.conveyor_speed_mm_per_s is None or self.exposure_seconds is None:
            return UNKNOWN
        if self.conveyor_speed_mm_per_s < 0 or self.exposure_seconds < 0:
            raise ValueError("Conveyor speed and exposure duration must be non-negative.")
        return self.conveyor_speed_mm_per_s * self.exposure_seconds

    def pixels_for_defect_mm(self, defect_size_mm: float = 0.5) -> dict[str, float | str]:
        """Return theoretical pixel span for ``defect_size_mm`` (does not guarantee detection)."""
        if defect_size_mm <= 0:
            raise ValueError("defect_size_mm must be positive.")
        mx = self.mm_per_pixel_x()
        my = self.mm_per_pixel_y()
        return {
            "x_pixels": UNKNOWN if isinstance(mx, str) else defect_size_mm / mx,
            "y_pixels": UNKNOWN if isinstance(my, str) else defect_size_mm / my,
        }

    def summary(self) -> dict[str, Any]:
        """Return JSON-serializable calibration summary with derived metrics or UNKNOWN."""
        return {
            **asdict(self),
            "mm_per_pixel_x": self.mm_per_pixel_x(),
            "mm_per_pixel_y": self.mm_per_pixel_y(),
            "motion_blur_mm": self.motion_blur_mm(),
            "pixels_for_0_5mm_defect": self.pixels_for_defect_mm(0.5),
            "physical_0_5mm_validated": False,
        }
