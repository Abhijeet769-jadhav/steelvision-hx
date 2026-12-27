# Industrial Requirements & Physical Calibration (Phase 2.0)

> **Important:** The nominal **0.5 mm** defect target is a **future deployment requirement**, NOT a demonstrated capability. No public dataset (`severstal`, `gc10_det`, `neu_det`, `sd_saliency`) provides calibrated `mm_per_pixel` metadata.

## Calibration Configuration (`configs/calibration.example.yaml` & `src/steelvision/preprocessing/calibration.py`)

Optional metadata supported by `OpticalCalibration`:
- `sensor_width_px`, `sensor_height_px`
- `field_width_mm`, `field_height_mm`
- `lens`, `working_distance_mm`
- `conveyor_speed_mm_per_s`, `exposure_seconds`, `frame_rate_fps`
- `calibration_date`, `calibration_method`

Formulas implemented (return `"UNKNOWN"` whenever inputs are unset):

```text
mm_per_pixel_x = field_width_mm / sensor_width_px
mm_per_pixel_y = field_height_mm / sensor_height_px
motion_blur_mm = conveyor_speed_mm_per_s * exposure_seconds
```

## Caveats

- Pixel coverage alone does **not** guarantee defect detection — motion blur, contrast, specular lighting, optics MTF, noise, and model behavior all govern real detectability.
- Digital tiling does **not** prove physical 0.5 mm detectability.
- No industrial camera/PLC hardware integration is performed in Phase 2.0.
