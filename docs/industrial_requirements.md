# Industrial Requirements & Physical Defect Traceability

> **Important:** The initial physical defect target of **0.5 mm and larger** is a **future deployment requirement**, NOT a currently demonstrated capability. No public dataset (Severstal, GC10-DET, NEU-DET, SD-saliency-900) supplies calibrated `mm_per_pixel` optics metadata guaranteeing 0.5 mm detection.

## Optical & Acquisition Relationships

Conceptual formulas (require real lens/camera calibration and lighting validation):

```text
mm_per_pixel = field_of_view_mm / image_width_pixels
defect_pixels = defect_size_mm / mm_per_pixel
motion_blur_mm = conveyor_speed_mm_per_second * exposure_seconds
```

## Key Engineering Factors

| Factor | Why It Matters |
|---|---|
| Field of view (FOV) & sensor resolution | Determines `mm_per_pixel` across the strip width |
| Minimum pixels per defect | Small defects (< ~3–5 px across) are vulnerable to noise, compression, and downsampling |
| Conveyor speed & exposure time | Excessive exposure causes directional motion blur masking fine cracks/scratches |
| Frame rate / line rate | Controls overlap or gaps between consecutive captures |
| Illumination geometry | Specular steel reflections can hide or mimic surface defects |
| Optical magnification & working distance | Must keep depth of field compatible with sheet flatness/vibration |
| Camera calibration | Required before mapping pixel coordinates/boxes back to physical mm |
| Acceptance testing | Must test known physical defect artifacts (down to 0.5 mm) at production line speed |

## Do Not Overclaim

Do **not** compute or report physical defect sizes in millimeters from public dataset images unless verified physical scale metadata is provided with the capture rig.
