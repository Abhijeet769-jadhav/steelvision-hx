# Storage Strategy (Phase 2.0 — Cross-Platform)

Each profile in `configs/storage.yaml` declares an explicit `path_flavor` (`native`, `windows`, or `posix`):
- POSIX Colab paths (`/content/...`) stay `PurePosixPath` on Windows dry-runs and never convert into `C:\content\...`.
- Foreign-OS profiles raise `ConfigError` on `ensure_directories()` and skip local disk probing (`free_gb=foreign_os_not_probed`).

## Profiles

| Profile | `path_flavor` | `data_root` | Purpose |
|---|---|---|---|
| `local` | `native` | `<repo>/data` | Lightweight offline testing / dev |
| `local_windows` | `windows` | `D:/steelvision-data` | Preferred local dataset storage (keeps nearly full `C:` clean) |
| `colab` | `posix` | `/content/drive/MyDrive/SteelVision-HX/data` | Hybrid: persistent Drive + fast extraction on `/content/steelvision-data/extracted` |
| `colab_runtime` | `posix` | `/content/steelvision-data` | Fast ephemeral Colab SSD |
| `colab_drive` | `posix` | `/content/drive/MyDrive/SteelVision-HX/data` | Full persistent Drive (requires `STEELVISION_WORKSPACE`) |
| `test` | `native` | `<repo>/data_test` | Placeholder roots (tests use `tmp_path`) |

## Workspace Separation

Keep the Git repository workspace (`C:\Users\admin\steelvision-hx` locally or `/content/steelvision-hx` on Colab) separate from multi-gigabyte dataset storage (`D:/steelvision-data` or `/content/drive/MyDrive/SteelVision-HX/data`).

## Safety Defaults (`configs/storage.yaml`)

- `minimum_free_gb: 2.0` (adjustable via `--safety-margin-gb`)
- `overwrite_existing: false`
- `verify_checksums: true`
- `safe_extraction: true`
- Relative storage config overrides reject `..` traversal.

## Local Disk Note (`2026-12-27`)

- `C:` free: `~8.31 GB` (do **not** store real datasets here)
- `D:` free: `~64.38 GB` (use `--storage-profile local_windows`)
