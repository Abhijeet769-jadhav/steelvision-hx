# Git Workflow & Reproducibility

## Branching & Commits

- Default branch: `main`.
- Use short-lived feature branches for Phase 2+ changes (e.g., `feat/baseline-unet`, `fix/gc10-xml-parser`).
- Use clear, imperative commit messages (e.g., `chore: establish SteelVision-HX phase 1 foundation`).
- Never run destructive Git commands (`git reset --hard`, force pushes, or history rewriting) without explicit authorization.

## Excluded Artifacts (Never Commit)

Protected by `.gitignore`:
- **Secrets:** `.env`, `.env.*` (except `.env.example`), `kaggle.json`, `.kaggle/`, `*credentials*.json`, `*secret*`, `*token*`, `*.key`, `*.pem`.
- **Datasets & archives:** `data/*` (except `data/.gitkeep` and `data/README.md`), `*.zip`, `*.tar*`, `*.7z`, `*.parquet`.
- **Model weights & outputs:** `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.engine`, `*.safetensors`, `*.h5`, `outputs/*`, `reports/*`, `checkpoints/`, `weights/`.
- **Caches & IDE files:** `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.ipynb_checkpoints/`, `.DS_Store`, `Thumbs.db`.

Small synthetic test fixtures should be generated dynamically inside `tmp_path` during `pytest` runs whenever possible.

## Notebook Handling

- Keep notebooks free of saved credentials and heavy binary cell outputs.
- Clear unnecessary outputs before committing notebooks.
- Validate notebooks with `nbformat.validate` before every commit.

## Recommended Pre-Commit Checks

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

## Future Remote Setup (Only When Authorized)

No remote is configured by default. When you create an authorized remote repository:

```powershell
git remote add origin https://github.com/<your-user>/steelvision-hx.git
git push -u origin main
```
