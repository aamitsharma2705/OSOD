# OSOD (Open-Set Object Detection)

## Spec (per request)
- Architecture: Faster R-CNN only.
- Modules: Implement Sections 3.2, 3.3, 3.4 (paper).
- Losses: Eq. (2), (5), (7), (8) exactly.
- CLIP: Text encoder only, frozen, class names only, 1024-D.
- Data splits: VOC–COCO T1 and T2 exactly.
- Hyperparameters: Use exactly the reported values.
- Evaluation: Paper metrics + entropy threshold = 0.85.

## Quickstart (Poetry)
1) Install Poetry (one time):
   - Homebrew: `brew install poetry`
   - Or pipx: `pipx install poetry`
2) From project root:
   ```bash
   cd /Users/shivaninagpal/Documents/Amit/Project/vision/OSOD
   # If you want Poetry to use an existing venv:
   poetry env use .venv/bin/python
   poetry install --with dev
   ```
3) Add code under `src/` and run with:
   ```bash
   poetry run python -m src.main
   ```

## Tooling
- Format: `poetry run black .`
- Lint: `poetry run ruff check .` (auto-fix with `--fix`)
- Types: `poetry run mypy .`
- Tests: `poetry run pytest`

## Notes
- `pyproject.toml` uses Poetry; dev deps are in the `dev` group.
- `.gitignore` excludes venv, caches, data. Keep datasets/weights under `data/`.
- Populate `data/` with VOC–COCO T1/T2 splits and class-name text prompts for CLIP.
