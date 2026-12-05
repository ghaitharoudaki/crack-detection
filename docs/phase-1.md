# Phase 1: Repository and Dataset Foundations

**Status:** Complete

## What was implemented

- Created the public GitHub repository and cloned it locally.
- Added the complete Crack Detection project structure.
- Added `AGENTS.md`, `README.md`, `IMPLEMENTATION_PLAN.md`, `requirements.txt`, and `.gitignore`.
- Added `config.py` with the initial project-wide configuration as a frozen `Config` dataclass.
- Added `src/io_utils.py` with:
  - RGB image loading and saving
  - Long-side image resizing
  - MATLAB ground-truth inspection
  - CFD ground-truth loading
  - CFD image/ground-truth pair iteration
- Added `src/color.py` with:
  - RGB-to-grayscale conversion using the required weights
  - Red crack-mask overlays
- Added CFD download instructions in `scripts/download_cfd.md`.
- Added `scripts/dataset_stats.py` for reproducible dataset statistics.
- Added a `data/own/README.md` for personal-photo instructions.
- Added `report/outline.md` with the required 15 report sections.
- Downloaded the CrackForest Dataset into `data/raw/CFD/` for local use.

## Dataset inspection

The first CFD ground-truth file was inspected with `scipy.io.loadmat`.

The actual top-level structure is:

```text
groundTruth
  fields=['Segmentation', 'Boundaries']
```

The loader converts the CFD segmentation mask to a boolean array where:

- `Segmentation == 1`: background
- `Segmentation == 2`: crack

The loader was verified on both the real CFD files and a temporary synthetic MAT file.

## Dataset results

Running `scripts/dataset_stats.py` produced:

- Image/ground-truth pairs: `118`
- Resolution: `480 x 320`
- Crack pixels: `292,885`
- Total pixels: `18,124,800`
- Crack percentage: `1.6159%`

## Test results

Command:

```bash
python -m pytest -q
```

Result:

```text
.....                                                                    [100%]
5 passed in 0.88s
```

The tests cover RGB-to-grayscale coefficients, red overlays, aspect-ratio-preserving resize, RGB save/load, and CFD ground-truth conversion.

## Phase exit criteria

- Images and ground truths load correctly.
- The real CFD dataset structure is understood and documented.
- Reproducible dataset statistics run successfully.
- The project has a clean Python dependency setup.
- Phase 1 tests pass.
