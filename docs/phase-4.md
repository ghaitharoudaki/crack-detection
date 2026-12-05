# Phase 4: Main pipeline and crack-enhancement methods

**Status:** Complete.

## What was implemented

- Added `src/methods.py` with the Sobel magnitude (M1), dark-line LoG (M2),
  median-background subtraction (M3), and Butterworth high-pass (M4) response
  paths plus `detect_cracks`.
- The detector returns all requested intermediate arrays, binary masks,
  red-overlay output, cracked-area percentage, and per-stage timings.
- Added pipeline settings to `config.py` for equalization, denoising,
  thresholding, component filtering, LoG, local-background, and Butterworth
  behavior.
- Added `src/visualize.py` for an eight-panel stage figure and
  `scripts/run_single.py` to process and display or save a supplied image.
- Added `tests/test_methods.py` to cover all four methods, output contracts,
  resize behavior, threshold selection, and invalid inputs.

## Design decisions

- Inputs are resized with aspect ratio preserved to `Config.max_own_photo_side`
  before processing. The returned overlay and intermediate stages use that
  processing resolution.
- The enhancement responses are clipped to non-negative crack evidence and
  linearly normalized to `[0, 255]`. Otsu is the default; percentile threshold
  is available through configuration.
- M2 keeps the positive LoG response for dark lines. M4 keeps the negative
  high-pass output. M1 uses unsigned gradient magnitude.
- `denoise_method` supports `median`, `gaussian`, and `none`; component
  filtering can be disabled for controlled comparisons.
- The repository has no CFD files or own photos, so representative dataset
  evaluation was not performed in this phase.

## Commands and results

- `python -m pytest -q` — **56 passed**.
- `python -m compileall -q src tests scripts` — passed.
- `git diff --cached --check` — passed.
- A `run_single.py` smoke test used a temporary 80x100 synthetic RGB image
  with a four-pixel dark vertical line. `--method m3 --save` exited
  successfully, created the stage figure, and reported **2.850%** crack area.
