# Phase 6: Parameter and algorithm experiments

**Status:** Experiment runner implemented; actual experiments are blocked pending dataset files.

## What was implemented

- Added `scripts/run_experiments.py` with experiment groups A-D and qualitative
  group E:
  - A compares all four detector methods.
  - B compares histogram equalization and median/Gaussian denoising.
  - C varies LoG sigma, Butterworth cutoff/order, high-pass filter type, and
    median-background window.
  - D varies connectivity, component area/shape settings, and Otsu/percentile
    thresholding.
  - E saves overlays and crack-area percentages for available own photos.
- The runner writes measured summary CSV files under `results/tables/` and
  method-score, timing, precision-recall, response-histogram, spectrum/filter,
  stage-panel, and method-comparison figures under `results/figures/`.
- Added configuration support for selecting LoG sigma and ideal, Butterworth,
  or Gaussian high-pass behavior.
- Added `tests/test_experiments.py` for mocked experiment aggregation, output
  tables/figures, and own-photo overlay generation.

## Design decisions

- The experiment grid is deterministic and uses the parameter values in
  `Config`; plotted scores are generated from `evaluate_method` summaries.
- Representative example figures are generated from real CFD pairs when the
  dataset is present. Own-photo images are processed qualitatively without
  ground-truth metrics.
- The automated tests use controlled mocked inputs and do not produce or claim
  dataset results.

## Commands and results

- `python -m pytest -q` — **68 passed**.
- `python -m compileall -q src tests scripts` — passed.
- `python scripts/run_experiments.py --help` and
  `python scripts/run_own_photos.py --help` — passed.
- `python scripts/run_experiments.py` — blocked: no CFD JPG images exist under
  `data/raw/CFD/image`.
- `python scripts/run_own_photos.py` — blocked: no own-photo image files exist
  in `data/own/`.
- No experiment CSVs or real-data figures were generated. Run the scripts after
  installing CFD and adding team photos; do not report dataset metrics before
  then.
