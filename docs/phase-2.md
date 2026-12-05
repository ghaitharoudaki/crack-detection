# Phase 2: Core spatial and histogram functions

## Implemented

- Added `src/histogram.py` with uint8 grayscale histogram counts, normalized
  histograms, cumulative-histogram equalization, and Otsu between-class
  variance thresholding.
- Added `src/point_ops.py` with the grayscale negative, gamma and logarithmic
  transforms, linear contrast stretching, and min-max uint8 normalization.
- Added `src/spatial.py` with reflection padding, distinct correlation and
  convolution operations, Gaussian and mean filters, chunked median filtering,
  Sobel derivatives, the four-neighbor Laplacian, and Laplacian-of-Gaussian.
- Added focused tests for the algorithm equations, edge conditions, and
  permitted OpenCV reference comparisons.

## Design decisions

- Histogram/Otsu functions accept non-empty, two-dimensional `uint8` input,
  matching the project convention to quantize only for histogram processing.
- Histogram equalization follows the project guide's mapping
  `floor(255 * cumulative_probability)` without subtracting the first nonzero
  CDF value.
- Convolution flips the kernel; correlation does not. Sobel uses correlation
  masks so its derivative signs match the displayed kernels and OpenCV.
- Spatial filters return `float64`, preserve the input image shape, and default
  to NumPy reflect padding. Median filtering processes output rows in chunks
  to bound temporary memory for wider kernels.
- The LoG kernel has its sampled mean subtracted so its sum is approximately
  zero; a dark impulse produces a positive center response under the documented
  sign convention.
- No dataset evaluation or experiment figures were generated in this
  algorithm-foundation phase.

## Commands and results

- `python -m pytest -q tests/test_histogram.py tests/test_point_ops.py tests/test_spatial.py`
  — **26 passed**.
- `python -m pytest -q` — **31 passed**.
- `python -m compileall -q src tests` — completed successfully.
- `git diff --cached --check` — completed successfully.
- A synthetic timing probe of `median_filter` with a 31-by-31 kernel on a
  320-by-480 uint8 image (seed 42) took **1.742 s** in one run.
