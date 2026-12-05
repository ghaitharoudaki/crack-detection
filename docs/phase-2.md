# Phase 2: Core spatial and histogram functions

**Status:** Complete.

## What was implemented

- Added `src/histogram.py` with uint8 histogram counts, normalized
  probabilities, histogram equalization, and from-scratch Otsu thresholding.
  `histogram_equalization` remains as an alias for the original master API.
- Added `src/point_ops.py` with negative, logarithmic, gamma, contrast-stretch,
  and uint8 normalization operations. The existing `image_negative` name and
  optional `c` scale parameters for logarithmic/gamma transforms are retained.
- Added `src/spatial.py` with reflection padding, correlation and convolution,
  Gaussian and mean filters, chunked median filtering, Sobel derivatives and
  magnitude, the four-neighbor Laplacian, and Laplacian-of-Gaussian.
- Added focused tests for each module while retaining the original
  `tests/test_phase2.py` compatibility tests.

## Design decisions

- Histogram/Otsu functions accept non-empty, two-dimensional `uint8` input.
  Equalization follows the guide's mapping `floor(255 * cumulative_probability)`
  without subtracting the first nonzero CDF value; cumulative mass at the
  highest occupied bin is set to exactly one to avoid floating-point endpoint
  truncation.
- Spatial filters return `float64`, preserve input shape, and default to NumPy
  reflect padding. Correlation does not flip the kernel; convolution does.
  `sobel()` returns `(gx, gy, magnitude)` for compatibility with the earlier
  Phase 2 interface.
- Median filtering processes output rows in chunks. The sampled LoG kernel has
  its mean subtracted so its sum is approximately zero.
- Phase 3 modules and documentation from the concurrent master update were
  preserved during integration; no dataset evaluation or experiment figures
  were generated in these algorithm phases.

## Commands and results

- `python -m pytest -q tests/test_histogram.py tests/test_point_ops.py tests/test_spatial.py tests/test_phase2.py`
  — **35 passed**.
- `python -m pytest -q` — **49 passed**.
- `python -m compileall -q src tests` and `git diff --cached --check` — passed
  on the reconciled merge.
- A synthetic timing probe of `median_filter` with a 31-by-31 kernel on a
  320-by-480 uint8 image (seed 42) took **1.742 s** in one run.
