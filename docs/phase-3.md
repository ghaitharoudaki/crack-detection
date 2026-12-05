# Phase 3: Frequency Domain and Connectivity

**Status:** Complete

## What was implemented

- Added `src/frequency.py` with:
  - Naive 2-D DFT for tiny-image verification
  - Radial distance grids
  - Ideal, Butterworth, and Gaussian high-pass filters
  - Centered NumPy FFT filtering and padded-result cropping
  - Centered log-magnitude spectrum generation
- Added `src/connectivity.py` with:
  - Two-pass union-find 4- and 8-connected-component labeling
  - Component area, bounding box, centroid, and elongation
  - Crack-oriented component filtering with area and shape criteria

## Design decisions

- Frequency-domain filters use `(2M, 2N)` zero-padded arrays and image
  centering by `(-1)^(x+y)`. NumPy FFT/IFFT perform only the transform and
  inverse transform; filter construction is implemented explicitly.
- Butterworth filtering sets the center distance case to `H=0`, as required for
  a high-pass filter.
- Connectivity uses 4-neighbor or 8-neighbor union-find, with final label
  renumbering for a compact result.
- Elongation is computed from covariance eigenvalues. A single-pixel or
  degenerate covariance is handled by a zero covariance matrix and guarded
  lambda-min value.

## Test evidence

Command:

```bash
python -m pytest -q
```

Result:

```text
23 passed in 0.94s
```

Tests verify the naive DFT against `numpy.fft.fft2`, filter shapes and center
values, fixed-size cropped frequency filtering, log-spectrum shapes, and
4-/8-connectivity against `cv2.connectedComponents`. Component tests cover
centroids, elongation, and small-round-component removal.

## Phase exit criteria

- Frequency-domain output matches NumPy FFT checks on a small image.
- 4-/8-connectivity labeling is covered by OpenCV comparison tests.
- Both modules pass the complete project test suite.
