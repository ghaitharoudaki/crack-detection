# Phase 2: Core Spatial and Histogram Functions

**Status:** Complete

## What was implemented

- Added `src/histogram.py` with histogram, normalized histogram, histogram
  equalization, and from-scratch Otsu thresholding.
- Added `src/point_ops.py` with uint8 normalization, negative, logarithmic,
  gamma, and contrast-stretch transforms.
- Added `src/spatial.py` with reflection padding, 2-D convolution, Gaussian
  and mean kernels, median filtering, Sobel, Laplacian, and LoG kernels.
- Convolution flips the supplied kernel, while symmetric project kernels give
  correlation-identical results.
- Median filtering uses NumPy sliding windows and row chunks for large kernels.

## Design decisions

- Internal grayscale and response arrays remain floating point for computation.
  Histogram and Otsu operations convert only when a uint8 bin is required.
- The LoG kernel is discrete, normalized to zero sum, and is documented in
  `log_kernel()` for later sign selection in crack enhancement.
- Existing project configuration remains the source of kernels and thresholds;
  no hidden global parameters are used.

## Test and comparison evidence

Command:

```bash
python -m pytest -q
```

Result:

```text
23 passed in 0.94s
```

The tests include NumPy/OpenCV comparisons for histogram equalization,
Otsu thresholding, median filtering, and Sobel magnitude, plus hand checks for
normalized histograms, Gaussian kernels, LoG zero sum, and gamma behavior.

## Phase exit criteria

- Histogram, threshold, point, and spatial operations are implemented.
- The test suite passes.
- No deep-learning or scikit-image functionality was introduced.
