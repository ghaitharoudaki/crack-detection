"""Color conversion and overlay utilities implemented with NumPy."""

import numpy as np


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB to grayscale: Y = 0.299R + 0.587G + 0.114B."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an H x W x 3 array")
    return (
        0.299 * rgb[..., 0].astype(np.float64)
        + 0.587 * rgb[..., 1].astype(np.float64)
        + 0.114 * rgb[..., 2].astype(np.float64)
    )


def overlay_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Draw detected cracks in red over an RGB image."""
    rgb = np.asarray(rgb)
    mask = np.asarray(mask, dtype=bool)
    if rgb.shape[:2] != mask.shape:
        raise ValueError("RGB image and mask must have the same height and width")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an H x W x 3 array")

    result = rgb.astype(np.uint8).copy()
    result[..., 0][mask] = 255
    result[..., 1][mask] = 0
    result[..., 2][mask] = 0
    return result
