"""Histogram and threshold operations implemented with NumPy."""

import numpy as np


def histogram(image: np.ndarray) -> np.ndarray:
    """Compute counts h(r) for an uint8 image."""
    image_u8 = np.asarray(image, dtype=np.uint8)
    return np.bincount(image_u8.ravel(), minlength=256)


def normalized_histogram(image: np.ndarray) -> np.ndarray:
    """Compute p(r) = n_r / (M*N), summing to one."""
    counts = histogram(image).astype(np.float64)
    total = counts.sum()
    return counts / total if total else counts


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Apply s_k = (L-1)*sum(p(r_j), j=0..k) with an LUT."""
    image_u8 = np.asarray(image, dtype=np.uint8)
    cumulative = np.cumsum(normalized_histogram(image_u8))
    lut = np.clip(np.rint(255.0 * cumulative), 0, 255).astype(np.uint8)
    return lut[image_u8]


def otsu_threshold(image: np.ndarray) -> int:
    """Find Otsu threshold k* by maximizing between-class variance."""
    probabilities = normalized_histogram(image)
    cumulative = np.cumsum(probabilities)
    cumulative_mean = np.cumsum(probabilities * np.arange(256, dtype=np.float64))
    total_mean = cumulative_mean[-1]
    denominator = cumulative * (1.0 - cumulative)
    variance = np.zeros(256, dtype=np.float64)
    valid = (denominator > 0.0)
    variance[valid] = (
        (total_mean * cumulative[valid] - cumulative_mean[valid]) ** 2
        / denominator[valid]
    )
    return int(np.argmax(variance))
