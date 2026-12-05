"""Histogram-based image processing implemented with NumPy."""

import numpy as np


def _validate_uint8_image(image: np.ndarray) -> np.ndarray:
    """Return a validated two-dimensional uint8 grayscale image."""
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")
    if array.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    if array.size == 0:
        raise ValueError("image must not be empty")
    return array


def histogram(image: np.ndarray) -> np.ndarray:
    """Count grayscale pixels at each uint8 intensity.

    Equation: h[k] = number of pixels whose intensity equals k, k in [0, 255].
    Parameters: image is a non-empty two-dimensional uint8 grayscale image.
    Returns: an int64 array of 256 bin counts.
    Assumptions: intensities are already quantized to uint8.
    """
    array = _validate_uint8_image(image)
    return np.bincount(array.ravel(), minlength=256).astype(np.int64)


def normalized_histogram(image: np.ndarray) -> np.ndarray:
    """Compute the probability of each uint8 grayscale intensity.

    Equation: p[k] = h[k] / (height * width), where h is the histogram.
    Parameters: image is a non-empty two-dimensional uint8 grayscale image.
    Returns: a float64 array of 256 probabilities summing to one.
    Assumptions: intensities are already quantized to uint8.
    """
    counts = histogram(image)
    return counts.astype(np.float64) / counts.sum()


def equalize_histogram(image: np.ndarray) -> np.ndarray:
    """Equalize a uint8 image using its cumulative histogram.

    Equation: T[k] = floor(255 * sum(p[j] for j <= k)); output = T[image].
    Parameters: image is a non-empty two-dimensional uint8 grayscale image.
    Returns: a uint8 image produced by applying the 256-entry lookup table T.
    Assumptions: the cumulative-probability mapping is used without CDF-min
    subtraction, matching the project guide's stated equation.
    """
    array = _validate_uint8_image(image)
    probabilities = normalized_histogram(array)
    cumulative_probability = np.cumsum(probabilities)
    last_occupied = int(np.flatnonzero(probabilities)[-1])
    cumulative_probability[last_occupied:] = 1.0
    mapping = np.floor(255.0 * cumulative_probability)
    mapping = np.clip(mapping, 0, 255).astype(np.uint8)
    return mapping[array]


def otsu_threshold(image: np.ndarray) -> int:
    """Choose a binary threshold by maximizing between-class variance.

    Equation: sigma_b^2(k) = (mu_T * omega(k) - mu(k))^2 /
    (omega(k) * (1 - omega(k))); k* is the maximizing valid threshold.
    Parameters: image is a non-empty two-dimensional uint8 grayscale image.
    Returns: an integer threshold in [0, 255]; callers classify with image >
        threshold. A constant image returns its sole intensity.
    Assumptions: a single global threshold is meaningful; bimodality is not
    guaranteed, and highly imbalanced crack responses can make Otsu unreliable.
    """
    probabilities = normalized_histogram(image)
    intensities = np.arange(256, dtype=np.float64)
    cumulative_weight = np.cumsum(probabilities)
    last_occupied = int(np.flatnonzero(probabilities)[-1])
    cumulative_weight[last_occupied:] = 1.0
    cumulative_mean = np.cumsum(probabilities * intensities)
    total_mean = cumulative_mean[-1]

    occupied_bins = np.flatnonzero(probabilities)
    if occupied_bins.size == 1:
        return int(occupied_bins[0])

    valid = (cumulative_weight > 0.0) & (cumulative_weight < 1.0)
    numerator = (total_mean * cumulative_weight - cumulative_mean) ** 2
    between_class_variance = np.zeros(256, dtype=np.float64)
    between_class_variance[valid] = (
        numerator[valid]
        / (cumulative_weight[valid] * (1.0 - cumulative_weight[valid]))
    )
    return int(np.argmax(between_class_variance))


histogram_equalization = equalize_histogram
