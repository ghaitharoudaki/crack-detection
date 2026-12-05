"""Point operations for grayscale images implemented with NumPy."""

import numpy as np


def _as_float_image(image: np.ndarray) -> np.ndarray:
    """Validate a non-empty two-dimensional image and return float64 values."""
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError("image must be a two-dimensional grayscale array")
    if array.size == 0:
        raise ValueError("image must not be empty")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("image must contain numeric values")
    result = array.astype(np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("image must contain only finite values")
    return result


def negative(image: np.ndarray, max_value: float = 255.0) -> np.ndarray:
    """Compute the grayscale negative, s = max_value - r.

    Parameters: image is a non-empty two-dimensional numeric grayscale image;
        max_value is the intensity maximum used by the transform.
    Returns: a float64 array containing max_value - image.
    Assumptions: image values lie in [0, max_value].
    """
    array = _as_float_image(image)
    if not np.isfinite(max_value) or max_value <= 0:
        raise ValueError("max_value must be a finite positive number")
    if np.any(array < 0) or np.any(array > max_value):
        raise ValueError("image values must lie in [0, max_value]")
    return max_value - array


def gamma_transform(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply power-law correction, s = 255 * (r / 255) ** gamma.

    Parameters: image is a non-empty two-dimensional grayscale image in
        [0, 255]; gamma is a finite positive exponent.
    Returns: a float64 image in [0, 255].
    Assumptions: intensities use the project's 8-bit grayscale scale.
    """
    array = _as_float_image(image)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a finite positive number")
    if np.any(array < 0) or np.any(array > 255):
        raise ValueError("image values must lie in [0, 255]")
    return 255.0 * np.power(array / 255.0, gamma)


def log_transform(image: np.ndarray) -> np.ndarray:
    """Apply a logarithmic transform, s = 255 * log(1 + r) / log(256).

    Parameters: image is a non-empty two-dimensional grayscale image in
        [0, 255].
    Returns: a float64 image in [0, 255].
    Assumptions: input uses the project's 8-bit grayscale scale.
    """
    array = _as_float_image(image)
    if np.any(array < 0) or np.any(array > 255):
        raise ValueError("image values must lie in [0, 255]")
    return 255.0 * np.log1p(array) / np.log(256.0)


def contrast_stretch(
    image: np.ndarray,
    input_min: float | None = None,
    input_max: float | None = None,
    output_min: float = 0.0,
    output_max: float = 255.0,
) -> np.ndarray:
    """Linearly stretch an intensity interval to an output interval.

    Equation: s = output_min + (r - input_min) * (output_max - output_min) /
    (input_max - input_min), clipped to the output interval.
    Parameters: image is a non-empty two-dimensional numeric image; optional
        input_min/input_max override its measured extrema; output_min and
        output_max define an increasing finite output interval.
    Returns: a float64 contrast-stretched image. A zero-width input interval
        maps every pixel to output_min.
    Assumptions: the selected input interval is finite and input_max >= input_min.
    """
    array = _as_float_image(image)
    low = float(np.min(array) if input_min is None else input_min)
    high = float(np.max(array) if input_max is None else input_max)
    out_low = float(output_min)
    out_high = float(output_max)
    if not np.all(np.isfinite([low, high, out_low, out_high])):
        raise ValueError("stretch bounds must be finite")
    if high < low:
        raise ValueError("input_max must be greater than or equal to input_min")
    if out_high <= out_low:
        raise ValueError("output_max must be greater than output_min")
    if high == low:
        return np.full(array.shape, out_low, dtype=np.float64)
    scaled = out_low + (array - low) * ((out_high - out_low) / (high - low))
    return np.clip(scaled, out_low, out_high)


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Min-max normalize a numeric array to uint8 values in [0, 255].

    Equation: q = round(255 * (r - min(r)) / (max(r) - min(r))).
    Parameters: image is a non-empty two-dimensional finite numeric array.
    Returns: a uint8 image; a constant input maps to all zeros.
    Assumptions: normalization uses the observed image extrema independently.
    """
    array = _as_float_image(image)
    low = float(np.min(array))
    high = float(np.max(array))
    if high == low:
        return np.zeros(array.shape, dtype=np.uint8)
    normalized = np.rint(255.0 * (array - low) / (high - low))
    return np.clip(normalized, 0, 255).astype(np.uint8)
