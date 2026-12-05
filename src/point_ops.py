"""Point operations for grayscale images."""

import numpy as np


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Linearly normalize a finite image to uint8 [0,255]."""
    array = np.asarray(image, dtype=np.float64)
    minimum = float(array.min()) if array.size else 0.0
    maximum = float(array.max()) if array.size else 0.0
    if maximum == minimum:
        return np.zeros(array.shape, dtype=np.uint8)
    normalized = (array - minimum) * (255.0 / (maximum - minimum))
    return np.clip(np.rint(normalized), 0, 255).astype(np.uint8)


def image_negative(image: np.ndarray) -> np.ndarray:
    """Return s = (L-1)-r in the image's [0,255] range."""
    return (255 - np.asarray(image, dtype=np.float64)).clip(0, 255)


def log_transform(image: np.ndarray, c: float = 1.0) -> np.ndarray:
    """Apply s = c log(1+r)."""
    array = np.asarray(image, dtype=np.float64)
    return c * np.log1p(array)


def gamma_transform(image: np.ndarray, gamma: float, c: float = 1.0) -> np.ndarray:
    """Apply s = c(r/255)^gamma for uint8 input."""
    array = np.asarray(image, dtype=np.float64) / 255.0
    return np.clip(c * np.power(array, gamma) * 255.0, 0, 255)


def contrast_stretch(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """Linearly map [low, high] to [0,255]."""
    array = np.asarray(image, dtype=np.float64)
    stretched = (array - low) * (255.0 / (high - low))
    return np.clip(stretched, 0, 255)
