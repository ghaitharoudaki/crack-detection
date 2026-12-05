"""Two-dimensional frequency-domain filtering implemented with NumPy FFT."""

import numpy as np


def naive_dft2(image: np.ndarray) -> np.ndarray:
    """Compute a tiny 2-D DFT with direct sums, for verification only."""
    array = np.asarray(image, dtype=np.complex128)
    height, width = array.shape
    u = np.arange(height)
    v = np.arange(width)
    x = np.arange(height)
    y = np.arange(width)
    row = np.exp(-2j * np.pi * np.outer(u, x) / height)
    col = np.exp(-2j * np.pi * np.outer(v, y) / width)
    centered = array
    return row @ centered @ col.T


def distance_grid(height: int, width: int) -> np.ndarray:
    """Return D(u,v)=sqrt((u-M/2)^2+(v-N/2)^2)."""
    v = np.arange(width, dtype=np.float64)
    u = np.arange(height, dtype=np.float64)
    return np.sqrt((u[:, None] - height / 2.0) ** 2 +
                   (v[None, :] - width / 2.0) ** 2)


def ideal_hp(height: int, width: int, d0: float) -> np.ndarray:
    """Ideal high-pass filter H=1 for D>D0 and H=0 otherwise."""
    distance = distance_grid(height, width)
    return (distance > d0).astype(np.float64)


def butterworth_hp(height: int, width: int, d0: float, order: int) -> np.ndarray:
    """Butterworth high-pass H=1/[1+(D0/D)^(2n)]."""
    distance = distance_grid(height, width)
    ratio = np.divide(d0, distance, out=np.zeros_like(distance), where=distance != 0)
    high_pass = 1.0 / (1.0 + np.power(ratio, 2 * order))
    high_pass[distance == 0] = 0.0
    return high_pass


def gaussian_hp(height: int, width: int, d0: float) -> np.ndarray:
    """Gaussian high-pass H=1-exp(-D^2/(2D0^2))."""
    distance = distance_grid(height, width)
    return 1.0 - np.exp(-(distance * distance) / (2.0 * d0 * d0))


def apply_frequency_filter(
    image: np.ndarray,
    filter_2d: np.ndarray,
) -> np.ndarray:
    """Apply a centered frequency filter and return the cropped real result."""
    array = np.asarray(image, dtype=np.float64)
    height, width = array.shape
    padded_height = 2 * height
    padded_width = 2 * width
    padded = np.zeros((padded_height, padded_width), dtype=np.float64)
    padded[:height, :width] = array

    yy, xx = np.indices(padded.shape)
    centered = padded * ((-1) ** (xx + yy))
    transformed = np.fft.fft2(centered)
    h_filter = np.asarray(filter_2d, dtype=np.float64)
    if h_filter.shape != padded.shape:
        h_filter = np.resize(h_filter, padded.shape)
    filtered = np.fft.ifft2(transformed * h_filter)
    uncentered = np.real(filtered) * ((-1) ** (xx + yy))
    return uncentered[:height, :width]


def log_spectrum(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return centered log magnitude log(1+|F|) and unshifted padded spectrum."""
    array = np.asarray(image, dtype=np.float64)
    height, width = array.shape
    padded = np.zeros((2 * height, 2 * width), dtype=np.float64)
    padded[:height, :width] = array
    yy, xx = np.indices(padded.shape)
    transformed = np.fft.fft2(padded * ((-1) ** (xx + yy)))
    centered = np.fft.fftshift(transformed)
    return np.log1p(np.abs(centered)), centered
