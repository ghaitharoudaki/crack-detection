"""Spatial filtering operations implemented with NumPy."""

import numpy as np


def pad_reflect(image: np.ndarray, pad_y: int, pad_x: int | None = None) -> np.ndarray:
    """Pad a 2-D image with reflection and no border replication."""
    if pad_x is None:
        pad_x = pad_y
    return np.pad(np.asarray(image), ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")


def convolve2d(
    image: np.ndarray,
    kernel: np.ndarray,
    padding: str = "reflect",
) -> np.ndarray:
    """Perform 2-D correlation/convolution on a 2-D image.

    The kernel is flipped, implementing convolution. Reflection padding is
    used by default; zeros are used by cv2-style zero padding if requested.
    Symmetric kernels used in this project produce identical results either way.
    """
    image_array = np.asarray(image, dtype=np.float64)
    kernel_array = np.asarray(kernel, dtype=np.float64)
    if image_array.ndim != 2 or kernel_array.ndim != 2:
        raise ValueError("image and kernel must be 2-D arrays")
    if kernel_array.shape[0] % 2 == 0 or kernel_array.shape[1] % 2 == 0:
        raise ValueError("kernel dimensions must be odd")

    pad_y = kernel_array.shape[0] // 2
    pad_x = kernel_array.shape[1] // 2
    mode = "reflect" if padding == "reflect" else "constant"
    padded = np.pad(image_array, ((pad_y, pad_y), (pad_x, pad_x)), mode=mode)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, kernel_array.shape
    )
    flipped = kernel_array[::-1, ::-1]
    return np.einsum("ijkl,kl->ij", windows, flipped)


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Create G(x,y)=exp(-(x^2+y^2)/(2 sigma^2)), normalized to sum one."""
    if size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    axis = np.arange(size, dtype=np.float64) - size // 2
    x, y = np.meshgrid(axis, axis)
    kernel = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def mean_filter(image: np.ndarray, size: int) -> np.ndarray:
    """Apply a normalized mean kernel of requested size."""
    kernel = np.ones((size, size), dtype=np.float64) / float(size * size)
    return convolve2d(image, kernel)


def median_filter(image: np.ndarray, size: int) -> np.ndarray:
    """Apply a median filter to a 2-D uint8 image in row chunks."""
    if size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    image_u8 = np.asarray(image, dtype=np.uint8)
    if image_u8.ndim != 2:
        raise ValueError("image must be 2-D")
    pad = size // 2
    padded = np.pad(image_u8, ((pad, pad), (pad, pad)), mode="reflect")
    output = np.empty(image_u8.shape, dtype=np.uint8)
    chunk = 32 if size >= 21 and padded.shape[0] > 100 else padded.shape[0]
    for start in range(0, padded.shape[0] - 2 * pad, chunk):
        row = start
        stop = min(row + chunk, padded.shape[0] - 2 * pad)
        windows = np.lib.stride_tricks.sliding_window_view(padded[row:stop + 2 * pad, :], (size, size))
        output[row:stop] = np.median(windows, axis=(-1, -2)).astype(np.uint8)
    return output


def sobel(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Gx, Gy, and Sobel gradient magnitude."""
    gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    gy_kernel = gx_kernel.T
    gx = convolve2d(image, gx_kernel)
    gy = convolve2d(image, gy_kernel)
    magnitude = np.sqrt(gx * gx + gy * gy)
    return gx, gy, magnitude


def laplacian(image: np.ndarray) -> np.ndarray:
    """Apply the 4-neighbor Laplacian kernel [[0,1,0],[1,-4,1],[0,1,0]]."""
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return convolve2d(image, kernel)


def log_kernel(size: int, sigma: float) -> np.ndarray:
    """Create a zero-sum discrete Laplacian-of-Gaussian kernel."""
    if size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    axis = np.arange(size, dtype=np.float64) - size // 2
    x, y = np.meshgrid(axis, axis)
    radius_squared = x * x + y * y
    kernel = -(1.0 / (np.pi * sigma**4)) * (
        1.0 - radius_squared / (2.0 * sigma**2)
    ) * np.exp(-radius_squared / (2.0 * sigma**2))
    kernel -= kernel.mean()
    return kernel
