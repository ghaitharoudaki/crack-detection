"""Spatial filtering algorithms implemented with NumPy."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _as_float_image(image: np.ndarray) -> np.ndarray:
    """Validate a non-empty finite two-dimensional image as float64."""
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


def pad(image: np.ndarray, pad_width: int, mode: str = "reflect") -> np.ndarray:
    """Pad a grayscale image on every side.

    Equation: the padded image extends each edge by `pad_width` samples using
    the selected NumPy boundary rule.
    Parameters: image is a non-empty two-dimensional array; pad_width is a
        non-negative integer; mode is a supported `numpy.pad` mode.
    Returns: the padded array with the input dtype.
    Assumptions: reflect padding mirrors values across the edge without
        repeating the edge pixel.
    """
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("image must be a non-empty two-dimensional array")
    if not isinstance(pad_width, (int, np.integer)) or pad_width < 0:
        raise ValueError("pad_width must be a non-negative integer")
    if mode not in {"reflect", "symmetric", "edge", "constant", "zeros"}:
        raise ValueError("unsupported padding mode")
    numpy_mode = "constant" if mode == "zeros" else mode
    return np.pad(
        array,
        ((pad_width, pad_width), (pad_width, pad_width)),
        mode=numpy_mode,
    )


def pad_reflect(
    image: np.ndarray, pad_y: int, pad_x: int | None = None
) -> np.ndarray:
    """Pad a grayscale image by independent vertical and horizontal margins.

    Equation: each border is extended by reflection, without repeating the
    border pixel, by pad_y rows and pad_x columns.
    Parameters: image is a non-empty 2-D array; pad_y and optional pad_x are
        non-negative integers; when omitted, pad_x equals pad_y.
    Returns: the reflected padded image, preserving the input dtype.
    Assumptions: NumPy's reflect convention is used for both axes.
    """
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("image must be a non-empty two-dimensional array")
    if pad_x is None:
        pad_x = pad_y
    if (
        not isinstance(pad_y, (int, np.integer))
        or not isinstance(pad_x, (int, np.integer))
        or pad_y < 0
        or pad_x < 0
    ):
        raise ValueError("padding widths must be non-negative integers")
    return np.pad(array, ((pad_y, pad_y), (pad_x, pad_x)), mode="reflect")


def correlate2d(
    image: np.ndarray, kernel: np.ndarray, padding: str = "reflect"
) -> np.ndarray:
    """Apply a two-dimensional correlation using sliding windows.

    Equation: output[y,x] = sum(image_padded[y+i,x+j] * kernel[i,j]).
    Parameters: image is a finite grayscale array; kernel is a finite, non-empty
        2D array with odd dimensions; padding is a supported boundary mode.
    Returns: a float64 response with the same height and width as image.
    Assumptions: correlation does not flip the kernel; reflect padding is the
        default and mirrors across the edge without repeating the edge pixel.
    """
    source = _as_float_image(image)
    weights = np.asarray(kernel, dtype=np.float64)
    if weights.ndim != 2 or weights.size == 0:
        raise ValueError("kernel must be a non-empty two-dimensional array")
    if weights.shape[0] % 2 == 0 or weights.shape[1] % 2 == 0:
        raise ValueError("kernel dimensions must be odd")
    if not np.all(np.isfinite(weights)):
        raise ValueError("kernel must contain only finite values")
    pad_y, pad_x = weights.shape[0] // 2, weights.shape[1] // 2
    if padding not in {"reflect", "symmetric", "edge", "constant", "zeros"}:
        raise ValueError("unsupported padding mode")
    numpy_padding = "constant" if padding == "zeros" else padding
    padded = np.pad(
        source, ((pad_y, pad_y), (pad_x, pad_x)), mode=numpy_padding
    )
    windows = sliding_window_view(padded, weights.shape)
    return np.einsum("ijxy,xy->ij", windows, weights, optimize=True)


def convolve2d(
    image: np.ndarray, kernel: np.ndarray, padding: str = "reflect"
) -> np.ndarray:
    """Apply a two-dimensional convolution using NumPy correlation windows.

    Equation: output[y,x] = sum(image_padded[y+i,x+j] * kernel[-i,-j]).
    Parameters: image is a finite grayscale array; kernel is a finite, non-empty
        2D array with odd dimensions; padding is a supported boundary mode.
    Returns: a float64 response with the same height and width as image.
    Assumptions: convolution flips both kernel axes; reflect padding is the
        default and mirrors across the edge without repeating the edge pixel.
    """
    weights = np.asarray(kernel, dtype=np.float64)
    if weights.ndim != 2 or weights.size == 0:
        raise ValueError("kernel must be a non-empty two-dimensional array")
    return correlate2d(image, np.flip(weights, axis=(0, 1)), padding=padding)


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Construct a normalized sampled Gaussian kernel.

    Equation: G(x,y) = exp(-(x^2 + y^2) / (2*sigma^2)) / sum(G).
    Parameters: size is a positive odd integer; sigma is finite and positive.
    Returns: a float64 size-by-size kernel whose values sum to one.
    Assumptions: the Gaussian is centered and sampled on integer coordinates.
    """
    if not isinstance(size, (int, np.integer)) or size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a finite positive number")
    radius = size // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    x, y = np.meshgrid(coordinates, coordinates)
    kernel = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    return kernel / np.sum(kernel)


def mean_filter(image: np.ndarray, size: int, padding: str = "reflect") -> np.ndarray:
    """Apply a square arithmetic-mean filter.

    Equation: output[y,x] = sum(window) / size^2.
    Parameters: image is a finite grayscale array; size is a positive odd
        integer; padding selects the boundary rule.
    Returns: a float64 filtered image with the same shape as image.
    Assumptions: each pixel in the square neighborhood has equal weight.
    """
    if not isinstance(size, (int, np.integer)) or size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    return convolve2d(
        image, np.full((size, size), 1.0 / (size * size)), padding=padding
    )


def median_filter(
    image: np.ndarray,
    size: int,
    padding: str = "reflect",
    chunk_rows: int = 16,
) -> np.ndarray:
    """Apply a square order-statistic median filter in row chunks.

    Equation: output[y,x] = median of the size-by-size neighborhood at (y,x).
    Parameters: image is a finite grayscale array; size is a positive odd
        integer; padding selects the boundary rule; chunk_rows is the maximum
        number of output rows processed at once.
    Returns: a float64 filtered image with the same shape as image.
    Assumptions: reflect padding is the default; chunking bounds temporary
        window memory for large median kernels.
    """
    source = _as_float_image(image)
    if not isinstance(size, (int, np.integer)) or size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if not isinstance(chunk_rows, (int, np.integer)) or chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer")
    if padding not in {"reflect", "symmetric", "edge", "constant", "zeros"}:
        raise ValueError("unsupported padding mode")
    radius = size // 2
    numpy_padding = "constant" if padding == "zeros" else padding
    padded = np.pad(
        source, ((radius, radius), (radius, radius)), mode=numpy_padding
    )
    filtered = np.empty(source.shape, dtype=np.float64)
    for row_start in range(0, source.shape[0], chunk_rows):
        row_stop = min(row_start + chunk_rows, source.shape[0])
        chunk = padded[row_start : row_stop + size - 1]
        windows = sliding_window_view(chunk, (size, size))
        filtered[row_start:row_stop] = np.median(windows, axis=(-2, -1))
    return filtered


def sobel(
    image: np.ndarray, padding: str = "reflect"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute horizontal and vertical Sobel derivatives.

    Equations: Gx = [[-1,0,1],[-2,0,2],[-1,0,1]] correlated with image;
    Gy = Gx transpose correlated with image.
    Parameters: image is a finite grayscale array; padding selects the boundary
        rule.
    Returns: (gx, gy, magnitude), float64 derivative and magnitude images
        matching image's shape.
    Assumptions: positive gx/gy follow the displayed correlation masks; the
        sign is useful when comparing with image-coordinate derivatives.
    """
    kernel_x = np.array(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    )
    gx = correlate2d(image, kernel_x, padding=padding)
    gy = correlate2d(image, kernel_x.T, padding=padding)
    magnitude = np.sqrt(gx * gx + gy * gy)
    return gx, gy, magnitude


def laplacian(image: np.ndarray, padding: str = "reflect") -> np.ndarray:
    """Compute the four-neighbor discrete Laplacian.

    Equation: L(x,y) = f(x-1,y) + f(x+1,y) + f(x,y-1) + f(x,y+1) - 4f(x,y).
    Parameters: image is a finite grayscale array; padding selects the boundary
        rule.
    Returns: a float64 Laplacian response matching image's shape.
    Assumptions: the four-neighbor stencil is used; a dark impulse on a bright
        background produces a positive center response.
    """
    kernel = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    return correlate2d(image, kernel, padding=padding)


def log_kernel(size: int, sigma: float) -> np.ndarray:
    """Construct a zero-sum Laplacian-of-Gaussian kernel.

    Equation: LoG(x,y) = -(1/(pi*sigma^4)) * (1-r^2/(2*sigma^2)) *
    exp(-r^2/(2*sigma^2)); the sampled kernel mean is subtracted afterward.
    Parameters: size is a positive odd integer; sigma is finite and positive.
    Returns: a float64 size-by-size LoG kernel with sum approximately zero.
    Assumptions: coordinates are centered integer samples; subtracting the
        sampled mean enforces zero DC response for the finite kernel.
    """
    if not isinstance(size, (int, np.integer)) or size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a finite positive number")
    radius = size // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    x, y = np.meshgrid(coordinates, coordinates)
    radius_squared = x * x + y * y
    kernel = (
        -1.0
        / (np.pi * sigma**4)
        * (1.0 - radius_squared / (2.0 * sigma * sigma))
        * np.exp(-radius_squared / (2.0 * sigma * sigma))
    )
    kernel -= np.mean(kernel)
    return kernel


def laplacian_of_gaussian(
    image: np.ndarray, size: int, sigma: float, padding: str = "reflect"
) -> np.ndarray:
    """Filter an image with the zero-sum Laplacian-of-Gaussian kernel.

    Equation: response = image convolved with log_kernel(size, sigma).
    Parameters: image is a finite grayscale array; size is a positive odd
        kernel width; sigma is finite and positive; padding selects the boundary
        rule.
    Returns: a float64 response matching image's shape.
    Assumptions: convolution uses the sampled kernel after its mean is removed.
    """
    return convolve2d(image, log_kernel(size, sigma), padding=padding)
