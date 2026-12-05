"""Classical crack-enhancement methods and the end-to-end detector."""

import time

import numpy as np

from config import Config
from src.color import overlay_mask, rgb_to_gray
from src.connectivity import filter_components
from src.frequency import (
    apply_frequency_filter,
    butterworth_hp,
    gaussian_hp,
    ideal_hp,
)
from src.histogram import equalize_histogram, otsu_threshold
from src.io_utils import resize_long_side
from src.point_ops import normalize_to_uint8
from src.spatial import (
    convolve2d,
    gaussian_kernel,
    laplacian_of_gaussian,
    median_filter,
    sobel,
)


def _normalize_response(response: np.ndarray) -> np.ndarray:
    """Scale a non-negative crack-response map to float values in [0, 255].

    Equation: R = 255 * (A - min(A)) / (max(A) - min(A)).
    Parameters: response is a finite two-dimensional numeric array.
    Returns: a float64 response; constant inputs map to zero.
    Assumptions: only positive input responses represent crack evidence.
    """
    positive = np.maximum(np.asarray(response, dtype=np.float64), 0.0)
    if positive.size == 0:
        raise ValueError("response must not be empty")
    if not np.all(np.isfinite(positive)):
        raise ValueError("response must contain only finite values")
    low = float(np.min(positive))
    high = float(np.max(positive))
    if high == low:
        return np.zeros(positive.shape, dtype=np.float64)
    return np.clip(255.0 * (positive - low) / (high - low), 0.0, 255.0)


def _enhance_cracks(image: np.ndarray, method: str, cfg: Config) -> np.ndarray:
    """Compute one method's non-negative crack-response before normalization.

    Equations: M1 = sqrt(Gx^2 + Gy^2); M2 = max(LoG(image), 0);
    M3 = max(median_background - image, 0); M4 = max(-HPF(image), 0).
    Parameters: image is a finite two-dimensional grayscale image; method is
        one of m1, m2, m3, or m4; cfg supplies the filter settings.
    Returns: a float64 response with larger values indicating stronger crack
        evidence.
    Assumptions: cracks are darker than their surroundings for M2-M4; M1 is
        unsigned edge strength and responds to both bright and dark edges.
    """
    if method == "m1":
        _, _, magnitude = sobel(image)
        return magnitude
    if method == "m2":
        return np.maximum(
            laplacian_of_gaussian(
                image, size=cfg.log_kernel_size, sigma=cfg.selected_log_sigma
            ),
            0.0,
        )
    if method == "m3":
        background = median_filter(image, size=cfg.background_size)
        return np.maximum(background - image, 0.0)
    if method == "m4":
        height, width = image.shape
        if cfg.frequency_filter_type == "butterworth":
            padded_filter = butterworth_hp(
                2 * height,
                2 * width,
                d0=cfg.butterworth_d0,
                order=cfg.butterworth_order,
            )
        elif cfg.frequency_filter_type == "gaussian":
            padded_filter = gaussian_hp(
                2 * height, 2 * width, d0=cfg.butterworth_d0
            )
        elif cfg.frequency_filter_type == "ideal":
            padded_filter = ideal_hp(
                2 * height, 2 * width, d0=cfg.butterworth_d0
            )
        else:
            raise ValueError(
                "frequency_filter_type must be butterworth, gaussian, or ideal"
            )
        high_pass = apply_frequency_filter(image, padded_filter)
        return np.maximum(-high_pass, 0.0)
    raise ValueError("method must be one of: m1, m2, m3, m4")


def detect_cracks(
    rgb: np.ndarray, method: str = "m3", cfg: Config = Config()
) -> dict:
    """Run preprocessing, crack enhancement, thresholding, and post-processing.

    Equation: RGB -> grayscale -> optional equalization/denoising -> method
    response -> Otsu or percentile threshold -> connected-component filtering.
    Parameters: rgb is an HxWx3 RGB image; method is m1 (Sobel), m2 (LoG),
        m3 (local background subtraction), or m4 (Butterworth high-pass);
        cfg contains all pipeline parameters.
    Returns: a dictionary containing gray, equalized, denoised, response,
        threshold, raw_mask, mask, overlay, crack_percent, and stage timings.
        Grayscale/response arrays are float64; masks are bool; overlay is RGB
        uint8.
    Assumptions: input is RGB (not BGR); crack response is brighter than
        background after enhancement; input is resized to cfg.max_own_photo_side.
    """
    source = np.asarray(rgb)
    if source.ndim != 3 or source.shape[2] != 3 or source.size == 0:
        raise ValueError("rgb must be a non-empty H x W x 3 array")
    if not np.issubdtype(source.dtype, np.number):
        raise TypeError("rgb must contain numeric values")
    if not np.all(np.isfinite(source)):
        raise ValueError("rgb must contain only finite values")
    if np.any(source < 0) or np.any(source > 255):
        raise ValueError("rgb values must lie in [0, 255]")
    if cfg.denoise_method not in {"median", "gaussian", "none"}:
        raise ValueError("denoise_method must be median, gaussian, or none")
    if cfg.threshold_method not in {"otsu", "percentile"}:
        raise ValueError("threshold_method must be otsu or percentile")
    selected_method = method.lower()
    if selected_method not in {"m1", "m2", "m3", "m4"}:
        raise ValueError("method must be one of: m1, m2, m3, m4")

    timings: dict[str, float] = {}
    start = time.perf_counter()
    working_rgb = resize_long_side(source.astype(np.uint8), cfg.max_own_photo_side)
    timings["resize"] = time.perf_counter() - start

    start = time.perf_counter()
    gray = rgb_to_gray(working_rgb)
    timings["grayscale"] = time.perf_counter() - start

    start = time.perf_counter()
    gray_uint8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    if cfg.equalize_before_processing:
        equalized = equalize_histogram(gray_uint8).astype(np.float64)
    else:
        equalized = gray.copy()
    timings["equalization"] = time.perf_counter() - start

    start = time.perf_counter()
    if cfg.denoise_method == "median":
        denoised = median_filter(equalized, cfg.median_size)
    elif cfg.denoise_method == "gaussian":
        kernel = gaussian_kernel(cfg.gaussian_size, cfg.gaussian_sigma)
        denoised = convolve2d(equalized, kernel, padding="reflect")
    else:
        denoised = equalized.copy()
    timings["denoising"] = time.perf_counter() - start

    start = time.perf_counter()
    response = _normalize_response(
        _enhance_cracks(denoised, selected_method, cfg)
    )
    timings["enhancement"] = time.perf_counter() - start

    start = time.perf_counter()
    response_uint8 = normalize_to_uint8(response)
    if cfg.threshold_method == "otsu":
        threshold = otsu_threshold(response_uint8)
    else:
        threshold = int(np.percentile(response_uint8, cfg.percentile_threshold))
    raw_mask = response_uint8 > threshold
    timings["thresholding"] = time.perf_counter() - start

    start = time.perf_counter()
    if cfg.apply_component_filter:
        mask = filter_components(
            raw_mask,
            connectivity=cfg.connectivity,
            min_area=cfg.min_component_area,
            min_elongation=cfg.min_elongation,
            big_area=cfg.big_component_area,
        ).astype(bool)
    else:
        mask = raw_mask.copy()
    timings["postprocessing"] = time.perf_counter() - start

    start = time.perf_counter()
    overlay = overlay_mask(working_rgb, mask)
    crack_percent = float(np.count_nonzero(mask) / mask.size * 100.0)
    timings["overlay"] = time.perf_counter() - start

    return {
        "gray": gray,
        "equalized": equalized,
        "denoised": denoised,
        "response": response,
        "threshold": threshold,
        "raw_mask": raw_mask,
        "mask": mask,
        "overlay": overlay,
        "crack_percent": crack_percent,
        "timings": timings,
    }
