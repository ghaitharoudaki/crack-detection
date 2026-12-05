import cv2
import numpy as np

from src.histogram import histogram, histogram_equalization, normalized_histogram, otsu_threshold
from src.point_ops import gamma_transform, normalize_to_uint8
from src.spatial import (
    gaussian_kernel,
    log_kernel,
    median_filter,
    sobel,
)


def test_histogram_counts_pixels():
    image = np.array([[0, 1, 1], [255, 255, 255]], dtype=np.uint8)
    counts = histogram(image)
    assert counts[0] == 1
    assert counts[1] == 2
    assert counts[255] == 3


def test_normalized_histogram_sums_to_one():
    image = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    assert np.isclose(normalized_histogram(image).sum(), 1.0)


def test_histogram_equalization_matches_opencv():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(24, 31), dtype=np.uint8)
    ours = histogram_equalization(image)
    reference = cv2.equalizeHist(image)
    assert np.mean(np.abs(ours.astype(float) - reference.astype(float))) < 2.0


def test_otsu_matches_opencv_tolerance():
    image = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [255, 255, 255, 255, 255],
        [255, 255, 255, 255, 255],
    ], dtype=np.uint8)
    _, reference_mask = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    ours = otsu_threshold(image)
    assert abs(ours - cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]) <= 1
    assert ours == int(cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    assert reference_mask.dtype == np.uint8


def test_gaussian_kernel_is_normalized_and_symmetric():
    kernel = gaussian_kernel(5, 1.0)
    assert np.isclose(kernel.sum(), 1.0)
    np.testing.assert_allclose(kernel, kernel[::-1, ::-1])


def test_median_filter_matches_opencv():
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(20, 24), dtype=np.uint8)
    ours = median_filter(image, 3)
    reference = cv2.medianBlur(image, 3)
    # Border behavior differs under OpenCV reflect-101 versus NumPy reflect.
    difference = np.abs(
        ours[2:-2, 2:-2].astype(int) - reference[2:-2, 2:-2].astype(int)
    )
    assert difference.mean() < 2.0


def test_sobel_matches_opencv_magnitude():
    image = np.zeros((32, 32), dtype=np.uint8)
    image[:, 16:] = 255
    _, _, ours = sobel(image)
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    reference = np.sqrt(gx * gx + gy * gy)
    np.testing.assert_allclose(ours, reference, rtol=0.05, atol=1.0)


def test_log_kernel_is_zero_sum():
    kernel = log_kernel(7, 1.5)
    assert np.isclose(kernel.sum(), 0.0, atol=1e-12)


def test_normalize_and_gamma_transform_are_uint8_safe():
    image = np.array([[10, 20], [30, 40]], dtype=np.float64)
    normalized = normalize_to_uint8(image)
    assert normalized.dtype == np.uint8
    assert normalized.min() == 0
    assert normalized.max() == 255
    gamma = gamma_transform(np.array([[0, 128, 255]], dtype=np.uint8), 1.0)
    np.testing.assert_allclose(gamma, [[0, 128, 255]], atol=1.0)
