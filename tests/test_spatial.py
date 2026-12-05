import cv2
import numpy as np
import pytest

from src.spatial import (
    correlate2d,
    convolve2d,
    gaussian_kernel,
    laplacian,
    laplacian_of_gaussian,
    log_kernel,
    mean_filter,
    median_filter,
    pad,
    sobel,
)


def test_pad_reflect_matches_numpy():
    image = np.array([[1, 2], [3, 4]], dtype=np.uint8)

    result = pad(image, 1)

    np.testing.assert_array_equal(result, np.pad(image, 1, mode="reflect"))


def test_correlation_and_convolution_match_opencv_reference():
    rng = np.random.default_rng(8)
    image = rng.normal(size=(11, 13))
    kernel = np.array([[1.0, 2.0, -1.0], [0.5, 0.0, 3.0], [-2.0, 1.0, 0.25]])

    actual_correlation = correlate2d(image, kernel)
    expected_correlation = cv2.filter2D(
        image, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101
    )
    actual_convolution = convolve2d(image, kernel)
    expected_convolution = cv2.filter2D(
        image,
        cv2.CV_64F,
        np.flip(kernel, axis=(0, 1)),
        borderType=cv2.BORDER_REFLECT_101,
    )

    np.testing.assert_allclose(actual_correlation, expected_correlation, atol=1e-10)
    np.testing.assert_allclose(actual_convolution, expected_convolution, atol=1e-10)


def test_gaussian_kernel_is_symmetric_and_normalized():
    kernel = gaussian_kernel(5, 1.25)

    assert kernel.shape == (5, 5)
    assert kernel.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(kernel, kernel[::-1, ::-1])


def test_mean_filter_matches_opencv_reference():
    rng = np.random.default_rng(11)
    image = rng.uniform(0, 255, size=(12, 14))
    kernel = np.full((3, 3), 1.0 / 9.0)

    actual = mean_filter(image, 3)
    expected = cv2.filter2D(
        image, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101
    )

    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_median_filter_matches_opencv_on_interior_and_across_chunks():
    rng = np.random.default_rng(18)
    image = rng.integers(0, 256, size=(19, 21), dtype=np.uint8)

    actual = median_filter(image, 5, chunk_rows=3)
    expected = cv2.medianBlur(image, 5)

    np.testing.assert_array_equal(actual[2:-2, 2:-2], expected[2:-2, 2:-2])
    assert actual.shape == image.shape
    assert actual.dtype == np.float64


def test_sobel_derivatives_match_opencv_reference():
    rng = np.random.default_rng(22)
    image = rng.normal(size=(15, 17))

    gx, gy, magnitude = sobel(image)
    expected_x = cv2.Sobel(
        image, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101
    )
    expected_y = cv2.Sobel(
        image, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101
    )

    np.testing.assert_allclose(gx, expected_x, atol=1e-10)
    np.testing.assert_allclose(gy, expected_y, atol=1e-10)
    np.testing.assert_allclose(magnitude, np.hypot(expected_x, expected_y), atol=1e-10)


def test_laplacian_sign_convention_and_opencv_reference():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 0.0

    response = laplacian(image)
    expected = cv2.Laplacian(
        image, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101
    )

    np.testing.assert_allclose(response, expected, atol=1e-10)
    assert response[4, 4] == 400.0


def test_log_kernel_is_zero_sum_and_dark_impulse_gives_positive_center():
    kernel = log_kernel(7, 1.2)
    image = np.full((15, 15), 100.0)
    image[7, 7] = 0.0

    response = laplacian_of_gaussian(image, 7, 1.2)

    assert kernel.sum() == pytest.approx(0.0, abs=1e-12)
    assert response[7, 7] > 0
    np.testing.assert_allclose(
        laplacian_of_gaussian(np.full((8, 9), 30.0), 7, 1.2),
        0,
        atol=1e-12,
    )


@pytest.mark.parametrize("size", [0, 2, -3])
def test_filters_reject_invalid_kernel_sizes(size):
    with pytest.raises(ValueError):
        gaussian_kernel(size, 1.0)
    with pytest.raises(ValueError):
        mean_filter(np.zeros((3, 3)), size)
    with pytest.raises(ValueError):
        median_filter(np.zeros((3, 3)), size)
