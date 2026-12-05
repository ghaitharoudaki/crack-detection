import cv2
import numpy as np
import pytest

from src.histogram import (
    equalize_histogram,
    histogram,
    normalized_histogram,
    otsu_threshold,
)


def test_histogram_and_normalized_histogram_match_hand_computed_counts():
    image = np.array([[0, 0, 10], [10, 10, 255]], dtype=np.uint8)

    counts = histogram(image)
    probabilities = normalized_histogram(image)

    assert counts.shape == (256,)
    assert counts.dtype == np.int64
    assert counts[0] == 2
    assert counts[10] == 3
    assert counts[255] == 1
    assert counts.sum() == image.size
    np.testing.assert_allclose(
        probabilities[[0, 10, 255]], [2 / 6, 3 / 6, 1 / 6]
    )
    assert probabilities.sum() == pytest.approx(1.0)


def test_equalize_histogram_applies_project_cdf_mapping():
    image = np.array([[0, 0, 10, 10], [10, 20, 20, 20]], dtype=np.uint8)
    counts = np.bincount(image.ravel(), minlength=256)
    expected_mapping = np.floor(255 * np.cumsum(counts / image.size))

    result = equalize_histogram(image)

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected_mapping.astype(np.uint8)[image])


def test_equalization_maps_the_highest_occupied_intensity_to_255():
    image = np.arange(6, dtype=np.uint8).reshape(2, 3)

    result = equalize_histogram(image)

    assert result.max() == 255


def test_otsu_threshold_matches_opencv_on_bimodal_image():
    rng = np.random.default_rng(42)
    image = np.concatenate(
        [
            rng.integers(20, 50, size=(40, 60), dtype=np.uint8),
            rng.integers(180, 220, size=(40, 60), dtype=np.uint8),
        ],
        axis=1,
    )

    threshold = otsu_threshold(image)
    expected, _ = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    assert threshold == pytest.approx(expected, abs=1)


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        (np.zeros((2, 3), dtype=np.uint8), 0),
        (np.full((2, 3), 91, dtype=np.uint8), 91),
    ],
)
def test_otsu_threshold_handles_constant_images(image, expected):
    assert otsu_threshold(image) == expected


def test_histogram_rejects_non_uint8_or_non_grayscale_input():
    with pytest.raises(TypeError):
        histogram(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        histogram(np.zeros((2, 2, 3), dtype=np.uint8))
