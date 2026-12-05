import numpy as np
import pytest

from src.point_ops import (
    contrast_stretch,
    gamma_transform,
    log_transform,
    negative,
    normalize_to_uint8,
)


def test_negative_and_gamma_transform_match_equations():
    image = np.array([[0.0, 127.5, 255.0]])

    np.testing.assert_allclose(negative(image), [[255.0, 127.5, 0.0]])
    np.testing.assert_allclose(gamma_transform(image, 2.0), [[0.0, 63.75, 255.0]])


def test_log_transform_matches_equation_and_endpoints():
    image = np.array([[0.0, 255.0]])

    scale = 255.0 / np.log(256.0)
    np.testing.assert_allclose(log_transform(image, c=scale), [[0.0, 255.0]])


def test_contrast_stretch_maps_endpoints_and_clips_outliers():
    image = np.array([[-1.0, 0.0, 5.0, 10.0, 12.0]])

    result = contrast_stretch(image, low=0, high=10)

    np.testing.assert_allclose(result, [[0.0, 0.0, 127.5, 255.0, 255.0]])


def test_constant_contrast_stretch_and_uint8_normalization_are_defined():
    image = np.full((2, 3), 7.0)

    np.testing.assert_array_equal(contrast_stretch(image), np.zeros((2, 3)))
    result = normalize_to_uint8(image)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, np.zeros((2, 3), dtype=np.uint8))


def test_normalize_to_uint8_maps_range_using_rounding():
    image = np.array([[-2.0, 0.0, 1.0, 2.0]])

    result = normalize_to_uint8(image)

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, [[0, 128, 191, 255]])


@pytest.mark.parametrize(
    ("operation", "args"),
    [
        (negative, {"max_value": 0}),
        (gamma_transform, {"gamma": 0}),
    ],
)
def test_point_operations_reject_invalid_parameters(operation, args):
    with pytest.raises(ValueError):
        operation(np.zeros((2, 2)), **args)


def test_gamma_transform_rejects_values_outside_eight_bit_range():
    with pytest.raises(ValueError):
        gamma_transform(np.array([[256.0]]), 1.0)
