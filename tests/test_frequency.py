import numpy as np

from src.frequency import (
    apply_frequency_filter,
    butterworth_hp,
    distance_grid,
    gaussian_hp,
    ideal_hp,
    log_spectrum,
    naive_dft2,
)


def test_naive_dft_matches_numpy_fft():
    image = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
    ours = naive_dft2(image)
    reference = np.fft.fft2(image)
    np.testing.assert_allclose(ours, reference, rtol=1e-10, atol=1e-10)


def test_distance_grid_is_symmetric():
    distance = distance_grid(16, 16)
    assert distance.shape == (16, 16)
    assert np.isclose(distance.min(), 0.0)
    assert np.isfinite(distance).all()


def test_frequency_filter_shapes_and_values():
    ideal = ideal_hp(20, 20, 5)
    butterworth = butterworth_hp(20, 20, 5, 2)
    gaussian = gaussian_hp(20, 20, 5)
    assert ideal.shape == butterworth.shape == gaussian.shape == (20, 20)
    assert ideal.min() == 0
    assert ideal.max() == 1
    assert butterworth[10, 10] == 0
    assert gaussian[10, 10] == 0


def test_apply_filter_preserves_image_shape():
    image = np.zeros((12, 15), dtype=np.float64)
    image[6, 7] = 255
    result = apply_frequency_filter(image, ideal_hp(24, 30, 5))
    assert result.shape == image.shape
    assert np.isfinite(result).all()


def test_log_spectrum_has_expected_shape():
    spectrum, raw = log_spectrum(np.zeros((8, 10), dtype=np.float64))
    assert spectrum.shape == (16, 20)
    assert raw.shape == (16, 20)
