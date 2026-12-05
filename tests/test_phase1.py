import numpy as np
from scipy.io import savemat
from scipy.io.matlab import mat_struct

from src.color import overlay_mask, rgb_to_gray
from src.io_utils import load_cfd_ground_truth, load_rgb, resize_long_side, save_rgb


def test_rgb_to_gray_coefficients():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    gray = rgb_to_gray(rgb)
    np.testing.assert_allclose(gray, [[76.245, 149.685, 29.070]], atol=1e-6)


def test_overlay_mask_colors_crack_pixels_red():
    rgb = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.array([[True, False], [False, True]])
    overlay = overlay_mask(rgb, mask)

    np.testing.assert_array_equal(overlay[0, 0], [255, 0, 0])
    np.testing.assert_array_equal(overlay[0, 1], [100, 100, 100])


def test_resize_long_side_keeps_aspect_ratio():
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    resized = resize_long_side(rgb, 80)
    assert resized.shape == (40, 80, 3)


def test_load_and_save_rgb(tmp_path):
    rgb = np.zeros((10, 12, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    path = tmp_path / "red.png"

    save_rgb(path, rgb)
    loaded = load_rgb(path)

    np.testing.assert_array_equal(loaded, rgb)


def test_load_cfd_ground_truth(tmp_path):
    seg = np.ones((3, 4), dtype=np.uint8)
    seg[1, 2] = 2
    mat_path = tmp_path / "ground.mat"
    ground_truth = mat_struct()
    ground_truth.Segmentation = seg
    savemat(mat_path, {"groundTruth": ground_truth})

    mask = load_cfd_ground_truth(mat_path)

    assert mask.shape == (3, 4)
    assert mask.dtype == np.bool_
    assert mask.sum() == 1
