import numpy as np
import pytest

from config import Config
from src.methods import detect_cracks


def sample_cracked_rgb() -> np.ndarray:
    rgb = np.full((48, 64, 3), 180, dtype=np.uint8)
    rgb[8:40, 31:33, :] = 35
    return rgb


@pytest.mark.parametrize("method", ["m1", "m2", "m3", "m4"])
def test_detect_cracks_returns_expected_stages_for_each_method(method):
    cfg = Config(
        denoise_method="none",
        equalize_before_processing=False,
        apply_component_filter=False,
        background_size=11,
        log_kernel_size=7,
        max_own_photo_side=64,
    )

    result = detect_cracks(sample_cracked_rgb(), method=method, cfg=cfg)

    expected_keys = {
        "gray",
        "equalized",
        "denoised",
        "response",
        "threshold",
        "raw_mask",
        "mask",
        "overlay",
        "crack_percent",
        "timings",
    }
    assert expected_keys.issubset(result)
    assert result["gray"].shape == (48, 64)
    assert result["response"].dtype == np.float64
    assert result["response"].min() >= 0
    assert result["response"].max() <= 255
    assert result["raw_mask"].dtype == np.bool_
    assert result["mask"].dtype == np.bool_
    assert result["overlay"].shape == sample_cracked_rgb().shape
    assert 0.0 <= result["crack_percent"] <= 100.0
    assert {"grayscale", "enhancement", "thresholding"}.issubset(result["timings"])


def test_detect_cracks_supports_percentile_and_component_filtering():
    cfg = Config(threshold_method="percentile", percentile_threshold=90.0)

    result = detect_cracks(sample_cracked_rgb(), method="m3", cfg=cfg)

    assert result["threshold"] >= 0
    assert result["mask"].dtype == np.bool_


@pytest.mark.parametrize("filter_type", ["ideal", "butterworth", "gaussian"])
def test_frequency_method_supports_experiment_filter_variants(filter_type):
    cfg = Config(
        frequency_filter_type=filter_type,
        denoise_method="none",
        equalize_before_processing=False,
        apply_component_filter=False,
        max_own_photo_side=64,
    )

    result = detect_cracks(sample_cracked_rgb(), method="m4", cfg=cfg)

    assert result["response"].shape == (48, 64)
    assert np.isfinite(result["response"]).all()


def test_detect_cracks_resizes_long_images_to_configured_side():
    cfg = Config(max_own_photo_side=32, denoise_method="none")
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)

    result = detect_cracks(rgb, method="m1", cfg=cfg)

    assert result["gray"].shape == (24, 32)
    assert result["overlay"].shape == (24, 32, 3)


def test_detect_cracks_rejects_invalid_method_and_rgb():
    with pytest.raises(ValueError, match="method"):
        detect_cracks(sample_cracked_rgb(), method="m5")
    with pytest.raises(ValueError, match="rgb"):
        detect_cracks(np.zeros((8, 8), dtype=np.uint8))
