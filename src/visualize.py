"""Matplotlib visualization helpers for crack-detection stages."""

import numpy as np
from matplotlib import pyplot as plt

from config import Config
from src.io_utils import resize_long_side


def plot_pipeline(rgb: np.ndarray, result: dict, cfg: Config = Config()):
    """Create a stage-by-stage figure from a detector result.

    Equation: no image-processing transform is performed; arrays are displayed
    in the sequence RGB, grayscale, equalized, denoised, response, raw mask,
    final mask, and red overlay.
    Parameters: rgb is the original RGB image; result is the dictionary returned
        by detect_cracks; cfg supplies the maximum display side.
    Returns: a Matplotlib Figure with eight labeled panels.
    Assumptions: result contains the documented detect_cracks keys and stage
        images share a common spatial shape.
    """
    display_rgb = resize_long_side(np.asarray(rgb, dtype=np.uint8), cfg.max_own_photo_side)
    if display_rgb.shape[:2] != result["gray"].shape:
        raise ValueError("RGB image and detector stages must have matching shapes")

    figure, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    panels = [
        ("RGB input", display_rgb, None),
        ("Grayscale", result["gray"], "gray"),
        ("Equalized", result["equalized"], "gray"),
        ("Denoised", result["denoised"], "gray"),
        (f"Response (T={result['threshold']})", result["response"], "inferno"),
        ("Raw threshold", result["raw_mask"], "gray"),
        ("Final mask", result["mask"], "gray"),
        ("Cracks overlaid", result["overlay"], None),
    ]
    for axis, (title, image, color_map) in zip(axes.ravel(), panels):
        axis.imshow(image, cmap=color_map, vmin=0 if color_map == "gray" else None)
        axis.set_title(title)
        axis.axis("off")
    return figure
