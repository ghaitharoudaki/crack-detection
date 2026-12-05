"""Image and CrackForest Dataset input/output helpers."""

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from scipy.io import loadmat


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as RGB uint8."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path: str | Path, rgb: np.ndarray) -> None:
    """Save an RGB uint8 image."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(output), bgr):
        raise OSError(f"Could not write image: {output}")


def resize_long_side(rgb: np.ndarray, max_side: int) -> np.ndarray:
    """Resize an RGB image isotropically so its longest side is <= max_side."""
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return rgb
    scale = max_side / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(rgb, (new_width, new_height), interpolation=cv2.INTER_AREA)


def inspect_mat(path: str | Path) -> dict:
    """Load a MATLAB file and print its top-level structure."""
    mat = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    printable = {key: value for key, value in mat.items() if not key.startswith("__")}
    print(f"MAT contents for {path}:")
    for key, value in printable.items():
        print(f"  {key}: shape={getattr(value, 'shape', None)}, type={type(value).__name__}")
        if hasattr(value, "_fieldnames"):
            print(f"    fields={value._fieldnames}")
    return printable


def load_cfd_ground_truth(path: str | Path) -> np.ndarray:
    """Load CFD ground truth as a boolean crack mask.

    CFD v1 stores a MATLAB struct as ``groundTruth.Segmentation`` (typically
    1 = background and 2 = crack). Common nested NumPy representations are
    handled conservatively here.
    """
    mat = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    ground_truth = mat["groundTruth"]

    if isinstance(ground_truth, np.ndarray):
        ground_truth = ground_truth.reshape(-1)[0]
    segmentation = getattr(ground_truth, "Segmentation", None)
    if segmentation is None:
        segmentation = getattr(ground_truth, "segmentation", None)
    if segmentation is None:
        raise KeyError(
            "Could not find groundTruth.Segmentation. "
            "Run inspect_mat() on this file and update the loader."
        )

    segmentation = np.asarray(segmentation)
    if segmentation.size == 0:
        raise ValueError(f"Empty ground-truth segmentation: {path}")
    return segmentation == 2


def iter_cfd_pairs(images_dir: str | Path, ground_truth_dir: str | Path) -> Iterator[tuple[Path, Path]]:
    """Yield matching CFD image/ground-truth paths."""
    images = sorted(Path(images_dir).glob("*.jpg"))
    ground_truth = {path.stem: path for path in Path(ground_truth_dir).glob("*.mat")}
    if not images:
        raise FileNotFoundError(f"No CFD JPG images found in: {images_dir}")

    for image in images:
        gt_path = ground_truth.get(image.stem)
        if gt_path is not None:
            yield image, gt_path
