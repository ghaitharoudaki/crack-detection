"""Print reproducible CrackForest Dataset statistics.

Run after downloading the dataset with scripts/download_cfd.md.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config
from src.io_utils import iter_cfd_pairs, load_cfd_ground_truth


def main() -> None:
    cfg = Config()
    pairs = list(iter_cfd_pairs(cfg.cfd_images, cfg.cfd_ground_truth))
    masks = [load_cfd_ground_truth(gt) for _, gt in pairs]

    total_pixels = sum(mask.size for mask in masks)
    crack_pixels = sum(int(mask.sum()) for mask in masks)
    crack_percent = 100.0 * crack_pixels / total_pixels
    resolutions = sorted({mask.shape for mask in masks})

    print(f"image/ground-truth pairs: {len(pairs)}")
    print(f"resolutions: {resolutions}")
    print(f"crack pixels: {crack_pixels}")
    print(f"total pixels: {total_pixels}")
    print(f"crack percent: {crack_percent:.4f}%")


if __name__ == "__main__":
    main()
