"""Run qualitative crack detection over images in data/own/."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config
from src.io_utils import load_rgb, save_rgb
from src.methods import detect_cracks

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def process_own_photos(
    cfg: Config = Config(), methods: tuple[str, ...] = ("m1", "m2", "m3", "m4")
) -> list[dict]:
    """Save qualitative overlays for available unlabeled team photographs.

    Equation: no metric is computed; each image is passed through
    detect_cracks and its RGB overlay is saved.
    Parameters: cfg supplies the own-photo and output directories; methods is
        a tuple of detector method identifiers.
    Returns: rows with source image, method, crack percentage, and overlay path.
    Assumptions: photos are stored directly in cfg.own_photos and do not have
        ground-truth masks.
    """
    image_paths = sorted(
        path
        for path in cfg.own_photos.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ) if cfg.own_photos.is_dir() else []
    if not image_paths:
        raise FileNotFoundError(f"No own-photo images found in {cfg.own_photos}")
    if not methods or any(method not in {"m1", "m2", "m3", "m4"} for method in methods):
        raise ValueError("methods must contain one or more of m1, m2, m3, m4")

    cfg.results_own_photos.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in image_paths:
        rgb = load_rgb(image_path)
        for method in methods:
            result = detect_cracks(rgb, method=method, cfg=cfg)
            source_tag = image_path.suffix.lower().lstrip(".")
            output_path = (
                cfg.results_own_photos
                / f"{image_path.stem}_{source_tag}_{method}_overlay.png"
            )
            save_rgb(output_path, result["overlay"])
            row = {
                "image": image_path.name,
                "method": method,
                "crack_percent": result["crack_percent"],
                "overlay": str(output_path),
            }
            rows.append(row)
            print(
                f"{image_path.name} [{method}]: "
                f"{result['crack_percent']:.3f}% -> {output_path}"
            )
    return rows


def main() -> None:
    """Parse method selection and process own photographs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("all", "m1", "m2", "m3", "m4"),
        default="all",
        help="method to run (default: all)",
    )
    args = parser.parse_args()
    methods = ("m1", "m2", "m3", "m4") if args.method == "all" else (args.method,)
    process_own_photos(Config(), methods)


if __name__ == "__main__":
    main()
