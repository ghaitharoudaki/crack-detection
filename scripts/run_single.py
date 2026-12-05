"""Run crack detection on a single RGB image."""

import argparse
import sys
from pathlib import Path

from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config
from src.io_utils import load_rgb
from src.methods import detect_cracks
from src.visualize import plot_pipeline


def main() -> None:
    """Parse command-line options and show or save detector stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="path to an RGB image")
    parser.add_argument(
        "--method",
        choices=("m1", "m2", "m3", "m4"),
        default="m3",
        help="crack enhancement method (default: m3)",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="save the stage figure to this path instead of opening a window",
    )
    args = parser.parse_args()

    cfg = Config()
    rgb = load_rgb(args.image)
    result = detect_cracks(rgb, method=args.method, cfg=cfg)
    print(f"Cracked area: {result['crack_percent']:.3f}%")
    for stage, seconds in result["timings"].items():
        print(f"{stage}: {seconds:.4f}s")

    figure = plot_pipeline(rgb, result, cfg)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.save, dpi=150)
    else:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
