"""Evaluate one or all detection methods over the CrackForest dataset."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config
from src.io_utils import iter_cfd_pairs, load_cfd_ground_truth, load_rgb
from src.methods import detect_cracks
from src.metrics import (
    compute_metrics,
    confusion_counts,
    metrics_from_counts,
    tolerant_metrics,
)

METHODS = ("m1", "m2", "m3", "m4")
METRIC_FIELDS = (
    "precision",
    "recall",
    "f1",
    "iou",
    "accuracy",
    "tolerant_precision",
    "tolerant_recall",
    "tolerant_f1",
    "tolerant_iou",
)


def _write_rows(path: Path, rows: list[dict]) -> None:
    """Write dictionaries with a consistent header to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_method(
    method: str, cfg: Config = Config()
) -> tuple[list[dict], dict]:
    """Evaluate one detector method per CFD image and aggregate its metrics.

    Equation: per-image scores are computed from pixel confusion counts;
    aggregate columns are the per-image mean/std and pooled counts over images.
    Parameters: method is m1, m2, m3, or m4; cfg supplies paths and detector
        parameters.
    Returns: (per_image_rows, summary_row), both suitable for CSV output.
    Assumptions: CFD images and masks have matching dimensions, and each
        ground-truth crack mask uses value 2 in its MATLAB segmentation.
    """
    pairs = list(iter_cfd_pairs(cfg.cfd_images, cfg.cfd_ground_truth))
    if not pairs:
        raise FileNotFoundError(
            "No matching CFD image/ground-truth pairs found. Download CFD "
            "and place images and .mat masks under Config.cfd_root."
        )

    rows = []
    totals = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for image_path, ground_truth_path in pairs:
        rgb = load_rgb(image_path)
        ground_truth = load_cfd_ground_truth(ground_truth_path)
        result = detect_cracks(rgb, method=method, cfg=cfg)
        prediction = result["mask"]
        if prediction.shape != ground_truth.shape:
            raise ValueError(
                f"Prediction and ground truth sizes differ for {image_path.name}: "
                f"{prediction.shape} vs {ground_truth.shape}"
            )
        strict = compute_metrics(prediction, ground_truth)
        tolerant = tolerant_metrics(
            prediction, ground_truth, tolerance=cfg.tolerance
        )
        counts = confusion_counts(prediction, ground_truth)
        for key in totals:
            totals[key] += counts[key]
        rows.append(
            {
                "image": image_path.name,
                "method": method,
                **{name: strict[name] for name in METRIC_FIELDS[:5]},
                **tolerant,
                "processing_seconds": sum(result["timings"].values()),
            }
        )

    per_image_values = {
        name: [float(row[name]) for row in rows] for name in METRIC_FIELDS
    }
    summary = {"method": method, "image_count": len(rows), **totals}
    for name, values in per_image_values.items():
        summary[f"{name}_mean"] = float(sum(values) / len(values))
        mean = summary[f"{name}_mean"]
        summary[f"{name}_std"] = float(
            (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
        )
    summary["processing_seconds_mean"] = float(
        sum(float(row["processing_seconds"]) for row in rows) / len(rows)
    )
    summary.update(
        {f"pooled_{key}": value for key, value in metrics_from_counts(totals).items()}
    )
    return rows, summary


def main() -> None:
    """Evaluate requested methods and write per-image and summary CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("all", *METHODS),
        default="all",
        help="method to evaluate (default: all)",
    )
    args = parser.parse_args()
    cfg = Config()
    methods = METHODS if args.method == "all" else (args.method,)

    all_summaries = []
    for method in methods:
        per_image, summary = evaluate_method(method, cfg)
        _write_rows(cfg.results_tables / f"metrics_{method}_per_image.csv", per_image)
        all_summaries.append(summary)
    _write_rows(cfg.results_tables / "metrics_summary.csv", all_summaries)
    print(f"Wrote evaluation tables to {cfg.results_tables}")


if __name__ == "__main__":
    main()
