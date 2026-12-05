"""Run the Phase 6 algorithm and parameter comparisons on CFD."""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config
from src.frequency import (
    apply_frequency_filter,
    butterworth_hp,
    log_spectrum,
)
from src.histogram import histogram, otsu_threshold
from src.io_utils import (
    iter_cfd_pairs,
    load_cfd_ground_truth,
    load_rgb,
    save_rgb,
)
from src.methods import detect_cracks
from src.point_ops import normalize_to_uint8
from src.visualize import plot_pipeline
from scripts.evaluate import evaluate_method


def _write_rows(path: Path, rows: list[dict]) -> None:
    """Write experiment summary rows to a CSV file."""
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_variant(
    experiment: str,
    variant: str,
    method: str,
    cfg: Config,
    parameters: dict,
) -> dict:
    """Evaluate one fixed method/configuration and attach its setting labels.

    Equation: each summary metric follows `evaluate_method`; this helper only
    records the experiment and parameter values beside those measured scores.
    Parameters: experiment and variant identify the setting; method and cfg
        define the detector; parameters are scalar CSV-ready settings.
    Returns: a summary row containing real per-image aggregate metrics and the
        configuration values used to produce them.
    Assumptions: the CFD image/ground-truth dataset is present and paired.
    """
    _, summary = evaluate_method(method, cfg)
    return {
        "experiment": experiment,
        "variant": variant,
        "method": method,
        **parameters,
        **summary,
    }


def _save_bar_figure(
    path: Path, rows: list[dict], title: str, metrics: tuple[str, ...]
) -> None:
    """Plot measured mean metrics from experiment summary rows."""
    if not rows:
        return
    labels = [str(row["variant"]) for row in rows]
    x = np.arange(len(labels))
    width = 0.8 / len(metrics)
    figure, axis = plt.subplots(figsize=(max(8, len(labels) * 0.8), 5))
    for index, metric in enumerate(metrics):
        values = [float(row[f"{metric}_mean"]) for row in rows]
        axis.bar(x + index * width, values, width, label=metric)
    axis.set_title(title)
    axis.set_ylabel("Mean score")
    axis.set_xticks(x + width * (len(metrics) - 1) / 2)
    axis.set_xticklabels(labels, rotation=40, ha="right")
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _save_precision_recall_figure(path: Path, rows: list[dict]) -> None:
    """Plot measured per-variant precision and recall values."""
    figure, axis = plt.subplots(figsize=(8, 6))
    for row in rows:
        precision = float(row["precision_mean"])
        recall = float(row["recall_mean"])
        axis.scatter(recall, precision)
        axis.annotate(str(row["variant"]), (recall, precision), fontsize=6)
    axis.set_xlabel("Mean recall")
    axis.set_ylabel("Mean precision")
    axis.set_title("Phase D measured precision-recall trade-off")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _save_response_and_spectrum(rgb: np.ndarray, cfg: Config) -> None:
    """Save response histogram and Fourier spectrum/filter illustrations.

    Equation: response histogram counts quantized response levels; spectrum is
    log(1 + |FFT(centered, zero-padded image)|).
    Parameters: rgb is one CFD RGB image; cfg supplies processing settings and
        output paths.
    Returns: None; saves response_histogram.png and frequency_spectrum.png.
    Assumptions: figures illustrate this image only and are not dataset scores.
    """
    result = detect_cracks(rgb, method="m3", cfg=cfg)
    response = normalize_to_uint8(result["response"])
    threshold = otsu_threshold(response)
    counts = histogram(response)
    spectrum, _ = log_spectrum(result["denoised"])
    height, width = result["denoised"].shape
    filter_image = butterworth_hp(
        2 * height,
        2 * width,
        d0=cfg.butterworth_d0,
        order=cfg.butterworth_order,
    )
    filtered = apply_frequency_filter(result["denoised"], filter_image)

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(np.arange(256), counts)
    axis.axvline(threshold, color="red", linestyle="--", label=f"Otsu={threshold}")
    axis.set_xlabel("Response intensity")
    axis.set_ylabel("Pixel count")
    axis.set_title("Response histogram and Otsu threshold")
    axis.legend()
    figure.tight_layout()
    figure.savefig(cfg.results_figures / "response_histogram.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axes[0].imshow(spectrum, cmap="gray")
    axes[0].set_title("Log-magnitude spectrum")
    axes[1].imshow(filter_image, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Butterworth HP filter")
    axes[2].imshow(filtered, cmap="gray")
    axes[2].set_title("Filtered image")
    for axis in axes:
        axis.axis("off")
    figure.savefig(cfg.results_figures / "frequency_spectrum.png", dpi=150)
    plt.close(figure)


def _save_representative_figures(
    pairs: list[tuple[Path, Path]], cfg: Config
) -> None:
    """Save stage panels and method masks for up to three real CFD examples.

    Equation: no additional metric is computed; each panel displays the
    predicted method masks beside the source image and its labeled mask.
    Parameters: pairs contains image/ground-truth paths; cfg supplies detector
        parameters and the figure output path.
    Returns: None; saves representative stage and method-comparison panels.
    Assumptions: each selected image and ground-truth mask have matching sizes.
    """
    for image_path, ground_truth_path in pairs[:3]:
        rgb = load_rgb(image_path)
        ground_truth = load_cfd_ground_truth(ground_truth_path)
        results = {
            method: detect_cracks(rgb, method=method, cfg=cfg)
            for method in ("m1", "m2", "m3", "m4")
        }
        if results["m3"]["mask"].shape != ground_truth.shape:
            raise ValueError(
                f"Ground truth and resized image dimensions differ for "
                f"{image_path.name}: {ground_truth.shape} vs "
                f"{results['m3']['mask'].shape}"
            )

        stage_figure = plot_pipeline(rgb, results["m3"], cfg)
        stage_figure.savefig(
            cfg.results_figures / f"stages_{image_path.stem}.png", dpi=150
        )
        plt.close(stage_figure)

        panels = [
            ("RGB input", rgb, None),
            ("Ground truth", ground_truth, "gray"),
            ("M1 Sobel", results["m1"]["mask"], "gray"),
            ("M2 LoG", results["m2"]["mask"], "gray"),
            ("M3 background", results["m3"]["mask"], "gray"),
            ("M4 high-pass", results["m4"]["mask"], "gray"),
            ("M3 response", results["m3"]["response"], "inferno"),
            ("M3 overlay", results["m3"]["overlay"], None),
        ]
        figure, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
        for axis, (title, image, color_map) in zip(axes.ravel(), panels):
            axis.imshow(image, cmap=color_map)
            axis.set_title(title)
            axis.axis("off")
        figure.savefig(
            cfg.results_figures / f"method_comparison_{image_path.stem}.png",
            dpi=150,
        )
        plt.close(figure)


def run_experiments(cfg: Config = Config()) -> dict[str, list[dict]]:
    """Run experiment groups A-D and save their summary CSVs and figures.

    Equation: each row is produced by evaluating the configured detector over
    the dataset; group definitions change only the listed parameter values.
    Parameters: cfg contains the CFD paths, algorithm defaults, and output
        directories.
    Returns: a mapping from experiment label to measured summary rows.
    Assumptions: CFD files are available; all reported numbers come from
        `evaluate_method`, never from placeholders.
    """
    pairs = list(iter_cfd_pairs(cfg.cfd_images, cfg.cfd_ground_truth))
    if not pairs:
        raise FileNotFoundError("No matching CFD image/ground-truth pairs found.")

    results: dict[str, list[dict]] = {
        "A": [],
        "B": [],
        "C": [],
        "D": [],
        "E": [],
    }

    for method in ("m1", "m2", "m3", "m4"):
        results["A"].append(
            _evaluate_variant("A", method, method, cfg, {})
        )

    for equalize in (False, True):
        for denoise in ("median", "gaussian"):
            variant_cfg = replace(
                cfg,
                equalize_before_processing=equalize,
                denoise_method=denoise,
            )
            label = f"equalize={equalize},denoise={denoise}"
            results["B"].append(
                _evaluate_variant(
                    "B",
                    label,
                    "m3",
                    variant_cfg,
                    {
                        "equalize": equalize,
                        "denoise": denoise,
                    },
                )
            )

    for sigma in cfg.log_sigmas:
        variant_cfg = replace(cfg, selected_log_sigma=sigma)
        results["C"].append(
            _evaluate_variant(
                "C", f"log_sigma={sigma}", "m2", variant_cfg, {"log_sigma": sigma}
            )
        )
    for d0 in cfg.butterworth_d0_values:
        for order in cfg.butterworth_orders:
            variant_cfg = replace(
                cfg,
                butterworth_d0=float(d0),
                butterworth_order=order,
                frequency_filter_type="butterworth",
            )
            results["C"].append(
                _evaluate_variant(
                    "C",
                    f"butterworth_d0={d0},order={order}",
                    "m4",
                    variant_cfg,
                    {"filter_type": "butterworth", "d0": d0, "order": order},
                )
            )
    for filter_type in ("ideal", "butterworth", "gaussian"):
        variant_cfg = replace(cfg, frequency_filter_type=filter_type)
        results["C"].append(
            _evaluate_variant(
                "C",
                f"filter={filter_type}",
                "m4",
                variant_cfg,
                {"filter_type": filter_type},
            )
        )
    for background_size in cfg.median_background_sizes:
        variant_cfg = replace(cfg, background_size=background_size)
        results["C"].append(
            _evaluate_variant(
                "C",
                f"background_size={background_size}",
                "m3",
                variant_cfg,
                {"background_size": background_size},
            )
        )

    for connectivity in (4, 8):
        for min_area in (0, 20, 50, 100):
            for shape_filter in (False, True):
                for threshold_method in ("otsu", "percentile"):
                    variant_cfg = replace(
                        cfg,
                        connectivity=connectivity,
                        min_component_area=min_area,
                        min_elongation=(
                            cfg.min_elongation if shape_filter else 1.0
                        ),
                        threshold_method=threshold_method,
                    )
                    label = (
                        f"conn={connectivity},area={min_area},"
                        f"shape={shape_filter},threshold={threshold_method}"
                    )
                    results["D"].append(
                        _evaluate_variant(
                            "D",
                            label,
                            "m3",
                            variant_cfg,
                            {
                                "connectivity": connectivity,
                                "min_area": min_area,
                                "shape_filter": shape_filter,
                                "threshold": threshold_method,
                            },
                        )
                    )

    for group in ("A", "B", "C", "D"):
        _write_rows(
            cfg.results_tables / f"exp{group}_summary.csv", results[group]
        )
    _save_bar_figure(
        cfg.results_figures / "expA_method_scores.png",
        results["A"],
        "Method comparison on CFD",
        ("f1", "iou", "tolerant_f1"),
    )
    _save_bar_figure(
        cfg.results_figures / "expB_preprocessing_scores.png",
        results["B"],
        "Preprocessing comparison using M3",
        ("f1", "iou"),
    )
    _save_bar_figure(
        cfg.results_figures / "expA_timing.png",
        results["A"],
        "Mean processing time by method",
        ("processing_seconds",),
    )
    _save_precision_recall_figure(
        cfg.results_figures / "expD_precision_recall.png", results["D"]
    )
    _save_response_and_spectrum(load_rgb(pairs[0][0]), cfg)
    _save_representative_figures(pairs, cfg)
    own_image_paths = sorted(
        path
        for path in cfg.own_photos.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ) if cfg.own_photos.is_dir() else []
    if own_image_paths:
        overlay_directory = cfg.results_figures / "expE_own_photos"
        overlay_directory.mkdir(parents=True, exist_ok=True)
        for image_path in own_image_paths:
            rgb = load_rgb(image_path)
            for method in ("m1", "m2", "m3", "m4"):
                result = detect_cracks(rgb, method=method, cfg=cfg)
                source_tag = image_path.suffix.lower().lstrip(".")
                output_path = (
                    overlay_directory / f"{image_path.stem}_{source_tag}_{method}.png"
                )
                save_rgb(output_path, result["overlay"])
                results["E"].append(
                    {
                        "experiment": "E",
                        "image": image_path.name,
                        "method": method,
                        "crack_percent": result["crack_percent"],
                        "processing_seconds": sum(result["timings"].values()),
                        "overlay": str(output_path),
                    }
                )
        _write_rows(cfg.results_tables / "expE_qualitative.csv", results["E"])
    else:
        print(f"Skipping experiment E: no own photos found in {cfg.own_photos}")
    return results


def main() -> None:
    """Run the full required experiment set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    results = run_experiments(Config())
    print(
        "Wrote experiment tables and figures; measured variants: "
        + ", ".join(f"{key}={len(rows)}" for key, rows in results.items())
    )


if __name__ == "__main__":
    main()
