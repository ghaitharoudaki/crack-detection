from pathlib import Path

import cv2
import numpy as np
import pytest

from config import Config
from scripts import evaluate
from src.metrics import (
    compute_metrics,
    confusion_counts,
    dilate_mask,
    max_filter,
    metrics_from_counts,
    tolerant_metrics,
)


def test_confusion_counts_and_strict_metrics_hand_computed():
    prediction = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
    ground_truth = np.array([[1, 0, 1], [0, 1, 0]], dtype=bool)

    counts = confusion_counts(prediction, ground_truth)
    metrics = compute_metrics(prediction, ground_truth)

    assert counts == {"TP": 1, "FP": 2, "FN": 2, "TN": 1}
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(1 / 3)
    assert metrics["iou"] == pytest.approx(1 / 5)
    assert metrics["accuracy"] == pytest.approx(1 / 3)


def test_pooled_metrics_use_summed_confusion_counts():
    metrics = metrics_from_counts({"TP": 4, "FP": 1, "FN": 3, "TN": 12})

    assert metrics["precision"] == pytest.approx(4 / 5)
    assert metrics["recall"] == pytest.approx(4 / 7)
    assert metrics["f1"] == pytest.approx(8 / 12)
    assert metrics["iou"] == pytest.approx(4 / 8)
    assert metrics["accuracy"] == pytest.approx(16 / 20)


def test_zero_division_scores_are_zero():
    empty = np.zeros((3, 4), dtype=bool)

    metrics = compute_metrics(empty, empty)
    tolerant = tolerant_metrics(empty, empty)

    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0
    assert metrics["iou"] == 0
    assert tolerant["tolerant_precision"] == 0
    assert tolerant["tolerant_recall"] == 0
    assert tolerant["tolerant_iou"] == 0


def test_max_filter_matches_opencv_dilation_reference():
    mask = np.array(
        [[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]],
        dtype=np.uint8,
    )

    actual = max_filter(mask, 3)
    expected = cv2.dilate(
        mask, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT
    ).astype(bool)

    np.testing.assert_array_equal(actual, expected)


def test_tolerance_accepts_nearby_but_not_distant_crack_pixels():
    ground_truth = np.zeros((9, 9), dtype=bool)
    prediction = np.zeros_like(ground_truth)
    ground_truth[4, 4] = True
    prediction[4, 6] = True

    within_tolerance = tolerant_metrics(prediction, ground_truth, tolerance=2)
    outside_tolerance = tolerant_metrics(prediction, ground_truth, tolerance=1)

    assert within_tolerance["tolerant_precision"] == 1
    assert within_tolerance["tolerant_recall"] == 1
    assert outside_tolerance["tolerant_precision"] == 0
    assert outside_tolerance["tolerant_recall"] == 0


def test_dilate_mask_radius_zero_preserves_input():
    mask = np.array([[True, False], [False, True]])

    np.testing.assert_array_equal(dilate_mask(mask, tolerance=0), mask)


def test_evaluate_method_aggregates_per_image_and_pooled_metrics(monkeypatch):
    pairs = [
        (Path("first.jpg"), Path("first.mat")),
        (Path("second.jpg"), Path("second.mat")),
    ]
    ground_truths = [
        np.array([[1, 0], [0, 0]], dtype=bool),
        np.array([[1, 0], [0, 0]], dtype=bool),
    ]
    predictions = [
        np.array([[1, 0], [0, 0]], dtype=bool),
        np.zeros((2, 2), dtype=bool),
    ]
    pair_index = {"value": 0}

    def fake_ground_truth(_path):
        index = pair_index["value"]
        pair_index["value"] += 1
        return ground_truths[index]

    monkeypatch.setattr(evaluate, "iter_cfd_pairs", lambda *_: pairs)
    monkeypatch.setattr(evaluate, "load_rgb", lambda _path: np.zeros((2, 2, 3)))
    monkeypatch.setattr(evaluate, "load_cfd_ground_truth", fake_ground_truth)
    monkeypatch.setattr(
        evaluate,
        "detect_cracks",
        lambda *_args, **_kwargs: {
            "mask": predictions.pop(0),
            "timings": {"grayscale": 0.25, "overlay": 0.25},
        },
    )

    rows, summary = evaluate.evaluate_method(
        "m1", Config(tolerance=0)
    )

    assert len(rows) == 2
    assert summary["image_count"] == 2
    assert summary["f1_mean"] == pytest.approx(0.5)
    assert summary["pooled_precision"] == pytest.approx(1.0)
    assert summary["pooled_recall"] == pytest.approx(0.5)
    assert summary["processing_seconds_mean"] == pytest.approx(0.5)
