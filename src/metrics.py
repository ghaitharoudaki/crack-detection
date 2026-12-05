"""Strict and tolerance-based pixel metrics implemented with NumPy."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _validate_masks(
    prediction: np.ndarray, ground_truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate equal-shaped, non-empty two-dimensional masks."""
    predicted = np.asarray(prediction, dtype=bool)
    truth = np.asarray(ground_truth, dtype=bool)
    if predicted.ndim != 2 or truth.ndim != 2:
        raise ValueError("prediction and ground_truth must be two-dimensional")
    if predicted.shape != truth.shape:
        raise ValueError("prediction and ground_truth must have the same shape")
    if predicted.size == 0:
        raise ValueError("masks must not be empty")
    return predicted, truth


def confusion_counts(
    prediction: np.ndarray, ground_truth: np.ndarray
) -> dict[str, int]:
    """Count pixel-level true/false positives and negatives.

    Equations: TP=sum(P & G), FP=sum(P & ~G), FN=sum(~P & G),
    TN=sum(~P & ~G).
    Parameters: prediction and ground_truth are equal-shaped binary masks.
    Returns: a dictionary with integer keys TP, FP, FN, and TN.
    Assumptions: nonzero mask values indicate crack pixels.
    """
    predicted, truth = _validate_masks(prediction, ground_truth)
    return {
        "TP": int(np.count_nonzero(predicted & truth)),
        "FP": int(np.count_nonzero(predicted & ~truth)),
        "FN": int(np.count_nonzero(~predicted & truth)),
        "TN": int(np.count_nonzero(~predicted & ~truth)),
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    """Divide metric counts, defining zero-denominator scores as zero."""
    return float(numerator / denominator) if denominator else 0.0


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    """Compute strict pixel metrics from summed confusion counts.

    Equations: precision=TP/(TP+FP), recall=TP/(TP+FN),
    F1=2*precision*recall/(precision+recall), IoU=TP/(TP+FP+FN),
    accuracy=(TP+TN)/(TP+FP+FN+TN).
    Parameters: counts is a mapping with non-negative integer TP, FP, FN, TN.
    Returns: precision, recall, f1, iou, and accuracy.
    Assumptions: a zero denominator produces a score of zero.
    """
    if any(key not in counts for key in ("TP", "FP", "FN", "TN")):
        raise ValueError("counts must contain TP, FP, FN, and TN")
    tp, fp, fn, tn = (counts[key] for key in ("TP", "FP", "FN", "TN"))
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    iou = _safe_divide(tp, tp + fp + fn)
    accuracy = _safe_divide(tp + tn, tp + fp + fn + tn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
    }


def compute_metrics(
    prediction: np.ndarray, ground_truth: np.ndarray
) -> dict[str, int | float]:
    """Compute strict pixel metrics and confusion counts.

    Equations: precision=TP/(TP+FP), recall=TP/(TP+FN),
    F1=2*precision*recall/(precision+recall), IoU=TP/(TP+FP+FN),
    accuracy=(TP+TN)/(TP+FP+FN+TN).
    Parameters: prediction and ground_truth are equal-shaped binary masks.
    Returns: a dictionary containing TP, FP, FN, TN, precision, recall, f1,
        iou, and accuracy.
    Assumptions: a zero denominator produces a score of zero; accuracy is
        included for context but should not be the primary crack metric.
    """
    counts = confusion_counts(prediction, ground_truth)
    return {**counts, **metrics_from_counts(counts)}


def max_filter(mask: np.ndarray, size: int) -> np.ndarray:
    """Apply a square binary maximum filter using sliding windows.

    Equation: output[y,x] = max(mask[y+i,x+j]) over the size-by-size window.
    Parameters: mask is a non-empty two-dimensional array; size is a positive
        odd integer.
    Returns: a boolean array with the same shape, using false-valued padding.
    Assumptions: input is interpreted as binary; zero padding keeps dilation
        within the image bounds.
    """
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or binary.size == 0:
        raise ValueError("mask must be a non-empty two-dimensional array")
    if not isinstance(size, (int, np.integer)) or size <= 0 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    radius = size // 2
    padded = np.pad(
        binary,
        ((radius, radius), (radius, radius)),
        mode="constant",
        constant_values=False,
    )
    windows = sliding_window_view(padded, (size, size))
    return np.any(windows, axis=(-2, -1))


def dilate_mask(mask: np.ndarray, tolerance: int = 2) -> np.ndarray:
    """Dilate a binary mask by a square neighborhood of the given radius.

    Equation: dilate(mask,t) = max_filter(mask, 2*t+1).
    Parameters: mask is a non-empty two-dimensional binary array; tolerance is
        a non-negative integer radius in pixels.
    Returns: a boolean mask expanded by at most tolerance pixels per axis.
    Assumptions: square neighborhoods implement Chebyshev-distance tolerance.
    """
    if not isinstance(tolerance, (int, np.integer)) or tolerance < 0:
        raise ValueError("tolerance must be a non-negative integer")
    return max_filter(mask, 2 * tolerance + 1)


def tolerant_metrics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    tolerance: int = 2,
) -> dict[str, float]:
    """Compute crack metrics that accept pixels within a tolerance radius.

    Equations: tolerant precision=sum(P & dilate(G,t))/sum(P);
    tolerant recall=sum(G & dilate(P,t))/sum(G); F1 and IoU are derived from
    those precision and recall values.
    Parameters: prediction and ground_truth are equal-shaped binary masks;
        tolerance is a non-negative pixel radius.
    Returns: tolerant_precision, tolerant_recall, tolerant_f1, and tolerant_iou.
    Assumptions: square max-filter dilation defines the tolerance neighborhood;
        empty prediction or ground-truth denominators produce zero.
    """
    predicted, truth = _validate_masks(prediction, ground_truth)
    predicted_count = int(np.count_nonzero(predicted))
    truth_count = int(np.count_nonzero(truth))
    precision = _safe_divide(
        np.count_nonzero(predicted & dilate_mask(truth, tolerance)),
        predicted_count,
    )
    recall = _safe_divide(
        np.count_nonzero(truth & dilate_mask(predicted, tolerance)),
        truth_count,
    )
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    iou = _safe_divide(f1, 2.0 - f1)
    return {
        "tolerant_precision": precision,
        "tolerant_recall": recall,
        "tolerant_f1": f1,
        "tolerant_iou": iou,
    }
