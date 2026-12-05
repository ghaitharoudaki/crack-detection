# Phase 5: Evaluation metrics

**Status:** Implementation complete; CFD evaluation is blocked until dataset files are available.

## What was implemented

- Added `src/metrics.py` with confusion counts, strict precision/recall/F1/IoU/
  accuracy, pooled metrics from summed counts, square max-filter dilation, and
  tolerance-based precision/recall/F1/IoU.
- Added `scripts/evaluate.py` with `--method all|m1|m2|m3|m4`; it writes
  per-image and summary CSV files under `Config.results_tables`.
- Added `tests/test_metrics.py` with hand-computed strict and pooled metrics,
  zero-denominator behavior, OpenCV dilation comparison, and tolerance-radius
  cases.

## Design decisions

- Masks are treated as boolean crack/background arrays and must be equal-shaped
  two-dimensional inputs. Zero-denominator metric values are defined as zero.
- Tolerance dilation uses a square `(2t+1) x (2t+1)` max filter implemented
  with NumPy sliding windows and false padding.
- Per-image metrics report population mean and standard deviation. Dataset
  pooled strict metrics are computed from summed TP, FP, FN, and TN counts.
- Accuracy is included for context, but precision, recall, F1, and IoU remain
  the more informative metrics for the imbalanced crack class.

## Commands and results

- `python -m pytest -q tests/test_metrics.py` — **7 passed**.
- `python -m pytest -q` — **63 passed**.
- `python scripts/evaluate.py --help` — passed; displayed supported methods.
- `python scripts/evaluate.py --method m1` — blocked as expected:
  `FileNotFoundError: No CFD JPG images found in ...\\data\\raw\\CFD\\image`.
- `python -m compileall -q src tests scripts` and
  `git diff --cached --check` — passed.
- No metrics CSV or dataset scores were produced because `data/raw/CFD/image`
  is absent. Do not mark the Phase 5 exit criteria complete until CFD data is
  installed and evaluation runs.
