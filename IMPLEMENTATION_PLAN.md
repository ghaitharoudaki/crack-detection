# Crack Detection Implementation Plan

This project uses classical image processing implemented from NumPy, with no deep learning.

## Phase 1: Repository and dataset foundations

**Status:** Complete.

Detailed completion and test results: [docs/phase-1.md](docs/phase-1.md).

**Goal:** Prepare a reproducible project skeleton and understand the data.

- Create the required package, script, test, data, results, and report directories.
- Add `config.py`, `requirements.txt`, `.gitignore`, and setup documentation.
- Implement `src/io_utils.py` for image loading, saving, resizing, and CFD `.mat` ground-truth loading.
- Inspect a CFD `.mat` file before writing the loader and document the nested mask structure.
- Implement `src/color.py` for RGB/grayscale conversion and pseudo-color overlays.
- Describe the CFD source and dataset characteristics in `data/README.md`.
- Produce an initial dataset class-imbalance statistic from real data.

**Exit criteria:** Images and ground truths load correctly; the repository can run in a clean Python 3.10+ environment.

## Phase 2: Core spatial and histogram functions

**Status:** Complete.

Detailed completion and test results: [docs/phase-2.md](docs/phase-2.md).

**Goal:** Build and verify the foundational image-processing modules.

- Implement histograms, normalized histograms, histogram equalization, and from-scratch Otsu thresholding.
- Implement point operations: negative, log, gamma, contrast stretching, and uint8 normalization.
- Implement reflection padding, 2D convolution/correlation, Gaussian and mean filters, median filtering, Sobel, Laplacian, and LoG.
- Add comparison tests against NumPy/OpenCV reference implementations where permitted.
- Add hand-computed tests for edge cases and metrics.

**Exit criteria:** `pytest -q` passes for histogram, point-operation, and spatial modules.

## Phase 3: Frequency domain and connectivity

**Status:** Complete.

Detailed completion and test results: [docs/phase-3.md](docs/phase-3.md).

**Goal:** Complete the remaining classical algorithms.

- Implement a small naive 2D DFT for verification only.
- Implement distance grids, ideal, Butterworth, and Gaussian high-pass filters.
- Implement centered frequency filtering and log-magnitude spectrum generation.
- Implement 4-/8-connected-component labeling with union-find or flood fill.
- Implement component statistics and crack-oriented area/shape filtering.
- Compare connectivity and frequency implementations against appropriate references.

**Exit criteria:** Frequency output agrees with NumPy FFT checks on small images, and labeling agrees with OpenCV on test masks.

## Phase 4: Main pipeline and four crack methods

**Status:** Complete.

Detailed completion and test results: [docs/phase-4.md](docs/phase-4.md).

**Goal:** Integrate the algorithms into a reusable detection pipeline.

- Implement `src/methods.py` with:
  - M1 Sobel gradient magnitude
  - M2 Laplacian of Gaussian
  - M3 median-background subtraction
  - M4 Butterworth high-pass response
- Implement `detect_cracks(rgb, method='m3', cfg=Config())` with every intermediate stage in its result dictionary.
- Implement binary mask generation, red overlays, cracked-area percentage, and stage timings.
- Implement the stage visualization module.
- Add `run_single.py` and verify all methods on representative images.

**Exit criteria:** One command processes arbitrary RGB images and saves or displays masks and overlays.

## Phase 5: Evaluation and metrics

**Status:** Implementation complete; CFD evaluation pending dataset files.

Detailed implementation and blocker: [docs/phase-5.md](docs/phase-5.md).

**Goal:** Measure strict and tolerant pixel-level performance.

- Implement TP, FP, FN, TN and precision, recall, F1, IoU, and accuracy.
- Implement max-filter dilation for tolerance-based precision and recall.
- Implement mean/std per-image metrics and pooled dataset metrics.
- Add `evaluate.py` for whole-dataset evaluation.
- Verify every metric with hand-computed examples and edge cases.

**Exit criteria:** CFD evaluation produces reproducible CSV metrics and timing summaries.

## Phase 6: Parameter and algorithm experiments

**Status:** Experiment runner implemented; real runs pending CFD and own-photo data.

Detailed implementation and blocker: [docs/phase-6.md](docs/phase-6.md).

**Goal:** Run the required comparisons and collect real evidence.

- Experiment A: M1 versus M2 versus M3 versus M4.
- Experiment B: histogram equalization on/off and median versus Gaussian denoising.
- Experiment C: LoG scales, Butterworth parameters, frequency-filter types, and median window sizes.
- Experiment D: 4-/8-connectivity, component settings, elongation filtering, and Otsu versus percentile thresholding.
- Experiment E: CFD results versus qualitative own-photo results.
- Generate response histograms, spectra, stage panels, method comparisons, bar charts, precision/recall plots, and timing figures.
- Select real worst-case examples for `results/failure_cases/`.

**Exit criteria:** All experiment CSV and figure outputs come from executed code; no invented placeholders remain in results.

## Phase 7: Own photos and generalization

**Status:** Runner implemented; qualitative run pending own photos.

Detailed implementation and blocker: [docs/phase-7.md](docs/phase-7.md).

**Goal:** Demonstrate the pipeline on new, unlabeled images.

- Collect 10–15 phone photos of walls, plaster, and concrete cracks.
- Resize longer image sides to at most 640 pixels before processing.
- Run `run_own_photos.py` and inspect overlays.
- Document qualitative successes and failures without implying ground-truth validation.

**Exit criteria:** The pipeline works on arbitrary own-photo resolutions and produces saved overlays.

## Phase 8: Report, presentation, and oral preparation

**Goal:** Produce defendable course deliverables.

- Fill `report/outline.md` with the 15 required sections.
- Pull only executed numbers from `results/tables/*.csv` and only real figures from `results/figures/`.
- Add equations, implementation explanations, dataset discussion, results, limitations, and future work.
- Prepare slides covering problem, theory, algorithms, experiments, interpretation, and failure cases.
- Each teammate reviews every module and rehearses defending both modules and all core equations.
- Run the complete test suite and all reproducible commands before submission.

**Exit criteria:** Tests pass, commands work, report and slides are backed by measured results, and both students can explain the implementation.

## Verification commands

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python scripts/run_single.py --image data/own/wall1.jpg --method m3
python scripts/evaluate.py --method all
python scripts/run_experiments.py
python scripts/run_own_photos.py
pytest -q
```
