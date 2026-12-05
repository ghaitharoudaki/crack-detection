# AGENTS.md — Crack Detection on Building Surfaces (DIP Course Project)

This file gives a coding agent (Claude Code) everything it needs to help build this project.
Read it fully before writing any code, and re-read the "Hard rules" section before every major change.

---

## 1. Project context

- **Course:** Image Processing and Analysis (Computer Vision), Faculty of Informatics Engineering, Syrian Private University.
- **Team:** 2 students. Both must be able to explain every line of code in a lab interview.
- **Deadline:** ~3–4 weeks from start.
- **Topic:** Automatic detection of cracks in photos of concrete / walls / road surfaces using classical image processing (no deep learning).

### Problem statement
Visual inspection of buildings for cracks is slow, subjective and requires an expert on site. In Syria this matters a lot (post-2023-earthquake damage assessment, reconstruction). Given a photo of a surface, the system must:
1. Produce a binary mask marking crack pixels.
2. Report the cracked-area percentage of the surface.
3. Show a visual overlay (cracks in red on the original image).

### What the course covered (use these concepts — they are what will be graded)
- Digital image representation, grayscale / RGB, color maps, pseudo-color.
- Point operations: negative, log, gamma (power-law) transforms.
- Histograms: normalized histogram, histogram equalization, histogram-based thresholding.
- Pixel relationships: N4, N8, ND neighbors; 4-, 8-, m-adjacency; connectivity.
- Spatial filtering: convolution/correlation, mean, Gaussian, median (order-statistic), Laplacian, Sobel, sharpening.
- Frequency domain: 2D DFT, centering with (-1)^(x+y), spectrum display (log), ideal / Butterworth / Gaussian low-pass and high-pass filters.
- Color image processing: color models (RGB, HSV/HSI), intensity slicing / pseudo-color.

---

## 2. Hard rules (from the course project guide — do not violate)

1. **The core algorithm must be implemented by us, not by calling ready-made library functions.** The guide explicitly says a project may not be limited to calling ready functions without understanding and implementing the core part. Therefore:
   - Implement from scratch with NumPy: grayscale conversion, histogram, histogram equalization, convolution, Gaussian kernel, mean/median filters, Sobel, Laplacian / LoG, Otsu threshold, frequency-domain filters (filter design + application), connected-component labeling, component filtering, all evaluation metrics.
   - `np.fft.fft2` / `ifft2` / `fftshift` **are allowed** for the transform itself (the filter design and the filtering steps are ours). Additionally provide a small naive DFT implementation used only to verify against `np.fft` on a tiny image (for the theory part).
   - OpenCV (`cv2`) may be used **only** for: reading/writing images, resizing, drawing, and **inside tests as a reference** to verify our implementations (e.g. our convolution vs `cv2.filter2D`, our Otsu vs `cv2.threshold(..., THRESH_OTSU)`, our labeling vs `cv2.connectedComponents`).
2. **No deep learning, no scikit-image algorithms, no heavy frameworks.** Classical image processing only.
3. **Keep the stack simple.** Allowed dependencies:
   - `numpy` — all algorithms
   - `opencv-python` — I/O and test references only
   - `matplotlib` — all figures and the visual demo
   - `scipy` — **only** `scipy.io.loadmat` to read the dataset's `.mat` ground-truth files
   - `pytest` — tests
   - `tqdm` (optional) — progress bars
   Do **not** add any other dependency without asking the team first. No web frameworks, no databases, no Docker, no notebooks as the main code (a notebook for exploration is fine but the real code lives in `.py` modules).
4. **Never invent results.** Every number in tables, figures or the report must come from actually running the code. If something hasn't been run yet, write `TODO: run experiment X` instead of a number.
5. **Readable over clever.** This code will be defended in an oral lab interview. Prefer clear, commented, vectorized NumPy. Every algorithm function must have a docstring with: what it does, the equation it implements (plain text / LaTeX-ish), parameters, return value, and assumptions.
6. **Reproducible.** Fixed random seeds, all parameters in one config file, a single command to re-run every experiment, and the system must run on new images the user supplies (guide requirement: "ability to repeat the experiment on new data").

---

## 3. Tech stack & environment

- Python 3.10+
- `requirements.txt`:
  ```
  numpy
  opencv-python
  matplotlib
  scipy
  pytest
  tqdm
  ```
- Set up with `python -m venv .venv` and `pip install -r requirements.txt`.
- Must run on an ordinary laptop (CPU only). Target: < 2 s per 480×320 image for any single method.

---

## 4. Repository structure

```
crack-detection/
├── AGENTS.md
├── README.md                  # how to install, download data, run everything
├── requirements.txt
├── config.py                  # ALL parameters (kernel sizes, sigmas, D0, n, thresholds, paths)
├── data/
│   ├── raw/CFD/               # CrackForest dataset (not committed to git)
│   ├── own/                   # our own phone photos of cracked walls (no ground truth)
│   └── README.md              # where the data comes from, how to download it
├── src/
│   ├── __init__.py
│   ├── io_utils.py            # load image, load CFD ground truth, save outputs
│   ├── color.py               # rgb_to_gray, (optional) rgb_to_hsv, pseudo-color overlay
│   ├── histogram.py           # histogram, normalized histogram, equalization, otsu_threshold
│   ├── point_ops.py           # negative, gamma, log, contrast stretching, normalize_to_uint8
│   ├── spatial.py             # pad, convolve2d, gaussian_kernel, mean_filter, median_filter,
│   │                          # sobel, laplacian, log_kernel (Laplacian of Gaussian)
│   ├── frequency.py           # naive_dft2 (verification only), distance_grid, butterworth_hp,
│   │                          # gaussian_hp, ideal_hp, apply_frequency_filter, log_spectrum
│   ├── connectivity.py        # connected_components (4/8), component_stats, filter_components
│   ├── methods.py             # the 4 crack-enhancement methods + full pipeline function
│   ├── metrics.py             # confusion counts, precision, recall, F1, IoU, tolerance versions, timing
│   └── visualize.py           # stage-by-stage figures, overlays, histograms, spectra, bar charts
├── scripts/
│   ├── download_cfd.md        # manual download instructions (or a small script using git clone)
│   ├── run_single.py          # run pipeline on one image, show all stages
│   ├── evaluate.py            # run a method over the whole dataset, write metrics CSV
│   ├── run_experiments.py     # run ALL experiments in section 8, write CSVs + figures
│   └── run_own_photos.py      # run on data/own/, save overlays (qualitative results)
├── tests/
│   ├── test_spatial.py        # compare with cv2.filter2D / cv2.medianBlur / cv2.Sobel
│   ├── test_histogram.py      # compare with cv2.equalizeHist / cv2 Otsu
│   ├── test_frequency.py      # naive DFT vs np.fft on small image; filter shapes/values
│   ├── test_connectivity.py   # compare with cv2.connectedComponents (4 and 8)
│   └── test_metrics.py        # hand-computed small examples
├── results/
│   ├── tables/                # CSV files produced by scripts (never hand-edited)
│   ├── figures/               # PNG figures for report/slides
│   └── failure_cases/         # selected failure examples with notes
└── report/
    ├── outline.md             # report skeleton following the required 15 sections
    └── notes/                 # per-section notes, equations, explanations for the oral defense
```

---

## 5. Dataset

### Primary: CrackForest Dataset (CFD)
- Source: https://github.com/cuilimeng/CrackForest-dataset
- 118 RGB images of urban road surfaces, 480×320, each with a manually labeled pixel-level crack mask.
- Ground truth is in `groundTruth/*.mat`. Load with `scipy.io.loadmat`. The mask is inside a nested struct (commonly `groundTruth[0,0]['Segmentation']`, with values 1 = background, 2 = crack). **Inspect the actual file structure first and print it** before writing the loader; then convert to a boolean mask (crack = True).
- Write `data/README.md` describing: source, license/citation, number of images, resolution, color format, class imbalance (compute the % of crack pixels over the dataset and report it), and preprocessing.

### Secondary: our own photos (`data/own/`)
- 10–15 phone photos of real cracked walls/plaster/concrete taken by the team (no ground truth).
- Used for qualitative evaluation and to demonstrate the system works on new data.
- Pipeline must handle arbitrary sizes: resize so the longer side is ≤ 640 px (keep aspect ratio) before processing.

### Dataset characteristics to report (the guide requires this)
- Source and type, resolution, number of images, % crack pixels (heavy class imbalance — explains why accuracy is a bad metric here and why we use precision/recall/F1/IoU), lighting variations, textures, presence of shadows/stains/oil spots.

---

## 6. The pipeline (what to implement)

```
RGB image
  → [1] Grayscale
  → [2] Contrast normalization (histogram equalization — toggleable)
  → [3] Denoising (median or Gaussian — selectable)
  → [4] Crack enhancement  (one of 4 methods — the main comparison)
  → [5] Thresholding (Otsu, implemented from the histogram)
  → [6] Post-processing (connected components + size/shape filtering)
  → [7] Output: binary mask, red overlay, cracked-area %, timing
```

### [1] Grayscale
`Y = 0.299 R + 0.587 G + 0.114 B` (note OpenCV loads BGR — convert correctly). Return float in [0, 255].

### [2] Histogram equalization
- Normalized histogram `p(r_k) = n_k / (M·N)`.
- Mapping `s_k = (L − 1) · Σ_{j=0..k} p(r_j)`, L = 256. Apply as a lookup table.
- Must be toggleable (experiment B compares with/without).

### [3] Denoising
- `convolve2d(image, kernel, padding='reflect')`: implement with padding + `np.lib.stride_tricks.sliding_window_view` + `np.einsum` (or tensordot). Remember convolution flips the kernel; document whether you implement correlation or convolution (symmetric kernels make them equal).
- `gaussian_kernel(size, sigma)`: `G(x,y) = exp(−(x²+y²)/(2σ²))`, normalized to sum 1.
- `median_filter(image, size)`: sliding window view + `np.median` over the window axes. For large windows (used in the background method, e.g. 21–31 px) process in row chunks to limit memory, and work in `uint8`.

### [4] Crack enhancement — four methods (the core comparison)
All methods output a "crack response" map (float, higher = more likely crack), normalized to [0, 255].

**M1 — Sobel gradient magnitude (spatial, first derivative)**
- `Gx = [[-1,0,1],[-2,0,2],[-1,0,1]]`, `Gy = Gxᵀ`, magnitude `|∇f| = sqrt(Gx² + Gy²)`.
- Expected weakness (important for discussion): a crack is a thin dark *valley*; the gradient fires on both walls of the valley and is ~0 at the crack center → double edges, poor IoU, many texture responses.

**M2 — Laplacian of Gaussian (spatial, second derivative)**
- `LoG(x,y) = −(1/(πσ⁴)) · (1 − (x²+y²)/(2σ²)) · exp(−(x²+y²)/(2σ²))`; make the kernel sum to zero (subtract its mean).
- A dark thin line gives a strong *positive* LoG response at its center (sign depends on convention — verify and document). Keep only the sign corresponding to dark lines (clip the other sign to 0).
- σ controls which crack width is detected (experiment: σ ∈ {1, 1.5, 2, 3}).

**M3 — Background subtraction / local darkness (intensity-based)**
- Background estimate `B = median_filter(I, k)` with large k (e.g. 21–31), larger than crack width.
- Response `R = max(B − I, 0)` (crack pixels are darker than their local background).
- Also handles uneven illumination because B follows slow lighting changes.

**M4 — Frequency-domain high-pass (Butterworth)**
- Follow the lecture steps: pad image to 2M×2N (or next size), multiply by (−1)^(x+y) to center (or use `fftshift` and explain equivalence), compute F(u,v), multiply by H(u,v), inverse DFT, take real part, undo centering, crop.
- Butterworth HPF: `H(u,v) = 1 / (1 + (D0 / D(u,v))^(2n))`, with `D(u,v) = sqrt((u−P/2)² + (v−Q/2)²)`; handle D = 0 (set H = 0 there).
- Also implement ideal HPF and Gaussian HPF `H = 1 − exp(−D²/(2·D0²))` for the settings comparison (ideal will show ringing — good discussion point).
- High-pass output keeps both bright and dark details; keep the dark side: `R = max(−g, 0)` (document sign).
- Save the log-magnitude spectrum `log(1 + |F|)` as a figure for the report.

### [5] Otsu threshold (from scratch)
- From the normalized histogram p_i of the response map (as uint8):
  `ω(k) = Σ_{i≤k} p_i`, `μ(k) = Σ_{i≤k} i·p_i`, `μ_T = μ(L−1)`,
  `σ_B²(k) = (μ_T·ω(k) − μ(k))² / (ω(k)·(1 − ω(k)))`, pick k* = argmax (ignore ω ∈ {0,1}).
- Note in docs: Otsu assumes a bimodal histogram; crack responses are very imbalanced (few crack pixels), so Otsu may threshold too low → also support a percentile threshold (e.g. top 5–10% of responses) as a comparison setting.

### [6] Post-processing with connectivity
- `connected_components(mask, connectivity=4|8)`: implement two-pass labeling with union-find (or BFS flood fill). Return label image + number of components.
- `component_stats`: area, bounding box, centroid, and elongation from the covariance of pixel coordinates: `elongation = sqrt(λ_max / λ_min)` (eigenvalues of the 2×2 covariance; guard λ_min ≈ 0).
- `filter_components`: keep a component if `area ≥ min_area` AND (`elongation ≥ min_elong` OR `area ≥ big_area`). Cracks are long/thin; noise blobs are small/round. Branching cracks may have low elongation but large area — hence the `big_area` escape.
- Discuss 4- vs 8-connectivity: diagonal crack segments get split under 4-connectivity → removed as small blobs → lower recall.

### [7] Output
- Binary mask (uint8 0/255), overlay (crack pixels red on original RGB), cracked-area % = crack pixels / total pixels × 100, processing time per stage (`time.perf_counter`).

### Main entry point
`methods.detect_cracks(rgb, method='m3', cfg=Config()) -> dict` returning:
`{'gray', 'equalized', 'denoised', 'response', 'threshold', 'raw_mask', 'mask', 'overlay', 'crack_percent', 'timings'}`
so every intermediate stage can be visualized.

---

## 7. Evaluation (`metrics.py`)

Pixel-level, per image, then averaged over the dataset (report mean ± std; also report the dataset-level pooled version from summed TP/FP/FN).

- `TP, FP, FN, TN` from boolean masks.
- `Precision = TP/(TP+FP)`, `Recall = TP/(TP+FN)`, `F1 = 2PR/(P+R)`, `IoU = TP/(TP+FP+FN)`. Handle zero division (define as 0, document it).
- **Do not use accuracy as a main metric** — with ~2–5% crack pixels, predicting "no crack" everywhere gives ~97% accuracy. Compute it once anyway to demonstrate this point in the report.
- **Tolerance-based metrics (standard in crack literature):** hand-labeled crack masks are imprecise by 1–2 px. Implement:
  - Tolerant precision: a predicted crack pixel is correct if a GT crack pixel lies within distance t (t = 2) → compute by dilating GT with a (2t+1)×(2t+1) max filter (implement max filter with sliding windows).
  - Tolerant recall: a GT pixel is found if a predicted pixel lies within t → dilate the prediction.
  - Report both strict and tolerant metrics.
- **Processing time** per image per method (mean over dataset).

---

## 8. Experiments (guide requires at least one comparison — we do several)

All driven by `scripts/run_experiments.py`, each writes `results/tables/expX_*.csv` and figures to `results/figures/`.

| ID | Comparison | What varies | Expected discussion |
|----|-----------|-------------|---------------------|
| A (main) | Two different algorithms | M1 Sobel vs M2 LoG vs M3 background subtraction vs M4 Butterworth HPF | Why derivative-based methods (esp. Sobel) underperform on thin dark valleys; why M3 handles illumination; what high-pass keeps that isn't crack (texture) |
| B | Preprocessing | With vs without histogram equalization; median vs Gaussian denoising | Equalization boosts texture noise too; median preserves thin edges better than Gaussian |
| C | Same algorithm, different settings | LoG σ ∈ {1,1.5,2,3}; Butterworth D0 ∈ {10,20,40,80}, n ∈ {1,2,4}; ideal vs Butterworth vs Gaussian HPF; median background k ∈ {11,21,31} | Scale/width matching; ringing of ideal filter |
| D | Post-processing | 4- vs 8-connectivity; min_area ∈ {0,20,50,100}; elongation filter on/off; Otsu vs percentile threshold | Precision/recall trade-off curves |
| E | Different data | CFD vs our own photos (qualitative) | Generalization: walls/plaster/paint vs asphalt |

Figures to generate:
- Stage-by-stage panel for 2–3 representative images (gray → equalized → denoised → response → raw mask → final mask → overlay).
- Side-by-side method comparison on the same images, with GT.
- Bar chart of F1/IoU per method (strict and tolerant).
- Precision–recall points or curve while varying threshold/min_area.
- Histogram of a response map with the Otsu threshold marked.
- Fourier log-spectrum + filter H(u,v) image + filtered result.
- Timing bar chart.

---

## 9. Failure cases (required in report — must be shown with real examples)

`results/failure_cases/` should contain worst-performing images per method (lowest F1) with a short note each. Expected categories:
- Shadows and dark stains/oil spots → false positives (dark like cracks). Proposed fix: shape filter, larger background window, color/saturation cue.
- Joints between tiles/blocks, painted lines, straight edges → false positives (long, thin, dark). Proposed fix: straightness test, known-pattern removal, frequency notch filtering of periodic patterns.
- Rough/grainy textures → many small blobs. Fix: stronger median, higher min_area.
- Hairline cracks (1 px) and low-contrast cracks → missed. Fix: smaller σ, multi-scale LoG, local thresholds.
- Uneven illumination → global threshold fails. Fix: M3 or homomorphic filtering (future work).
- Assumptions to state: cracks are darker than surroundings, thin and elongated, image is roughly fronto-parallel, reasonable focus.

---

## 10. Testing

- Every from-scratch function gets a test comparing to an OpenCV/NumPy reference or a hand-computed example (allow small float tolerances; for median/Otsu, allow ±1 differences due to tie/border handling and document it).
- `pytest -q` must pass before any commit.
- These tests double as **evidence in the lab interview** that our implementations are correct.

---

## 11. Coding conventions

- Images: grayscale as `float64` in [0,255] inside algorithms; convert to `uint8` only for histograms/Otsu and saving. Masks are `bool`.
- Function names in English, `snake_case`; type hints; docstrings with equations.
- No global state; everything configurable via `config.py` (a `@dataclass Config`).
- Use `matplotlib` for all display; no GUI frameworks. `run_single.py` should open a matplotlib window (or save a PNG with `--save`) showing all stages for any image path passed on the command line.
- Small commits with clear messages. Do not commit the dataset or large outputs (add to `.gitignore`).

### Commands that must work (document in README)
```
python scripts/run_single.py --image data/own/wall1.jpg --method m3
python scripts/evaluate.py --method all
python scripts/run_experiments.py
python scripts/run_own_photos.py
pytest -q
```

---

## 12. Report support (`report/outline.md`)

The required report sections (from the course guide), in this order:
1. Introduction  2. Problem Statement  3. Objectives  4. Literature Review  5. Theoretical Background  6. Methodology  7. Dataset  8. Implementation  9. Experimental Results  10. Evaluation  11. Discussion  12. Limitations  13. Conclusion  14. Future Work  15. References

The theoretical part must also cover (guide requirements): problem definition, importance, theoretical basis, core math equations, algorithm explanation, implementation steps, assumptions, failure cases with causes and proposed solutions; plus why each metric was chosen and what it means.

When asked to help with the report, the agent should:
- Pull numbers only from `results/tables/*.csv`.
- Reference figures from `results/figures/`.
- Put equations from the docstrings into the Theoretical Background.
- Literature review candidates (verify each before citing): Gonzalez & Woods *Digital Image Processing* (course textbook); Otsu 1979 (threshold method); Marr & Hildreth 1980 (LoG); Shi et al. 2016 "Automatic Road Crack Detection Using Random Structured Forests" (CrackForest dataset paper); a survey on image-based crack detection. Do not fabricate citations — if unsure, leave `TODO: verify citation`.

Grading weights (to prioritize effort): theory & math 20%, design & implementation 40% (oral lab interview), evaluation & comparison 10%, report 10%, presentation & discussion 20%.

---

## 13. Suggested plan (2 people, ~3.5 weeks)

Split so both people own algorithms they can defend, and both review each other's code.

**Week 1 — Foundations**
- Person A: repo setup, `io_utils` (CFD loader — inspect .mat first), `color`, `histogram` (hist, equalization, Otsu) + tests, dataset statistics.
- Person B: `spatial` (convolve2d, Gaussian, median, Sobel, Laplacian, LoG) + tests vs OpenCV.

**Week 2 — Methods & evaluation**
- Person A: `connectivity` (labeling, stats, filtering) + tests; `metrics` (strict + tolerant) + tests.
- Person B: `frequency` (naive DFT check, HP filters, apply filter, spectrum) + tests; `methods.detect_cracks` with M1–M4.
- Together: `run_single.py`, `evaluate.py`, first full results table.

**Week 3 — Experiments & analysis**
- Run experiments A–E, tune parameters on a small subset (document that tuning used a subset, report on the rest or note the limitation), generate all figures, collect failure cases, take and process own photos.

**Week 4 — Report & presentation**
- Write report following the outline, build slides (problem, idea, methodology, algorithm, results, comparison, interpretation), rehearse explaining every function and every equation. Each person should be able to explain the other's modules too.

---

## 14. How the agent should work

- Work module by module in the order of the plan; after each module, run its tests and show results.
- Before implementing something not described here, propose it briefly and wait for approval.
- If a design choice affects results (e.g. threshold strategy, sign conventions), explain the choice in a comment and in `report/notes/`.
- Keep explanations short and in plain language — the team needs to understand and defend the code, not just have it.

## 15. Phase documentation

- After completing each implementation phase, add a Markdown report in `docs/phase-N.md`.
- The report must describe what was implemented, configuration or design decisions, commands run, real dataset or experiment results, and test results if tests exist.
- Never invent test or experiment results. Use `TODO: run ...` for anything that has not been executed.
- Update `IMPLEMENTATION_PLAN.md` to mark the phase complete and link to its documentation report.
- Commit and push the phase documentation after the implementation.
