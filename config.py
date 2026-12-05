from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """All configurable parameters used by the crack-detection project."""

    seed: int = 42
    gaussian_size: int = 5
    gaussian_sigma: float = 1.0
    median_size: int = 5
    denoise_method: str = "median"
    equalize_before_processing: bool = True
    threshold_method: str = "otsu"
    apply_component_filter: bool = True
    log_kernel_size: int = 7
    selected_log_sigma: float = 1.0
    background_size: int = 21
    butterworth_d0: float = 20.0
    butterworth_order: int = 2
    frequency_filter_type: str = "butterworth"
    log_sigmas: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
    median_background_sizes: tuple[int, ...] = (11, 21, 31)
    butterworth_d0_values: tuple[int, ...] = (10, 20, 40, 80)
    butterworth_orders: tuple[int, ...] = (1, 2, 4)
    connectivity: int = 8
    min_component_area: int = 20
    min_elongation: float = 2.0
    big_component_area: int = 100
    tolerance: int = 2
    percentile_threshold: float = 95.0
    max_own_photo_side: int = 640
    project_root: Path = Path(__file__).resolve().parent
    cfd_root: Path = project_root / "data" / "raw" / "CFD"
    cfd_images: Path = cfd_root / "image"
    cfd_ground_truth: Path = cfd_root / "groundTruth"
    own_photos: Path = project_root / "data" / "own"
    results_tables: Path = project_root / "results" / "tables"
    results_figures: Path = project_root / "results" / "figures"
    results_own_photos: Path = project_root / "results" / "own_photos"
