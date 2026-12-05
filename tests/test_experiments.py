from pathlib import Path

import numpy as np

from config import Config
from scripts import run_experiments


def test_experiment_runner_writes_all_groups_with_mixed_parameters(
    tmp_path, monkeypatch
):
    images = tmp_path / "images"
    ground_truth = tmp_path / "ground_truth"
    own_photos = tmp_path / "own"
    own_photos.mkdir()
    (own_photos / "team.jpg").write_bytes(b"mock")
    image_path = Path("sample.jpg")
    truth_path = Path("sample.mat")
    rgb = np.full((16, 20, 3), 100, dtype=np.uint8)
    timings = {"grayscale": 0.01}

    def fake_evaluate(method, _cfg):
        return [], {
            "method": method,
            "image_count": 1,
            "precision_mean": 0.5,
            "recall_mean": 0.4,
            "f1_mean": 4 / 9,
            "iou_mean": 0.25,
            "accuracy_mean": 0.8,
            "tolerant_precision_mean": 0.6,
            "tolerant_recall_mean": 0.5,
            "tolerant_f1_mean": 6 / 11,
            "tolerant_iou_mean": 1 / 3,
            "processing_seconds_mean": 0.01,
        }

    monkeypatch.setattr(
        run_experiments,
        "iter_cfd_pairs",
        lambda *_args: [(image_path, truth_path)],
    )
    monkeypatch.setattr(run_experiments, "evaluate_method", fake_evaluate)
    monkeypatch.setattr(run_experiments, "load_rgb", lambda _path: rgb)
    monkeypatch.setattr(
        run_experiments,
        "load_cfd_ground_truth",
        lambda _path: np.zeros((16, 20), dtype=bool),
    )
    monkeypatch.setattr(
        run_experiments,
        "detect_cracks",
        lambda *_args, **_kwargs: {
            "gray": np.full((16, 20), 100.0),
            "equalized": np.full((16, 20), 100.0),
            "denoised": np.full((16, 20), 100.0),
            "response": np.zeros((16, 20), dtype=np.float64),
            "threshold": 0,
            "raw_mask": np.zeros((16, 20), dtype=bool),
            "mask": np.zeros((16, 20), dtype=bool),
            "overlay": rgb,
            "crack_percent": 0.0,
            "timings": timings,
        },
    )
    monkeypatch.setattr(run_experiments, "save_rgb", lambda *_args: None)
    cfg = Config(
        cfd_images=images,
        cfd_ground_truth=ground_truth,
        own_photos=own_photos,
        results_tables=tmp_path / "tables",
        results_figures=tmp_path / "figures",
    )

    results = run_experiments.run_experiments(cfg)

    assert {key: len(rows) for key, rows in results.items()} == {
        "A": 4,
        "B": 4,
        "C": 22,
        "D": 32,
        "E": 4,
    }
    assert (cfg.results_tables / "expC_summary.csv").is_file()
    assert (cfg.results_tables / "expE_qualitative.csv").is_file()
    assert (cfg.results_figures / "frequency_spectrum.png").is_file()
    assert (cfg.results_figures / "stages_sample.png").is_file()
    assert (cfg.results_figures / "method_comparison_sample.png").is_file()
