from pathlib import Path

import numpy as np

from config import Config
from scripts import run_own_photos


def test_own_photo_runner_avoids_same_stem_output_overwrites(tmp_path, monkeypatch):
    own_photos = tmp_path / "own"
    own_photos.mkdir()
    (own_photos / "wall.png").write_bytes(b"mock")
    (own_photos / "wall.jpg").write_bytes(b"mock")
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    saved = []
    monkeypatch.setattr(run_own_photos, "load_rgb", lambda _path: rgb)
    monkeypatch.setattr(
        run_own_photos,
        "detect_cracks",
        lambda *_args, **_kwargs: {
            "overlay": rgb,
            "crack_percent": 12.5,
        },
    )
    monkeypatch.setattr(
        run_own_photos,
        "save_rgb",
        lambda path, _image: saved.append(Path(path)),
    )
    cfg = Config(own_photos=own_photos, results_own_photos=tmp_path / "output")

    rows = run_own_photos.process_own_photos(cfg, methods=("m3",))

    assert [row["image"] for row in rows] == ["wall.jpg", "wall.png"]
    assert all(row["crack_percent"] == 12.5 for row in rows)
    assert saved == [
        cfg.results_own_photos / "wall_jpg_m3_overlay.png",
        cfg.results_own_photos / "wall_png_m3_overlay.png",
    ]
