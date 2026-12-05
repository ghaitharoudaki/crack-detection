# Crack Detection on Building Surfaces

This project implements an automatic classical-image-processing crack detector for concrete, walls, and road surfaces. It produces a binary crack mask, an RGB overlay, and the cracked-area percentage.

The core algorithms are implemented from scratch with NumPy. The project does not use deep learning or scikit-image. See [AGENTS.md](AGENTS.md) for the complete requirements and [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the implementation phases.

## Setup

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Planned commands

```bash
python scripts/dataset_stats.py
python scripts/run_single.py --image data/own/wall1.jpg --method m3
python scripts/evaluate.py --method all
python scripts/run_experiments.py
python scripts/run_own_photos.py
pytest -q
```

## Repository layout

Implementation modules live in `src/`, runnable workflows in `scripts/`, tests in `tests/`, generated tables and figures in `results/`, and report material in `report/`. Dataset files are kept outside version control.
