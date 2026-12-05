# Phase 7: Own photos and generalization

**Status:** Runner implemented; qualitative execution is blocked pending photos.

## What was implemented

- Added `scripts/run_own_photos.py` to process common RGB image formats from
  `data/own/` using one selected method or all four methods.
- The script uses the Phase 4 resizing and detector pipeline and saves red
  overlays under `Config.results_own_photos`.
- Missing inputs and invalid method selections raise explicit errors rather
  than producing success-shaped empty outputs.

## Commands and results

- `python -m pytest -q` — **68 passed**, including a mocked own-photo runner
  test.
- `python scripts/run_own_photos.py --help` — passed.
- `python scripts/run_own_photos.py` — blocked because `data/own/` contains no
  photo files (only its README).
- No actual overlays or qualitative observations were created; the team must
  add its photos before this phase's exit criteria can be met.
