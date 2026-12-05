# Dataset data

The CrackForest Dataset (CFD) and personal phone photos should be placed under this directory. Dataset files are not committed to Git.

- `raw/CFD/`: Download the CrackForest Dataset from https://github.com/cuilimeng/CrackForest-dataset
- `own/`: 10–15 own phone photos of real cracked walls, plaster, or concrete

The CFD ground-truth `.mat` loader will inspect the actual nested structure before converting the crack mask to booleans.
