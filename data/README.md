# Dataset data

The CrackForest Dataset (CFD) and personal phone photos should be placed under this directory. Dataset files are not committed to Git.

- `raw/CFD/`: Download the CrackForest Dataset from https://github.com/cuilimeng/CrackForest-dataset
- `own/`: 10–15 own phone photos of real cracked walls, plaster, or concrete

The CFD ground-truth `.mat` loader will inspect the actual nested structure before converting the crack mask to booleans.

## Dataset details

- Source: CrackForest Dataset, `https://github.com/cuilimeng/CrackForest-dataset`
- Type: 118 urban-road RGB photographs with pixel-level crack annotations
- Resolution: 480 x 320 pixels
- Crack mask: CFD segmentation values 1 = background, 2 = crack
- Class imbalance: 1.6159% crack pixels across the dataset (292,885 crack pixels out of 18,124,800)
- Preprocessing: RGB conversion, optional per-image resizing for own photos to a longest side of 640 pixels
- Characteristics: urban asphalt, shadows, stains, oil spots, rough texture, joints, and uneven lighting

## License and citation

The dataset source license and publication details must be verified before final reporting. The dataset repository is a candidate source and a formal citation should be recorded in `report/outline.md` without fabrication.
