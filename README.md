# PINKCC Challenge: starter kit

Small Python scripts to prepare and check a submission. MRI cases only.

## Install

Install [uv](https://docs.astral.sh/uv/) once (it manages Python and the dependencies for you):

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then run every script below from this folder with `uv run`. The first run creates the environment and installs the dependencies automatically.

Without uv: `pip install -r requirements.txt`, then replace `uv run` by `python`.

## 1. Convert a NIfTI mask to `.npz.gz`

`.npz.gz` is a run-length encoded mask: instead of storing every voxel, it stores the lengths of the runs of 0 and 1 (arrays `values`, `lengths`, `shape`), then gzip-compresses them. A mask is mostly background, so files are tiny compared with NIfTI, which keeps `submission.zip` small to upload.

```bash
uv run nifti_to_npz.py mask.nii.gz labelsTs/A_MRI.npz.gz
```

Any value > 0 is tumour. For a negative case, convert an all-zero mask. NIfTI masks are not accepted in the submission.

## 2. Load an image (and a mask)

```bash
uv run load_data.py image.nii.gz --mask labelsTs/A_MRI.npz.gz
```

Voxels are read as stored (no reorientation, no resampling). The mask shape must equal the image shape.

## 3. Check your submission before uploading

```bash
uv run check_submission.py --zip submission.zip --phase preliminary    # 50 cases
uv run check_submission.py --zip submission.zip --phase final          # 150 cases
```

Checks the zip (valid, `classification.csv`, exactly 50 or 150 `labelsTs/<filename_stem>.npz.gz`, no NIfTI, readable RLE masks). Exit code 1 and the reasons if rejected.

## 4. Metrics

```bash
uv run metrics.py --demo
```

`metrics.py` holds the official definitions, to import on your own validation split (`from metrics import auroc, mean_dice, aggregated_score`):

- AUROC: classification, all cases.
- Dice: segmentation, mean over positive cases only.
- Aggregated score: mean of AUROC and Dice.

## Submission layout

```
submission.zip
├── classification.csv      (filename_stem,malignant)
└── labelsTs/
    └── <filename_stem>.npz.gz
```
