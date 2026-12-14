"""Minimal data loading example: read one NIfTI image and, optionally, one `.npz.gz` mask.

Usage:
    python load_data.py image.nii.gz
    python load_data.py image.nii.gz --mask labelsTs/A_MRI.npz.gz

Voxels are used exactly as stored (no reorientation, no resampling). The submission mask must
have the same shape as the image.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import nibabel as nib
from nifti_to_npz import read_rle


def main(argv: Sequence[str] | None = None) -> int:
    """
    Print the shape, spacing and intensity range of an image, and check an optional mask.

    Args:
        argv (Sequence[str] | None): command-line arguments, None for sys.argv.
    Returns:
        int: exit code (0 on success, 1 when mask and image shapes differ).
    """
    parser = argparse.ArgumentParser(description="Load a NIfTI image and an optional mask")
    parser.add_argument("image", type=Path, help="image (.nii.gz)")
    parser.add_argument("--mask", type=Path, help="mask (.npz.gz)")
    args = parser.parse_args(argv)
    nifti = nib.Nifti1Image.load(str(args.image))
    volume = nifti.get_fdata()
    print(f"image: shape {volume.shape}, spacing {nifti.header.get_zooms()[:3]}")
    print(f"intensity: min {volume.min():.1f}, max {volume.max():.1f}")
    if args.mask is None:
        return 0
    mask = read_rle(args.mask)
    print(f"mask: shape {mask.shape}, {int(mask.sum())} tumour voxels")
    if mask.shape != volume.shape:
        print("ERROR: mask shape differs from image shape")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
