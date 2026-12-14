"""Convert one NIfTI mask to the submission mask format (`.npz.gz`), or read such a file back.

Usage:
    python nifti_to_npz.py mask.nii.gz labelsTs/A_MRI.npz.gz

The output is a gzip-compressed `.npz` with `values` (uint8, alternating 0/1), `lengths`
(uint32) and `shape` (int32): run-length encoding of the C-order flattened volume.
"""

import argparse
import gzip
import io
from collections.abc import Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
import numpy.typing as npt

GZIP_LEVEL = 6


def load_nifti_mask(path: Path) -> npt.NDArray[np.uint8]:
    """
    Load a NIfTI mask as a binary volume (any value > 0 is tumour).

    Args:
        path (Path): NIfTI file.
    Returns:
        npt.NDArray[np.uint8]: 0/1 volume, same orientation as stored.
    """
    return (np.asanyarray(nib.Nifti1Image.load(str(path)).dataobj) > 0).astype(np.uint8)


def write_rle(mask: npt.NDArray[np.uint8], path: Path) -> None:
    """
    Write a binary volume as `.npz.gz`.

    Args:
        mask (npt.NDArray[np.uint8]): 0/1 volume.
        path (Path): output file (parent folders are created).
    Returns:
        None
    """
    flat = mask.reshape(-1)
    bounds = np.concatenate(([0], np.flatnonzero(np.diff(flat)) + 1, [flat.size]))
    buffer = io.BytesIO()
    np.savez(
        buffer,
        values=flat[bounds[:-1]].astype(np.uint8),
        lengths=np.diff(bounds).astype(np.uint32),
        shape=np.asarray(mask.shape, dtype=np.int32),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=GZIP_LEVEL) as handle:
        handle.write(buffer.getvalue())


def read_rle(source: Path | io.BufferedIOBase) -> npt.NDArray[np.uint8]:
    """
    Read a `.npz.gz` mask back to a binary volume.

    Args:
        source (Path | io.BufferedIOBase): file path or open binary file.
    Returns:
        npt.NDArray[np.uint8]: 0/1 volume.
    """
    with gzip.open(source, "rb") as handle:
        payload = handle.read()
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        shape = tuple(int(size) for size in archive["shape"].tolist())
        return np.repeat(archive["values"], archive["lengths"].astype(np.int64)).reshape(shape)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Convert a NIfTI mask to `.npz.gz`.

    Args:
        argv (Sequence[str] | None): command-line arguments, None for sys.argv.
    Returns:
        int: exit code (0 on success).
    """
    parser = argparse.ArgumentParser(description="Convert a NIfTI mask to .npz.gz")
    parser.add_argument("nifti", type=Path, help="input mask (.nii or .nii.gz)")
    parser.add_argument("output", type=Path, help="output file, e.g. labelsTs/A_MRI.npz.gz")
    args = parser.parse_args(argv)
    mask = load_nifti_mask(args.nifti)
    write_rle(mask, args.output)
    print(f"{args.output}: shape {mask.shape}, {int(mask.sum())} tumour voxels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
