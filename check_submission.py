"""Check that a submission zip is well formed before uploading it. No labels needed.

Usage:
    python check_submission.py --zip submission.zip --phase preliminary
    python check_submission.py --zip submission.zip --phase final

Phases: preliminary = 50 cases, final = 150 cases.
Exit code 0 = accepted, 1 = rejected (the reasons are printed).
"""

import argparse
import csv
import gzip
import io
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np

PHASE_CASES = {"preliminary": 50, "final": 150}
CLASSIFICATION_CSV = "classification.csv"
LABELS_DIR = "labelsTs"
CSV_COLUMNS = ["filename_stem", "malignant"]
MASK_SUFFIX = ".npz.gz"
NIFTI_SUFFIXES = (".nii", ".nii.gz")
MODALITY_SUFFIX = "_MRI"
MASK_DIMENSIONS = 3
MAX_ERRORS_SHOWN = 5


def layout_errors(names: list[str], expected_cases: int) -> list[str]:
    """
    Check the file names of the zip against the submission layout.

    Args:
        names (list[str]): file paths inside the zip.
        expected_cases (int): number of cases the submission must cover.
    Returns:
        list[str]: errors.
    """
    masks = [name for name in names if name.startswith(f"{LABELS_DIR}/")]
    errors = []
    if CLASSIFICATION_CSV not in names:
        errors.append(f"{CLASSIFICATION_CSV} missing at the root of the zip")
    if any(name.endswith(NIFTI_SUFFIXES) for name in names):
        errors.append("NIfTI masks are not accepted, use labelsTs/*.npz.gz")
    if len(masks) != expected_cases:
        errors.append(f"{len(masks)} files in {LABELS_DIR}/, expected {expected_cases}")
    if any(not name.endswith(MASK_SUFFIX) for name in masks):
        errors.append(f"{LABELS_DIR}/ files must all be named <filename_stem>{MASK_SUFFIX}")
    stray = sorted(set(names) - set(masks) - {CLASSIFICATION_CSV})
    if stray:
        errors.append(f"unexpected files at the root: {stray[:MAX_ERRORS_SHOWN]}")
    return errors


def csv_errors(csv_text: str, expected_cases: int) -> tuple[list[str], list[str]]:
    """
    Check classification.csv and return its stems.

    Args:
        csv_text (str): file content.
        expected_cases (int): number of rows required.
    Returns:
        tuple[list[str], list[str]]: errors, and the stems found.
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames != CSV_COLUMNS:
        return [f"{CLASSIFICATION_CSV} columns must be {CSV_COLUMNS}"], []
    rows = list(reader)
    stems = [row[CSV_COLUMNS[0]] for row in rows]
    errors = []
    if len(rows) != expected_cases or len(set(stems)) != len(stems):
        errors.append(f"{CLASSIFICATION_CSV} needs {expected_cases} unique rows, got {len(rows)}")
    if any(not stem.endswith(MODALITY_SUFFIX) for stem in stems):
        errors.append(f"every filename_stem must end with {MODALITY_SUFFIX}")
    if any(not _is_probability(row[CSV_COLUMNS[1]]) for row in rows):
        errors.append("every malignant value must be a number between 0 and 1")
    return errors, stems


def _is_probability(text: str) -> bool:
    """
    Tell whether a text is a number between 0 and 1.

    Args:
        text (str): CSV cell.
    Returns:
        bool: True for a valid probability.
    """
    try:
        return 0.0 <= float(text) <= 1.0
    except ValueError:
        return False


def mask_errors(archive: zipfile.ZipFile, name: str) -> tuple[list[str], tuple[int, ...] | None]:
    """
    Check one RLE mask (keys, dtypes, alternating runs, runs cover the volume).

    Args:
        archive (zipfile.ZipFile): open submission zip.
        name (str): mask path inside the zip.
    Returns:
        tuple[list[str], Optional[tuple[int, ...]]]: errors, and the mask shape when readable.
    """
    try:
        with archive.open(name) as handle, gzip.open(handle, "rb") as unzipped:
            payload = unzipped.read()
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            values, lengths = data["values"], data["lengths"]
            shape = tuple(int(size) for size in data["shape"].tolist())
    except (OSError, EOFError, ValueError, KeyError) as error:
        return [f"{name}: unreadable ({error})"], None
    checks = [
        (values.dtype == np.uint8 and lengths.dtype == np.uint32, "dtypes must be uint8 / uint32"),
        (len(shape) == MASK_DIMENSIONS, f"shape must have {MASK_DIMENSIONS} dimensions"),
        (0 < values.size == lengths.size, "values and lengths must be non-empty, same size"),
        (bool(np.all((values == 0) | (values == 1))), "values must be 0 or 1"),
        (not np.any(values[1:] == values[:-1]), "values must alternate"),
        (bool(np.all(lengths > 0)), "lengths must be > 0"),
        (int(lengths.astype(np.uint64).sum()) == int(np.prod(shape)), "runs do not cover shape"),
    ]
    return [f"{name}: {message}" for ok, message in checks if not ok], shape


def check_zip(zip_path: Path, expected_cases: int) -> list[str]:
    """
    Run every check on a submission zip.

    Args:
        zip_path (Path): submission zip.
        expected_cases (int): number of cases the submission must cover.
    Returns:
        list[str]: errors (empty = accepted).
    """
    if not zip_path.is_file() or not zipfile.is_zipfile(zip_path):
        return [f"{zip_path} is not a valid zip file"]
    with zipfile.ZipFile(zip_path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        if archive.testzip() is not None:
            return ["the zip is corrupt"]
        if any(n.startswith("/") or ".." in PurePosixPath(n).parts for n in names):
            return ["the zip contains unsafe paths"]
        errors = layout_errors(names, expected_cases)
        if errors:
            return errors
        errors, csv_stems = csv_errors(
            archive.read(CLASSIFICATION_CSV).decode("utf-8"), expected_cases
        )
        shapes: dict[str, tuple[int, ...]] = {}
        for name in sorted(n for n in names if n.startswith(f"{LABELS_DIR}/")):
            found, shape = mask_errors(archive, name)
            errors += found
            if shape is not None:
                shapes[PurePosixPath(name).name.removesuffix(MASK_SUFFIX)] = shape
    if set(shapes) != set(csv_stems):
        errors.append("stems of classification.csv and labelsTs/ differ")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """
    Check a submission zip and print the result.

    Args:
        argv (Optional[Sequence[str]]): command-line arguments, None for sys.argv.
    Returns:
        int: exit code (0 accepted, 1 rejected).
    """
    parser = argparse.ArgumentParser(description="Check a submission zip before uploading")
    parser.add_argument("--zip", type=Path, required=True, help="submission.zip")
    parser.add_argument("--phase", choices=sorted(PHASE_CASES), required=True)
    args = parser.parse_args(argv)
    errors = check_zip(args.zip, PHASE_CASES[args.phase])
    if errors:
        print("Submission rejected:")
        print("\n".join(f"  - {error}" for error in errors))
        return 1
    print(f"Submission OK: {PHASE_CASES[args.phase]} cases, ready to upload.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
