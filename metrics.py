"""Challenge metrics, to use on your own validation split.

- Classification: AUROC over all cases.
- Segmentation: Dice per case, averaged over the positive cases only (reference mask not empty).
  Negative cases do not enter the Dice; for them you still submit an empty mask.
- Aggregated score: mean of AUROC and Dice.

Usage in your code:
    from metrics import aggregated_score, auroc, mean_dice

Usage to see the numbers on a synthetic example:
    python metrics.py --demo
"""

import argparse
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from sklearn.metrics import roc_auc_score

DEMO_SHAPE = (16, 16, 16)
DEMO_CASES = 6
DEMO_SHIFT = 2


def dice(prediction: npt.NDArray[np.generic], reference: npt.NDArray[np.generic]) -> float:
    """
    Compute the Dice overlap of two binary masks (any value > 0 is tumour).

    Args:
        prediction (npt.NDArray[np.generic]): predicted mask.
        reference (npt.NDArray[np.generic]): reference mask, same shape, not empty.
    Returns:
        float: 2 x |P and R| / (|P| + |R|), in [0, 1].
    Raises:
        ValueError: if the shapes differ or the reference is empty.
    """
    if prediction.shape != reference.shape:
        raise ValueError(f"mask shape {prediction.shape}, expected {reference.shape}")
    if not reference.any():
        raise ValueError("Dice is only defined on positive cases (non-empty reference)")
    overlap = int(np.logical_and(prediction != 0, reference != 0).sum())
    return 2.0 * overlap / (int((prediction != 0).sum()) + int((reference != 0).sum()))


def mean_dice(
    predictions: Sequence[npt.NDArray[np.generic]], references: Sequence[npt.NDArray[np.generic]]
) -> float:
    """
    Average the Dice over the positive cases; negative cases are skipped.

    Args:
        predictions (Sequence[npt.NDArray[np.generic]]): predicted masks, one per case.
        references (Sequence[npt.NDArray[np.generic]]): reference masks, same order.
    Returns:
        float: mean Dice of the positive cases.
    Raises:
        ValueError: if there is no positive case.
    """
    scores = [dice(p, r) for p, r in zip(predictions, references, strict=True) if r.any()]
    if not scores:
        raise ValueError("no positive case: Dice is undefined")
    return float(np.mean(scores))


def auroc(is_malignant: Sequence[int], probabilities: Sequence[float]) -> float:
    """
    Compute the area under the ROC curve over all cases.

    Args:
        is_malignant (Sequence[int]): reference class per case (1 = malignant, 0 = not).
        probabilities (Sequence[float]): predicted probability of malignancy per case.
    Returns:
        float: AUROC in [0, 1].
    Raises:
        ValueError: if only one class is present.
    """
    if len(set(is_malignant)) < 2:
        raise ValueError("AUROC needs positive and negative cases")
    return float(roc_auc_score(is_malignant, probabilities))


def aggregated_score(auroc_score: float, dice_score: float) -> float:
    """
    Combine classification and segmentation into the aggregated score.

    Args:
        auroc_score (float): AUROC.
        dice_score (float): mean Dice of the positive cases.
    Returns:
        float: mean of the two.
    """
    return (auroc_score + dice_score) / 2.0


def run_demo() -> None:
    """
    Print the metrics of a synthetic validation split with imperfect predictions.

    Returns:
        None
    """
    rng = np.random.default_rng(0)
    references, predictions, classes = [], [], []
    for index in range(DEMO_CASES):
        reference = np.zeros(DEMO_SHAPE, dtype=np.uint8)
        is_positive = index % 2 == 0
        if is_positive:
            reference[4:10, 4:10, 4:10] = 1
        references.append(reference)
        predictions.append(np.roll(reference, DEMO_SHIFT, axis=0))
        classes.append(int(is_positive))
    probabilities = [float(np.clip(c * 0.4 + rng.uniform(0, 0.7), 0, 1)) for c in classes]
    auroc_score = auroc(classes, probabilities)
    dice_score = mean_dice(predictions, references)
    print(f"AUROC (all {DEMO_CASES} cases): {auroc_score:.4f}")
    print(f"Dice (positive cases only): {dice_score:.4f}")
    print(f"Aggregated score: {aggregated_score(auroc_score, dice_score):.4f}")


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the demo.

    Args:
        argv (Optional[Sequence[str]]): command-line arguments, None for sys.argv.
    Returns:
        int: exit code (0 on success).
    """
    parser = argparse.ArgumentParser(description="Challenge metrics")
    parser.add_argument("--demo", action="store_true", help="print metrics on a synthetic example")
    args = parser.parse_args(argv)
    if not args.demo:
        parser.print_help()
        return 0
    run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
