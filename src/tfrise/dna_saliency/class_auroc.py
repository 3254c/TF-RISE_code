"""Exact class-vs-Non-cCRE AUROC; one score sort for all five distance masks.

Class codes 1..8 are the mutually exclusive SCREEN v4 classes.  Code zero is
Non-cCRE.  Every subtype uses only the same Non-cCRE negatives; other cCRE
classes are excluded, rather than relabelled as negatives.
"""

import numpy as np

from .scoring import LENGTH, TSS_BASE_INDEX, DISTANCE_BANDS

CLASSES = ("PLS", "pELS", "dELS", "CA-H3K4me3", "CA-CTCF", "CA-TF", "CA", "TF")


def sorted_class_auroc(values, codes):
    counts = np.bincount(codes, minlength=9)
    negative = int(counts[0])
    sums = np.zeros(9, dtype=np.float64)
    if len(values):
        starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
        ends = np.r_[starts[1:], len(values)]
        backgrounds = np.add.reduceat((codes == 0).astype(np.int64), starts)
        lower = np.cumsum(backgrounds, dtype=np.int64) - backgrounds
        twice_wins = np.repeat(2 * lower + backgrounds, ends - starts)
        # Each addend is an integer and all sums are below 2**41 at full DNA
        # length, so bincount's float64 accumulation remains exactly integral.
        sums = np.bincount(codes, weights=twice_wins, minlength=9)
    result = {}
    for name, positive, numerator in [("all_cCRE", int(counts[1:].sum()), float(sums[1:].sum()))] + [
        (name, int(counts[k]), float(sums[k])) for k, name in enumerate(CLASSES, 1)
    ]:
        result[name] = dict(
            auroc=(numerator / (2 * positive * negative) if positive and negative else None),
            positive=positive,
            negative=negative,
            reason=None if positive and negative else "single_class_or_empty",
        )
    return result


def evaluate_classes(scores, codes, valid):
    scores, codes, valid = np.asarray(scores), np.asarray(codes), np.asarray(valid)
    if (
        scores.shape != (LENGTH,)
        or codes.shape != scores.shape
        or valid.shape != scores.shape
        or valid.dtype != np.bool_
        or codes.dtype.kind not in "iu"
        or np.any(codes > 8)
        or np.any(codes < 0)
    ):
        raise ValueError("Expected complete DNA axis, boolean validity and SCREEN class codes 0..8")
    positions = np.flatnonzero(valid)
    values = scores[positions]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite score at valid DNA positions")
    order = np.argsort(values, kind="stable")
    values, positions = values[order], positions[order]
    ordered_codes = codes[positions]
    distance = np.abs(positions - TSS_BASE_INDEX)
    result = {"full": sorted_class_auroc(values, ordered_codes)}
    for name, low, high in DISTANCE_BANDS[1:]:
        selected = (distance >= low) & (distance < high)
        result[name] = sorted_class_auroc(values[selected], ordered_codes[selected])
    return result
