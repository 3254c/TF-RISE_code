"""Exact tied-rank DNA AUROC for all five masks with one score sort.

Filtering a sorted full-window sequence leaves each distance band sorted.  We
recompute tie groups and ranks within every band, without sorting again or
approximating scores.  Signed scores, zeros and every valid position are kept.
"""

from __future__ import annotations

import numpy as np


LENGTH = 1_048_576
TSS_BASE_INDEX = 524_287
DISTANCE_BANDS = (
    ("full", 0, 524_289),
    ("0-1kb", 0, 1000),
    ("1-10kb", 1000, 10_000),
    ("10-100kb", 10_000, 100_000),
    ("100kb-input_edge", 100_000, 524_289),
)


def _sorted_auroc(values, targets):
    """Mann–Whitney rank sum on ascending values, with exact half ranks.

    The doubled positive-rank sum is accumulated as int64.  At the fixed
    1,048,576-position input length its maximum is below 2**41, so integer
    arithmetic and the subsequent float64 half rank are both exact.
    """
    positive = int(targets.sum())
    negative = int(len(targets) - positive)
    if not positive or not negative:
        return dict(auroc=None, positive=positive, negative=negative, reason="single_class_or_empty")
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    positives_per_tie = np.add.reduceat(targets.astype(np.int64), starts)
    twice_rank_sum = int(np.dot(starts + ends + 1, positives_per_tie))
    rank_sum = twice_rank_sum / 2.0
    result = (rank_sum - positive * (positive + 1) / 2) / (positive * negative)
    return dict(auroc=float(result), positive=positive, negative=negative, reason=None)


def evaluate_maps(scores, ccre, valid):
    """Return AUROC and class counts for the full sequence and four distance bands.

    ``scores``, boolean ``ccre`` and boolean ``valid`` have the complete DNA
    input axis.  Nonfinite scores are permitted only outside ``valid``.  No
    input is modified, and a single-class or empty band remains undefined.
    """
    scores, ccre, valid = np.asarray(scores), np.asarray(ccre), np.asarray(valid)
    if (
        scores.shape != (LENGTH,)
        or ccre.shape != scores.shape
        or valid.shape != scores.shape
        or ccre.dtype != np.bool_
        or valid.dtype != np.bool_
        or scores.dtype.kind not in "fiu"
    ):
        raise ValueError("Expected real scores and boolean labels/valid on the full DNA axis")
    positions = np.flatnonzero(valid)
    values = scores[positions]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scores at evaluable positions")
    order = np.argsort(values, kind="stable")
    values = values[order]
    positions = positions[order]
    targets = ccre[positions]
    distance = np.abs(positions - TSS_BASE_INDEX)
    result = {"full": _sorted_auroc(values, targets)}
    for name, low, high in DISTANCE_BANDS[1:]:
        selected = (distance >= low) & (distance < high)
        result[name] = _sorted_auroc(values[selected], targets[selected])
    return result
