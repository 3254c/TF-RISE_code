"""Ordered split aggregation, DC25 residuals and validated prediction metrics."""

import math
import numpy as np
from .workflow import SCOPES, require

COMPONENTS = ("base", "base_plus_main", "total")
METRICS = ("ordinary_r2", "pearson", "spearman", "mse", "truth_std")
ATOL, RTOL = 2e-10, 2e-9


def rectangles(split):
    return zip(SCOPES, (split["test_tf"], split["test_tf"], split["train_tf"], split["train_tf"]),
               (split["test_gene"], split["train_gene"], split["test_gene"], split["train_gene"]))


def expected_coverage(inputs):
    result = {scope: np.zeros(inputs.shape, np.uint16) for scope in SCOPES}
    for assignment in range(20):
        for fold in range(5):
            for scope, ti, gi in rectangles(inputs.split(assignment, fold)):
                result[scope][np.ix_(ti, gi)] += 1
    require(all(np.all(value > 0) for value in result.values()), "Incomplete split coverage")
    require(np.all(result[SCOPES[0]] == 4), "Unknown/unknown coverage must equal four")
    return result


def assemble_condition(inputs, paths, condition):
    """Add b+a in float32, then aggregate splits in order using float64."""
    expected = expected_coverage(inputs)
    sums = {scope: {key: np.zeros(inputs.shape, np.float64) for key in COMPONENTS} for scope in SCOPES}
    counts = {scope: np.zeros(inputs.shape, np.uint16) for scope in SCOPES}
    for assignment in range(20):
        for fold in range(5):
            with np.load(paths[assignment, fold, condition], allow_pickle=False) as saved:
                for scope, ti, gi in rectangles(inputs.split(assignment, fold)):
                    b, a = saved[scope + "__b"], saved[scope + "__a"]
                    index = np.ix_(ti, gi)
                    sums[scope]["base"][index] += b[None, :]
                    sums[scope]["base_plus_main"][index] += b[None, :] + a[:, None]
                    sums[scope]["total"][index] += saved[scope + "__total"]
                    counts[scope][index] += 1
    result = {}
    for scope in SCOPES:
        require(np.array_equal(counts[scope], expected[scope]), "Assembled coverage differs")
        result[scope] = {key: (value / counts[scope]).astype(np.float32)
                         for key, value in sums[scope].items()}
        result[scope]["coverage"] = counts[scope]
    return result


def blocks(inputs):
    result, coverage = [], np.zeros(inputs.shape, np.uint8)
    require(set(np.unique(inputs.tf_groups)) == set(range(5)), "Expected five GraphPart TF groups")
    for group in range(5):
        ti = np.flatnonzero(inputs.tf_groups == group)
        for fold in range(5):
            gi = inputs.split(0, fold)["test_gene"]
            index = np.ix_(ti, gi)
            coverage[index] += 1
            result.append(index)
    require(np.all(coverage == 1), "The 25 blocks do not partition every pair")
    return result


def double_center(values):
    values = np.asarray(values, np.float64)
    return (values - values.mean(axis=1, keepdims=True, dtype=np.float64)
            - values.mean(axis=0, keepdims=True, dtype=np.float64) + values.mean(dtype=np.float64))


def residual_vector(values, indices):
    result = []
    for index in indices:
        current = np.asarray(values[index], np.float64)
        formal = double_center(current)
        independent = current - current.mean(axis=1, keepdims=True)
        independent -= independent.mean(axis=0, keepdims=True)
        require(np.allclose(formal, independent, atol=2e-12, rtol=2e-12), "Residual projection audit differs")
        result.append(formal.ravel())
    return np.concatenate(result)


def average_ranks(values):
    values = np.asarray(values).ravel()
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    lengths = np.diff(np.r_[starts, len(values)])
    ranks = np.empty(len(values), np.float64)
    ranks[order] = np.repeat(starts + (lengths + 1) / 2, lengths)
    return ranks


def independent_moments(x, y):
    accum = np.zeros(6, np.longdouble)
    ox, oy = np.longdouble(x[0]), np.longdouble(y[0])
    for start in range(0, len(x), 65536):
        a = np.asarray(x[start:start + 65536], np.longdouble) - ox
        b = np.asarray(y[start:start + 65536], np.longdouble) - oy
        accum += [a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum(),
                  ((b - a + oy - ox) ** 2).sum()]
    sx, sy, sxx, syy, sxy, error = accum
    n = np.longdouble(len(x))
    vx, vy = sxx - sx * sx / n, syy - sy * sy / n
    rho = float((sxy - sx * sy / n) / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else None
    return rho, float(max(vx, 0)), float(error)


def independent_metrics(truth, prediction):
    x, y = np.asarray(truth, np.float64).ravel(), np.asarray(prediction, np.float64).ravel()
    require(x.shape == y.shape and x.size > 1 and np.isfinite(x).all() and np.isfinite(y).all(),
            "Invalid evaluation axes or values")
    pearson, variance, error = independent_moments(x, y)
    spearman, _, _ = independent_moments(average_ranks(x), average_ranks(y))
    return {"n_pairs": int(x.size), "ordinary_r2": 1 - error / variance if variance > 0 else None,
            "pearson": pearson, "spearman": spearman, "mse": error / x.size,
            "truth_std": math.sqrt(variance / x.size)}


def checked_metrics(truth, prediction):
    from .prediction import calculate_metrics

    independent = independent_metrics(truth, prediction)
    if independent["pearson"] is None:
        return {**independent, "metric_audit_max_absolute_error": 0.0,
                "missing_reason": "zero truth or prediction variance"}
    formal = calculate_metrics(truth, prediction)
    require(formal["n_pairs"] == independent["n_pairs"], "Independent metric pair count differs")
    errors = []
    for name in METRICS:
        error = abs(formal[name] - independent[name])
        require(math.isclose(formal[name], independent[name], abs_tol=ATOL, rel_tol=RTOL),
                "Independent metric differs: " + name)
        errors.append(error)
    return {**formal, "metric_audit_max_absolute_error": max(errors), "missing_reason": ""}
