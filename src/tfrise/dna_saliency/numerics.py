"""Float64 DNA contraction, signed seed products and numerical comparisons.

The 100 seed maps contribute all 4,950 distinct seed products. Negative R values
are retained. ``ordinary`` is the separate absolute signed-mean comparison.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
from threading import Barrier
import numpy as np
from .constants import SEEDS

IDENTITY_EPS = 1024


def require(value, message):
    if not value:
        raise ValueError(message)


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def r_maps(z):
    """The existing float64 compensated seed-order cross accumulation."""
    z = np.asarray(z, dtype=np.float64)
    require(z.ndim >= 2 and z.shape[0] >= 2, "R needs at least two seed maps")
    total = np.zeros(z.shape[1:], dtype=np.float64)
    total_correction = np.zeros_like(total)
    cross = np.zeros_like(total)
    cross_correction = np.zeros_like(total)
    for current in z:
        product = current * total
        adjusted = product - cross_correction
        updated = cross + adjusted
        cross_correction = (updated - cross) - adjusted
        cross = updated
        adjusted = current - total_correction
        updated = total + adjusted
        total_correction = (updated - total) - adjusted
        total = updated
    count = len(z)
    result = cross / (count * (count - 1) / 2)
    literal_total = z.sum(axis=0, dtype=np.float64)
    squared = np.sum(z * z, axis=0, dtype=np.float64)
    identity = (literal_total * literal_total - squared) / (count * (count - 1))
    finite = np.isfinite(result) & np.isfinite(identity)
    error = float(np.max(np.abs(result[finite] - identity[finite]), initial=0))
    return np.abs(z.mean(axis=0, dtype=np.float64)), result, error


def auroc(scores, labels, mask):
    """Tied-rank AUROC; one-class and empty masks remain undefined."""
    from scipy.stats import rankdata

    scores, labels, mask = np.asarray(scores), np.asarray(labels), np.asarray(mask)
    require(
        scores.shape == labels.shape == mask.shape and labels.dtype == mask.dtype == bool,
        "AUROC axes or mask type differ",
    )
    values, targets = scores[mask], labels[mask]
    require(np.isfinite(values).all(), "Nonfinite scores at evaluable positions")
    positive = int(targets.sum())
    negative = int(len(targets) - positive)
    if not positive or not negative:
        return dict(auroc=None, positive=positive, negative=negative, reason="single_class_or_empty")
    ranks = rankdata(values, method="average")
    result = (float(ranks[targets].sum()) - positive * (positive + 1) / 2) / (positive * negative)
    return dict(auroc=float(result), positive=positive, negative=negative, reason=None)


def difference(actual, expected, valid, rtol=5e-4, atol=1e-8):
    """Descriptive inherited TF tolerances are not DNA acceptance criteria."""
    a = np.asarray(actual, dtype=np.float64)[..., valid].ravel()
    e = np.asarray(expected, dtype=np.float64)[..., valid].ravel()
    require(np.isfinite(a).all() and np.isfinite(e).all(), "Nonfinite numerical comparison")
    delta = a - e
    norm_a, norm_e = float(np.linalg.norm(a)), float(np.linalg.norm(e))
    return dict(
        max_absolute=float(np.max(np.abs(delta), initial=0)),
        relative_l2=(float(np.linalg.norm(delta)) / norm_e if norm_e else None),
        reference_l2=norm_e,
        cosine=(float(np.dot(a, e)) / (norm_a * norm_e) if norm_a and norm_e else None),
        sign_disagreement_count=int(np.count_nonzero(np.sign(a) != np.sign(e))),
        compared_values=int(len(a)),
        actual_zero_count=int(np.count_nonzero(a == 0)),
        reference_zero_count=int(np.count_nonzero(e == 0)),
        inherited_tf_allclose=bool(np.allclose(a, e, rtol=rtol, atol=atol)),
        inherited_tf_rtol=rtol,
        inherited_tf_atol=atol,
        interpretation="descriptive_only_not_a_new_DNA_acceptance_threshold",
    )




def make_native_kernel(jax, jnp, alpha_feature):
    @jax.jit
    def native(current_params, current_state, one_hot, organism, cotangents):
        def input_to_feature(value):
            return alpha_feature(current_params, current_state, value, organism)

        feature, pullback = jax.vjp(jax.checkpoint(input_to_feature), one_hot)

        def evaluate(_, cotangent):
            gradient = pullback(cotangent[None, :])[0][0]
            corrected = gradient - gradient.mean(axis=1, keepdims=True)
            signed = (one_hot[0] * corrected).sum(axis=1)
            return None, signed

        _, maps = jax.lax.scan(evaluate, None, cotangents)
        return feature, maps

    return native


def warm_pool(pool, workers):
    """Start all threads before the operation being benchmarked."""
    barrier = Barrier(workers + 1)
    futures = [pool.submit(barrier.wait) for _ in range(workers)]
    barrier.wait()
    for future in futures:
        future.result()


def gpu_score_function(jax, jnp):
    """Build the float64 contraction and seed-reduction kernel.

    coefficients[seed, feature] @ directions[feature, position] gives signed
    z[seed, position]. Return abs(mean(z)), R100 and mean(z**2), retaining the
    compensated seed-order accumulation used for all 4,950 seed pairs.
    """

    def score(coefficients, directions):
        z = jnp.matmul(coefficients, directions, precision=jax.lax.Precision.HIGHEST)
        zero = jnp.zeros(z.shape[1], dtype=jnp.float64)

        def step(carry, current):
            total, tc, cross, cc, literal, squared = carry
            product = current * total
            adjusted = product - cc
            updated = cross + adjusted
            cc = (updated - cross) - adjusted
            cross = updated
            adjusted = current - tc
            updated = total + adjusted
            tc = (updated - total) - adjusted
            total = updated
            return (total, tc, cross, cc, literal + current, squared + current * current), None

        carry, _ = jax.lax.scan(step, (zero, zero, zero, zero, zero, zero), z)
        return jnp.abs(carry[4] / SEEDS), carry[2] / 4950.0, carry[5] / SEEDS

    return score


def identity_comparison(actual, reference, scale):
    actual, reference, scale = (np.asarray(value, dtype=np.float64) for value in (actual, reference, scale))
    require(
        actual.shape == reference.shape == scale.shape
        and np.isfinite(actual).all()
        and np.isfinite(reference).all()
        and np.isfinite(scale).all()
        and np.all(scale >= 0),
        "Algebra identity values or scale are invalid",
    )
    delta = np.abs(actual - reference)
    scaled = np.divide(delta, scale, out=np.zeros_like(delta), where=scale > 0)
    return dict(
        passed=bool(np.all(delta <= IDENTITY_EPS * np.finfo(np.float64).eps * scale)),
        max_absolute=float(delta.max(initial=0)),
        max_moment_scaled=float(scaled.max(initial=0)),
        tolerance_in_float64_eps=IDENTITY_EPS,
        interpretation="algebraic_reordering_audit_not_native_encoder_equivalence",
    )
