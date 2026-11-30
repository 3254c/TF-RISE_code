"""CPU float32 head gradients with the original full TF-group batch shape."""

import numpy as np
import torch
from .numerics import require
from .constants import CONDITIONS


def seed_tss_heads(models, tf_features, tss_feature):
    """Native signed mean of 4 eligible i heads, with one TSS leaf per TF.

    Physical input features are passed directly: donor inverse maps establish
    test eligibility, and do not replace physical DNA or TF features at inference.
    """
    require(len(models) == 4, "Exactly four eligible assignment heads required")
    require(
        all(next(model.parameters()).device.type == "cpu" for model in models), "CPU-only head preparation"
    )
    x = torch.as_tensor(np.array(tf_features), dtype=torch.float32)
    y = torch.as_tensor(np.array(tss_feature), dtype=torch.float32)
    require(x.ndim == 2 and len(x) > 0 and y.ndim == 1, "Physical TF/TSS axes differ")
    leaf = y.detach().repeat(len(x), 1).requires_grad_(True)
    values = torch.stack([model(x, leaf) for model in models], dim=-1)
    prediction = values.mean(dim=-1)
    gradient = torch.autograd.grad(prediction.sum(), leaf)[0]
    q = gradient.detach().cpu().numpy()
    p = prediction.detach().cpu().numpy()
    require(
        q.dtype == p.dtype == np.float32
        and q.shape == (len(x), len(y))
        and np.isfinite(q).all()
        and np.isfinite(p).all(),
        "Native float32 head result differs",
    )
    return q, p


def all_tf_cotangents(heads, groups, tf_features, tss_feature, tf_indices=None, *, tf_dimension=2560):
    """Evaluate one physical gene using a validated fold's cached i heads.

    ``heads[(condition_index, group_index, seed)]`` contains the four eligible
    assignment heads in ascending assignment order. ``groups`` maps each of
    five TF groups to its physical TF indices in their original order.
    Never subset a group before the forward pass: that changes BLAS rounding.
    """
    require(sorted(groups) == list(range(5)), "Expected the five physical TF groups")
    require(
        sorted(int(i) for indices in groups.values() for i in indices) == list(range(510)),
        "TF groups must partition the 510 physical TFs",
    )
    require(type(tf_dimension) is int and tf_dimension > 0
            and np.asarray(tf_features).shape == (510, tf_dimension), "Physical TF feature shape differs")
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 4:
        torch.set_num_interop_threads(4)
    indices = list(range(510)) if tf_indices is None else list(tf_indices)
    require(
        indices
        and len(set(indices)) == len(indices)
        and all(type(i) is int and 0 <= i < 510 for i in indices),
        "Physical TF selection differs",
    )
    q = np.empty((3, len(indices), 100, 3072), dtype=np.float32)
    prediction = np.empty((3, len(indices), 100), dtype=np.float32)
    for ci in range(3):
        for group, physical in groups.items():
            physical = np.asarray(physical, dtype=np.int64)
            positions = [j for j, i in enumerate(indices) if i in physical]
            if not positions:
                continue
            row_by_tf = {int(t): j for j, t in enumerate(physical)}
            rows = [row_by_tf[indices[j]] for j in positions]
            for seed in range(100):
                full_q, full_prediction = seed_tss_heads(
                    heads[(ci, group, seed)], tf_features[physical], tss_feature
                )
                q[ci, positions, seed, :] = full_q[rows]
                prediction[ci, positions, seed] = full_prediction[rows]
    require(np.isfinite(q).all() and np.isfinite(prediction).all(), "Nonfinite CPU head output")
    return q, prediction


