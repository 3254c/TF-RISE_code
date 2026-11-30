"""Hadamard predictions, ordered split accumulation and pooled metrics."""

import math

import numpy as np
import torch
from scipy.stats import rankdata

from .modules import HadamardTFRISE


def calculate_hadamard_y_hat(tfrise, tf_features, tss_features, block_size, B=None, A=None):
    if B is None:
        b = tfrise.dec_tss2b(tss_features)
    else:
        b = torch.as_tensor(B, dtype=tss_features.dtype, device=tss_features.device)

    if A is None:
        a = tfrise.dec_tf2a(tf_features)
    else:
        a = torch.as_tensor(A, dtype=tf_features.dtype, device=tf_features.device)

    i = tf_features.new_empty((len(tf_features), len(tss_features)))
    for tf_start in range(0, len(tf_features), block_size):
        tf_stop = min(tf_start + block_size, len(tf_features))
        for gene_start in range(0, len(tss_features), block_size):
            gene_stop = min(gene_start + block_size, len(tss_features))
            i[tf_start:tf_stop, gene_start:gene_stop] = tfrise.dec_tf_tss2i.forward_block(
                tf_features[tf_start:tf_stop],
                tss_features[gene_start:gene_stop],
            )
    y_hat = b[None, :] + a[:, None] + i
    return (b, a, y_hat)


calculate_y_hat = calculate_hadamard_y_hat


def make_assembly(n_tf, n_gene, scopes):
    assembly = {}
    for scope in scopes:
        assembly[scope] = {
            "base": np.zeros((n_tf, n_gene), dtype=np.float64),
            "base_main": np.zeros((n_tf, n_gene), dtype=np.float64),
            "total": np.zeros((n_tf, n_gene), dtype=np.float64),
            "coverage": np.zeros((n_tf, n_gene), dtype=np.uint16),
        }
    return assembly


def add_prediction(assembly, scope, tf_indices, gene_indices, b, a, y_hat):
    base = b[None, :].expand(len(tf_indices), -1)
    base_main = base + a[:, None]
    index = np.ix_(tf_indices, gene_indices)
    assembly[scope]["base"][index] += base.detach().cpu().numpy()
    assembly[scope]["base_main"][index] += base_main.detach().cpu().numpy()
    assembly[scope]["total"][index] += y_hat.detach().cpu().numpy()
    assembly[scope]["coverage"][index] += 1


def finish_assembly(assembly, require_full):
    completed = {}
    for scope, values in assembly.items():
        coverage = values["coverage"]
        mask = coverage > 0
        if require_full and not mask.all():
            raise RuntimeError(f"{scope}に未被覆のTF–遺伝子対があります")
        if not mask.any():
            raise RuntimeError(f"{scope}の被覆が空です")

        completed[scope] = {"coverage": coverage}
        for name in ("base", "base_main", "total"):
            result = np.full(coverage.shape, np.nan, dtype=np.float32)
            result[mask] = (values[name][mask] / coverage[mask]).astype(np.float32)
            completed[scope][name] = result
    return completed


def make_hadamard_tfrise(saved, device):
    if (
        not isinstance(saved, dict)
        or "model_state_dict" not in saved
        or saved.get("architecture") != "formal_mean_tf_hadamard_i_linear_layernorm_gelu_linear"
    ):
        raise RuntimeError(
            "A complete Hadamard TF-RISE checkpoint is required, including architecture and model_state_dict"
        )
    state = saved["model_state_dict"]
    tf_dim = state["dec_tf2a.x2h.f.0.weight"].shape[1]
    tss_dim = state["dec_tss2b.x2h.f.0.weight"].shape[1]
    hidden_dim = state["dec_tss2b.x2h.f.0.weight"].shape[0]
    if (
        state["dec_tf_tss2i.x2h.f.0.weight"].shape != (hidden_dim, tf_dim + tss_dim)
        or state["dec_tf_tss2i.h2y.weight"].shape != (1, hidden_dim)
        or any(
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or not torch.isfinite(value).all()
            for value in state.values()
        )
    ):
        raise RuntimeError("通常要素積版の重みの形・float32・有限値が不正です")
    tfrise = HadamardTFRISE(tf_dim, tss_dim, hidden_dim)
    tfrise.load_state_dict(state, strict=True)
    tfrise = tfrise.to(device=device, dtype=torch.float32)
    tfrise.eval().requires_grad_(False)
    return tfrise


make_tfrise = make_hadamard_tfrise


def calculate_metrics(y, y_hat):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    y_hat = np.asarray(y_hat, dtype=np.float64).reshape(-1)
    if len(y) < 2 or not np.isfinite(y).all() or not np.isfinite(y_hat).all():
        raise ValueError("評価値が空または非有限です")

    error = y_hat - y
    y_centered = y - y.mean(dtype=np.float64)
    y_hat_centered = y_hat - y_hat.mean(dtype=np.float64)
    error_sum = float(np.dot(error, error))
    y_sum = float(np.dot(y_centered, y_centered))
    y_hat_sum = float(np.dot(y_hat_centered, y_hat_centered))

    y_rank = rankdata(y)
    y_hat_rank = rankdata(y_hat)
    y_rank -= y_rank.mean(dtype=np.float64)
    y_hat_rank -= y_hat_rank.mean(dtype=np.float64)
    y_rank_sum = float(np.dot(y_rank, y_rank))
    y_hat_rank_sum = float(np.dot(y_hat_rank, y_hat_rank))
    if min(y_sum, y_hat_sum, y_rank_sum, y_hat_rank_sum) <= 0:
        raise ValueError("評価値の分散が正ではありません")

    result = {
        "n_pairs": len(y),
        "ordinary_r2": 1 - error_sum / y_sum,
        "pearson": float(np.dot(y_centered, y_hat_centered) / math.sqrt(y_sum * y_hat_sum)),
        "spearman": float(np.dot(y_rank, y_hat_rank) / math.sqrt(y_rank_sum * y_hat_rank_sum)),
        "mse": error_sum / len(y),
        "truth_std": math.sqrt(y_sum / len(y)),
    }
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("評価指標が非有限です")
    return result


def calculate_correlations_by_row(y, y_hat):
    y = np.asarray(y, dtype=np.float64)
    y_hat = np.asarray(y_hat, dtype=np.float64)
    if y.ndim != 2 or y.shape != y_hat.shape or y.shape[1] < 2:
        raise ValueError("軸別評価の形が不正です")
    if not np.isfinite(y).all() or not np.isfinite(y_hat).all():
        raise ValueError("軸別評価値が非有限です")

    y_centered = y - y.mean(axis=1, keepdims=True)
    y_hat_centered = y_hat - y_hat.mean(axis=1, keepdims=True)
    numerator = np.sum(y_centered * y_hat_centered, axis=1)
    denominator = np.sqrt(np.sum(y_centered**2, axis=1) * np.sum(y_hat_centered**2, axis=1))
    pearson = np.full(len(y), np.nan)
    np.divide(numerator, denominator, out=pearson, where=denominator > 0)

    y_rank = rankdata(y, method="average", axis=1)
    y_hat_rank = rankdata(y_hat, method="average", axis=1)
    y_rank -= y_rank.mean(axis=1, keepdims=True)
    y_hat_rank -= y_hat_rank.mean(axis=1, keepdims=True)
    numerator = np.sum(y_rank * y_hat_rank, axis=1)
    denominator = np.sqrt(np.sum(y_rank**2, axis=1) * np.sum(y_hat_rank**2, axis=1))
    spearman = np.full(len(y), np.nan)
    np.divide(numerator, denominator, out=spearman, where=denominator > 0)

    return {"n_pairs": np.full(len(y), y.shape[1]), "pearson": pearson, "spearman": spearman}
