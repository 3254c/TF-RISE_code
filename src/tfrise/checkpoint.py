"""Checkpoint naming, validation and saving for Hadamard TF-RISE."""

import os

import numpy as np
import torch

from .modules import HadamardTFRISE


architecture = "formal_mean_tf_hadamard_i_linear_layernorm_gelu_linear"


def checkpoint_name(seed, assignment, gene_fold, condition):
    return f"seed_{seed}__assignment_{assignment:02d}__gene_fold_{gene_fold}__{condition}.pt"


def expected_checkpoint_names(assignments, gene_folds, base_seeds, conditions):
    return {
        checkpoint_name(seed, assignment, fold, condition)
        for assignment in assignments
        for fold in gene_folds
        for seed in base_seeds
        for condition in conditions
    }


def validate_checkpoint(
    path,
    expected,
    tf_dim,
    tss_dim,
    hidden_dim=None,
    expected_split=None,
    expected_tf_donors=None,
    expected_gene_donors=None,
    expected_training_cells=None,
    max_epochs=None,
    patience=None,
):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    for key, value in expected.items():
        if saved.get(key) != value:
            raise RuntimeError(f"Hadamard checkpointの{key}が不正です: {path}")
    if saved.get("architecture") != architecture or saved.get("trained_from_scratch") is not True:
        raise RuntimeError(f"Hadamard checkpointの構造記録が不正です: {path}")
    state = saved.get("model_state_dict", {})
    if hidden_dim is None:
        hidden_dim = state["dec_tf_tss2i.x2h.f.0.weight"].shape[0]
    expected_state = HadamardTFRISE(tf_dim, tss_dim, hidden_dim).state_dict()
    if set(state) != set(expected_state):
        raise RuntimeError(f"Hadamard model状態の項目が不正です: {path}")
    for name, expected_value in expected_state.items():
        value = state[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != expected_value.shape
            or value.dtype != expected_value.dtype
            or not torch.isfinite(value).all()
        ):
            raise RuntimeError(f"Hadamard model状態が不正です: {path} {name}")
    split = saved.get("split", {})
    required_split = {
        "assignment",
        "gene_fold",
        "test_group",
        "validation_group",
        "train_groups",
        "train_tf",
        "validation_tf",
        "test_tf",
        "train_gene",
        "validation_gene",
        "test_gene",
    }
    if set(split) != required_split:
        raise RuntimeError(f"Hadamard分割記録が不正です: {path}")
    tf_donors = np.asarray(saved.get("tf_donors"))
    gene_donors = np.asarray(saved.get("gene_donors"))
    for donors, axis in ((tf_donors, "tf"), (gene_donors, "gene")):
        if (
            donors.ndim != 1
            or donors.dtype.kind not in "iu"
            or not np.array_equal(np.sort(donors), np.arange(len(donors)))
        ):
            raise RuntimeError(f"Hadamard {axis} donorが全単射ではありません: {path}")
        roles = [np.asarray(split[role + "_" + axis]) for role in ("train", "validation", "test")]
        if any(role.ndim != 1 or not len(role) or role.dtype.kind not in "iu" for role in roles):
            raise RuntimeError(f"Hadamard {axis}分割軸が不正です: {path}")
        if not np.array_equal(np.sort(np.concatenate(roles)), np.arange(len(donors))):
            raise RuntimeError(f"Hadamard {axis}分割被覆が不正です: {path}")
        for role in roles:
            if not np.array_equal(np.sort(donors[role]), np.sort(role)):
                raise RuntimeError(f"Hadamard {axis} donorが役割を跨いでいます: {path}")
    condition = saved.get("condition")
    if condition not in ("real", "tf_shuffle", "tss_shuffle"):
        raise RuntimeError(f"Hadamard対応条件が不正です: {path}")
    for donors, shuffled in (
        (tf_donors, condition == "tf_shuffle"),
        (gene_donors, condition == "tss_shuffle"),
    ):
        if shuffled:
            if np.any(donors == np.arange(len(donors))):
                raise RuntimeError(f"Hadamard対応入替に固定点があります: {path}")
        elif not np.array_equal(donors, np.arange(len(donors))):
            raise RuntimeError(f"Hadamard非入替側の対応が変化しています: {path}")
    if split["assignment"] != saved.get("assignment") or split["gene_fold"] != saved.get("gene_fold"):
        raise RuntimeError(f"Hadamard分割識別子が一致しません: {path}")
    if expected_split is not None:
        if set(expected_split) != required_split:
            raise RuntimeError(f"検査用正式分割の項目が不正です: {path}")
        for key in required_split:
            if not np.array_equal(split[key], expected_split[key]):
                raise RuntimeError(f"Hadamard正式分割の{key}が不正です: {path}")
    for observed, expected_donors, axis in (
        (tf_donors, expected_tf_donors, "TF"),
        (gene_donors, expected_gene_donors, "遺伝子"),
    ):
        if expected_donors is not None and not np.array_equal(observed, expected_donors):
            raise RuntimeError(f"Hadamard {axis} donorが正式条件と一致しません: {path}")
    for key, count in (("B", len(split["train_gene"])), ("A", len(split["train_tf"]))):
        value = saved.get(key)
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or value.shape != (count,)
            or not torch.isfinite(value).all()
        ):
            raise RuntimeError(f"Hadamard固定{key}が不正です: {path}")
    training_cells = saved.get("training_cells")
    if (
        not isinstance(training_cells, tuple)
        or not training_cells
        or len(set(training_cells)) != len(training_cells)
    ):
        raise RuntimeError(f"Hadamard教師細胞集合が不正です: {path}")
    if expected_training_cells is not None and training_cells != tuple(expected_training_cells):
        raise RuntimeError(f"Hadamard教師細胞集合が正式条件と一致しません: {path}")
    history = saved.get("history", {})
    best_epochs = saved.get("best_epochs", {})
    if set(history) != {"b", "a", "i"} or set(best_epochs) != {"b", "a", "i"}:
        raise RuntimeError(f"Hadamard学習段階が不正です: {path}")
    for stage in ("b", "a", "i"):
        records = history[stage]
        if not isinstance(records, tuple) or not records:
            raise RuntimeError(f"Hadamard {stage}学習履歴が不正です: {path}")
        if max_epochs is not None and len(records) - 1 > max_epochs:
            raise RuntimeError(f"Hadamard {stage}学習epochが上限を超えています: {path}")
        best_validation = None
        best_epoch = 0
        no_improvement = 0
        for epoch, record in enumerate(records):
            if not isinstance(record, dict) or set(record) != {
                "epoch",
                "train_mse",
                "validation_mse",
                "selected",
            }:
                raise RuntimeError(f"Hadamard {stage}学習履歴の項目が不正です: {path}")
            train_mse = record["train_mse"]
            validation_mse = record["validation_mse"]
            selected = best_validation is None or validation_mse < best_validation
            if (
                record["epoch"] != epoch
                or not isinstance(record["selected"], bool)
                or record["selected"] is not selected
                or not np.isfinite(validation_mse)
                or validation_mse < 0
                or (epoch == 0 and not np.isnan(train_mse))
                or (epoch > 0 and (not np.isfinite(train_mse) or train_mse < 0))
            ):
                raise RuntimeError(f"Hadamard {stage}学習履歴の選択または値が不正です: {path}")
            if selected:
                best_validation = validation_mse
                best_epoch = epoch
                no_improvement = 0
            else:
                no_improvement += 1
            if patience is not None and no_improvement >= patience and epoch != len(records) - 1:
                raise RuntimeError(f"Hadamard {stage}学習が早期終了後も続いています: {path}")
        if not isinstance(best_epochs[stage], int) or best_epochs[stage] != best_epoch:
            raise RuntimeError(f"Hadamard {stage}採用epochが不正です: {path}")
        if (
            max_epochs is not None
            and patience is not None
            and len(records) - 1 != max_epochs
            and no_improvement != patience
        ):
            raise RuntimeError(f"Hadamard {stage}学習が早期終了条件を満たす前に終了しています: {path}")
    return saved


def save_checkpoint(path, values):
    if os.path.exists(path):
        raise FileExistsError(f"既存checkpointを上書きしません: {path}")
    temporary = path + f".{os.getpid()}.temporary"
    with open(temporary, "xb") as file:
        torch.save(values, file)
    os.replace(temporary, path)
