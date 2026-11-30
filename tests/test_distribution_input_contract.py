"""Fixed TF/chromosome splits stay scientific inputs after distribution export."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tfrise.dataset import assignment_groups
from tfrise.inputs import PreparedInputs


def record(root, path):
    return {"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def make_inputs(root):
    groups = np.repeat(np.arange(5), 3)
    chromosomes = np.repeat([f"chr{index + 1}" for index in range(5)], 4)
    tf = np.arange(60, dtype=np.float32).reshape(15, 4)
    tss = np.arange(120, dtype=np.float32).reshape(20, 6)
    response = np.arange(300, dtype=np.float32).reshape(15, 20)
    manifest = dict(format="tfrise.mean-response.graphpart5.v1", base_seeds=[0], parameters={}, runtime={},
                    training_cells=["A", "B"], initial_state_sha256="unused",
                    tf_names=[f"TF{index}" for index in range(15)],
                    gene_ids=[f"gene{index}" for index in range(20)], tf_groups=groups.tolist(),
                    chromosomes=chromosomes.tolist(), gene_folds={}, splits={})
    for name, values in (("tf_features", tf), ("tss_features", tss), ("response", response)):
        path = root / f"{name}.npy"
        np.save(path, values)
        manifest[name] = record(root, path)
    for fold in range(5):
        test, validation = f"chr{fold + 1}", f"chr{(fold + 1) % 5 + 1}"
        manifest["gene_folds"][str(fold)] = dict(
            train=[name for name in dict.fromkeys(chromosomes) if name not in (test, validation)],
            valid=[validation], test=[test])
    for assignment in range(20):
        test, validation, train = assignment_groups(assignment, 5)
        for fold in range(5):
            split = dict(assignment=assignment, gene_fold=fold, test_group=test, validation_group=validation,
                         train_groups=list(train), train_tf=np.flatnonzero(np.isin(groups, train)).tolist(),
                         validation_tf=np.flatnonzero(groups == validation).tolist(),
                         test_tf=np.flatnonzero(groups == test).tolist())
            for role, chromosome_key in (("train", "train"), ("validation", "valid"), ("test", "test")):
                split[f"{role}_gene"] = np.flatnonzero(np.isin(
                    chromosomes, manifest["gene_folds"][str(fold)][chromosome_key])).tolist()
            key = f"{assignment}_{fold}"
            path = root / f"split_{key}.json"
            path.write_text(json.dumps(split))
            manifest["splits"][key] = record(root, path)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def rewrite_split(root, manifest, mutate):
    path = root / manifest["splits"]["0_0"]["path"]
    split = json.loads(path.read_text())
    mutate(split)
    path.write_text(json.dumps(split))
    manifest["splits"]["0_0"] = record(root, path)
    (root / "manifest.json").write_text(json.dumps(manifest))


def test_fixed_protocol_accepts_generic_axes_and_does_not_read_response(tmp_path):
    make_inputs(tmp_path)
    (tmp_path / "response.npy").unlink()
    inputs = PreparedInputs(tmp_path)
    assert inputs.shape == (15, 20)
    assert set(inputs._splits) == {f"{a}_{f}" for a in range(20) for f in range(5)}
    for assignment in range(20):
        for fold in range(5):
            split = inputs.split(assignment, fold)
            for condition in ("real", "tf_shuffle", "tss_shuffle"):
                tf_donors, gene_donors = inputs.condition_donors(split, condition)
                for donors, axis in ((tf_donors, "tf"), (gene_donors, "gene")):
                    for role in ("train", "validation", "test"):
                        indices = split[f"{role}_{axis}"]
                        np.testing.assert_array_equal(np.sort(donors[indices]), indices)


def test_missing_fixed_split_is_rejected(tmp_path):
    manifest = make_inputs(tmp_path)
    del manifest["splits"]["11_4"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fixed split inventory"):
        PreparedInputs(tmp_path)


@pytest.mark.parametrize("axis,message", [("tf", "GraphPart"), ("gene", "chromosome folds")])
def test_changed_roles_are_rejected_even_with_valid_partition_and_checksums(tmp_path, axis, message):
    manifest = make_inputs(tmp_path)

    def exchange(split):
        train, test = f"train_{axis}", f"test_{axis}"
        split[train][0], split[test][0] = split[test][0], split[train][0]
        split[train].sort()
        split[test].sort()

    rewrite_split(tmp_path, manifest, exchange)
    with pytest.raises(ValueError, match=message):
        PreparedInputs(tmp_path)


def test_tf_assignment_metadata_must_match_original_order(tmp_path):
    manifest = make_inputs(tmp_path)
    rewrite_split(tmp_path, manifest, lambda split: split.update(test_group=2))
    with pytest.raises(ValueError, match="TF role assignment"):
        PreparedInputs(tmp_path)


def test_fractional_indices_are_not_silently_truncated(tmp_path):
    manifest = make_inputs(tmp_path)

    def alter(split):
        split["test_tf"][0] += 0.5

    rewrite_split(tmp_path, manifest, alter)
    with pytest.raises(ValueError, match="Split indices"):
        PreparedInputs(tmp_path)


def test_changed_chromosome_contract_is_rejected(tmp_path):
    manifest = make_inputs(tmp_path)
    manifest["gene_folds"]["0"] = manifest["gene_folds"]["1"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="test chromosome folds"):
        PreparedInputs(tmp_path)
