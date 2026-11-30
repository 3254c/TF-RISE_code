"""Distribution integrity and prediction access to features without responses."""

import json

import numpy as np
import pytest
import torch

from test_distribution_input_contract import make_inputs
from tfrise.inputs import PreparedInputs
from tfrise.modules import TFRISE
from tfrise.workflow import predict_split


def test_prediction_runs_without_response_file(tmp_path, monkeypatch):
    make_inputs(tmp_path)
    (tmp_path / "response.npy").unlink()
    inputs = PreparedInputs(tmp_path)
    monkeypatch.setattr(inputs, "response", lambda: pytest.fail("Prediction opened responses"))
    split = inputs.split(0, 0)
    model = TFRISE(4, 6, 5)
    saved = dict(model_state_dict=model.state_dict(), split=split,
        tf_donors=np.arange(15), gene_donors=np.arange(20),
        B=torch.zeros(len(split["train_gene"])), A=torch.zeros(len(split["train_tf"])))
    result = predict_split(saved, inputs, block_size=3, device="cpu")
    assert result["test_tf_test_gene__total"].shape == (3, 4)
    assert all(np.isfinite(value).all() for value in result.values())


def test_response_checked_lazily_and_targets_keep_roles(tmp_path):
    make_inputs(tmp_path)
    inputs = PreparedInputs(tmp_path)
    arrays = inputs.arrays(inputs.split(0, 0))
    np.testing.assert_array_equal(arrays["train_y"],
        np.array([list(range(start, start + 12)) for start in (128, 148, 168, 188, 208, 228, 248, 268, 288)], np.float32))
    np.testing.assert_array_equal(arrays["b_validation_y"],
        np.array([[124, 125, 126, 127], [144, 145, 146, 147], [164, 165, 166, 167],
                  [184, 185, 186, 187], [204, 205, 206, 207], [224, 225, 226, 227], [244, 245, 246, 247], [264, 265, 266, 267], [284, 285, 286, 287]], np.float32))
    np.testing.assert_array_equal(arrays["a_validation_y"],
        np.array([list(range(start, start + 12)) for start in (68, 88, 108)], np.float32))
    np.testing.assert_array_equal(arrays["i_validation_y"],
        np.array([[64, 65, 66, 67], [84, 85, 86, 87], [104, 105, 106, 107]], np.float32))
    with (tmp_path / "response.npy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Input bytes differ"):
        inputs.response()


def test_corrupt_features_rejected_before_use(tmp_path):
    make_inputs(tmp_path)
    with (tmp_path / "tf_features.npy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Input bytes differ"):
        PreparedInputs(tmp_path)


def test_split_copy_does_not_mutate_fixed_inputs(tmp_path):
    make_inputs(tmp_path)
    inputs = PreparedInputs(tmp_path)
    changed = inputs.split(0, 0)
    changed["train_tf"][0] = 0
    assert inputs.split(0, 0)["train_tf"].tolist() == list(range(6, 15))
    with pytest.raises(ValueError, match="Caller changed"):
        inputs.arrays(changed)


def test_symlink_escape_is_rejected(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    make_inputs(root)
    feature, outside = root / "tf_features.npy", tmp_path / "outside.npy"
    feature.rename(outside)
    feature.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        PreparedInputs(root)


def test_seed_contract_is_limited_to_zero(tmp_path):
    manifest = make_inputs(tmp_path)
    manifest["base_seeds"] = list(range(100))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="seed 0"):
        PreparedInputs(tmp_path)
