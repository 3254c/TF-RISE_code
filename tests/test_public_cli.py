"""Small CPU integration tests of portable inputs, checkpoints and CLI metadata."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from tfrise import cli
from tfrise.evaluation import rectangles
from tfrise.inputs import PreparedInputs, write_synthetic_inputs
from tfrise.workflow import SCOPES


ROOT = Path(__file__).resolve().parents[1]


def environment():
    return dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                MKL_NUM_THREADS="2", JAX_PLATFORMS="cpu")


def run_cli(*arguments, success=True):
    env = environment()
    if arguments[0] in ("aggregate", "evaluate"):
        env.update({name: "4" for name in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    result = subprocess.run([sys.executable, "-m", "tfrise", *map(str, arguments)],
                            cwd=ROOT, env=env, text=True, capture_output=True, timeout=60)
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0
    return result


@pytest.fixture
def data(tmp_path):
    return write_synthetic_inputs(tmp_path / "data")


def synthetic_runs(data, root):
    inputs = PreparedInputs(data)
    for assignment in range(20):
        for fold in range(5):
            split = inputs.split(assignment, fold)
            values = {}
            for scope, tf, gene in rectangles(split):
                b = (gene * .25 + assignment * .001).astype(np.float32)
                a = (tf * .125 + fold * .01).astype(np.float32)
                interaction = (.1 * np.sin((tf[:, None] + 1) * (gene[None, :] + 1))).astype(np.float32)
                values.update({scope + "__b": b, scope + "__a": a,
                               scope + "__total": b[None, :] + a[:, None] + interaction})
            folder = root / f"assignment_{assignment:02d}_fold_{fold}"
            folder.mkdir(parents=True)
            path = folder / "predictions.npz"
            cli.save_arrays(path, values)
            receipt = dict(format="tfrise.split-prediction.v2", complete=True,
                           manifest_sha256=inputs.contract_sha256,
                           base_seed=0, assignment=assignment, gene_fold=fold, condition="real",
                           prediction_block_size=3,
                           checkpoint=dict(bytes=123, sha256="b" * 64), predictions=cli.record(path),
                           runtime=dict(versions=inputs.runtime, cpu_interop_threads=2,
                                        cuda_version=torch.version.cuda, **cli.PRECISION_FLAGS))
            cli.write_json(folder / "metadata.json", receipt)
    return inputs


def test_help_is_lightweight_and_has_only_seed_zero_commands():
    script = """
import importlib.abc
import runpy
import sys
class BlockNumeric(importlib.abc.MetaPathFinder):
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('numpy', 'torch', 'scipy', 'jax', 'anndata'):
            raise AssertionError('Help imported numerical dependency: ' + name)
sys.meta_path.insert(0, BlockNumeric())
sys.argv = ['tfrise', '--help']
runpy.run_module('tfrise', run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=environment(),
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "{train,predict,aggregate,evaluate}" in result.stdout
    result = run_cli("train", "--help")
    assert "--seed" not in result.stdout and "--learning-rate" not in result.stdout
    assert "--source-contract" not in result.stdout


def test_console_entrypoint_returns_success_status(monkeypatch, capsys):
    monkeypatch.setattr(cli, "train", lambda args: dict(complete=True))
    assert cli.main(["train", "--data", "data", "--assignment", "0", "--fold", "0", "--output", "new"]) == 0
    assert json.loads(capsys.readouterr().out) == dict(complete=True)


def test_evaluation_environment_retains_report_defaults_and_explicit_settings(monkeypatch):
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    cli.evaluation_environment()
    assert {name: os.environ[name] for name in names} == dict(
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4")


@pytest.mark.parametrize("condition", cli.CONDITIONS)
def test_training_prediction_roundtrip_keeps_fixed_means_without_targets(data, tmp_path, condition):
    training = tmp_path / "training"
    run_cli("train", "--data", data, "--assignment", 0, "--fold", 0,
            "--condition", condition, "--device", "cpu", "--output", training)
    inputs = PreparedInputs(data)
    saved, fingerprint = cli.checked_checkpoint(training / "checkpoint.pt", inputs)
    assert saved["base_seed"] == 0 and saved["all_seed_set"] == [0]
    assert saved["condition"] == condition
    assert cli.read_json(training / "metadata.json")["checkpoint"] == fingerprint
    (data / "response.npy").unlink()
    output = tmp_path / "prediction"
    run_cli("predict", "--data", data, "--checkpoint", training / "checkpoint.pt",
            "--device", "cpu", "--output", output)
    values = cli.load_arrays(output / "predictions.npz")
    cli.validate_predictions(values, inputs.split(0, 0), saved)
    assert cli.read_json(output / "metadata.json")["checkpoint"] == fingerprint
    before = cli.record(output / "predictions.npz")
    failure = run_cli("predict", "--data", data, "--checkpoint", training / "checkpoint.pt",
                      "--output", output, success=False)
    assert "FileExistsError" in failure.stderr
    assert cli.record(output / "predictions.npz") == before


def test_aggregate_then_evaluate_all_fixed_splits(data, tmp_path):
    runs, output = tmp_path / "runs", tmp_path / "aggregate"
    inputs = synthetic_runs(data, runs)
    response = (data / "response.npy").read_bytes()
    (data / "response.npy").unlink()
    run_cli("aggregate", "--data", data, "--runs", runs, "--output", output)
    receipt, values = cli.checked_ensemble(output, inputs)
    assert receipt["split_count"] == 100
    assert "sources" not in receipt
    assert np.all(values[SCOPES[0] + "__coverage"] == 4)
    expected = np.empty(inputs.shape, np.float32)
    for tf in range(inputs.shape[0]):
        for gene in range(inputs.shape[1]):
            observed = []
            for assignment in range(20):
                split = inputs.split(assignment, gene // 2)
                if tf in split["test_tf"]:
                    path = runs / f"assignment_{assignment:02d}_fold_{gene // 2}" / "predictions.npz"
                    item = cli.load_arrays(path)[SCOPES[0] + "__total"]
                    observed.append(item[np.flatnonzero(split["test_tf"] == tf)[0], gene % 2])
            assert len(observed) == 4
            expected[tf, gene] = np.asarray(observed, np.float64).mean()
    assert values[SCOPES[0] + "__total"].tobytes() == expected.tobytes()
    (data / "response.npy").write_bytes(response)
    report = tmp_path / "evaluation"
    run_cli("evaluate", "--data", data, "--predictions", output, "--output", report)
    with (report / "metrics.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 13
    residual = [row for row in rows if row["transformation"] == "DC25"]
    assert len(residual) == 1 and residual[0]["scope"] == SCOPES[0] and residual[0]["component"] == "total"
    assert all(int(row["n_pairs"]) == 100 for row in rows)
    assert cli.read_json(report / "metadata.json")["complete"] is True


@pytest.mark.parametrize("mutation", ("missing", "condition", "bytes"))
def test_aggregate_refuses_missing_or_mismatched_predictions_before_truth(data, tmp_path, mutation):
    runs = tmp_path / "runs"
    synthetic_runs(data, runs)
    folder = runs / "assignment_11_fold_4"
    receipt = folder / "metadata.json"
    if mutation == "missing":
        receipt.unlink()
    elif mutation == "condition":
        value = cli.read_json(receipt)
        value["condition"] = "tf_shuffle"
        receipt.write_text(json.dumps(value))
    else:
        with (folder / "predictions.npz").open("ab") as handle:
            handle.write(b"changed")
    (data / "response.npy").unlink()
    output = tmp_path / "aggregate"
    failure = run_cli("aggregate", "--data", data, "--runs", runs, "--output", output, success=False)
    assert "response.npy" not in failure.stderr and not output.exists()


def test_evaluate_rejects_changed_ensemble_before_opening_truth(data, tmp_path):
    runs, aggregate = tmp_path / "runs", tmp_path / "aggregate"
    synthetic_runs(data, runs)
    run_cli("aggregate", "--data", data, "--runs", runs, "--output", aggregate)
    with (aggregate / "ensemble.npz").open("ab") as handle:
        handle.write(b"changed")
    (data / "response.npy").unlink()
    failure = run_cli("evaluate", "--data", data, "--predictions", aggregate,
                      "--output", tmp_path / "report", success=False)
    assert "Ensemble bytes differ" in failure.stderr and "response.npy" not in failure.stderr


def test_training_rejects_runtime_drift_and_seed_override(data, tmp_path):
    path = data / "manifest.json"
    manifest = cli.read_json(path)
    manifest["runtime"]["torch"] = "not-the-recorded-version"
    path.write_text(json.dumps(manifest))
    (data / "response.npy").unlink()
    args = ("train", "--data", data, "--assignment", 0, "--fold", 0, "--output", tmp_path / "training")
    failure = run_cli(*args, success=False)
    assert "runtime versions" in failure.stderr and "response.npy" not in failure.stderr
    failure = run_cli(*args, "--seed", 1, success=False)
    assert "unrecognized arguments: --seed 1" in failure.stderr


def test_public_cli_rejects_internal_source_contract_option(data, tmp_path):
    failure = run_cli("predict", "--data", data, "--checkpoint", "old.pt", "--output", tmp_path / "out",
                      "--source-contract", "original.json", success=False)
    assert "unrecognized arguments: --source-contract" in failure.stderr


def test_public_checkpoint_identity_ignores_claimed_original_source(data, tmp_path):
    manifest_path = data / "manifest.json"
    manifest = cli.read_json(manifest_path)
    manifest["source_contract_sha256"] = "a" * 64
    manifest_path.write_text(json.dumps(manifest))
    training = tmp_path / "training"
    run_cli("train", "--data", data, "--assignment", 0, "--fold", 0, "--output", training)
    saved = torch.load(training / "checkpoint.pt", map_location="cpu", weights_only=False)
    saved["training_contract_sha256"] = cli.read_json(data / "manifest.json")["source_contract_sha256"]
    historical = tmp_path / "historical.pt"
    torch.save(saved, historical)
    with pytest.raises(ValueError, match="different data contract"):
        cli.checked_checkpoint(historical, PreparedInputs(data))
    metadata = cli.read_json(training / "metadata.json")
    assert not {"training_contract_sha256", "validated_source_contract_sha256", "sources"} & metadata.keys()
    assert not (training / "audit.json").exists()
