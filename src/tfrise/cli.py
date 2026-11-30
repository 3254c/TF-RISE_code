"""Portable seed-zero training, prediction and evaluation entry points."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform


CONDITIONS = ("real", "tf_shuffle", "tss_shuffle")
PRECISION_FLAGS = dict(matmul_allow_tf32=False, cudnn_allow_tf32=True, cudnn_benchmark=False,
                       cudnn_deterministic=False, deterministic_algorithms=False)


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def record(path):
    path = Path(path)
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_metadata(output, metadata, audit=None, **details):
    write_json(output / "metadata.json", metadata)
    if audit is not None:
        audit(output, metadata, details)


def configure_runtime(inputs):
    """Require the recorded versions, threads and original CUDA defaults."""
    import numpy as np
    import torch

    expected = inputs.runtime
    threads = expected["cpu_reduction_threads"]
    require(type(threads) is int and threads > 0, "Invalid recorded CPU thread count")
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != threads:
        try:
            torch.set_num_interop_threads(threads)
        except RuntimeError as error:
            raise RuntimeError("CPU interop threading is already inconsistent") from error
    versions = dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                    cpu_reduction_threads=torch.get_num_threads())
    require(versions == expected, "Prepared runtime versions or reduction threads differ")
    flags = dict(matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                 cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                 cudnn_benchmark=torch.backends.cudnn.benchmark,
                 cudnn_deterministic=torch.backends.cudnn.deterministic,
                 deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    require(flags == PRECISION_FLAGS,
            "Formal training CUDA precision defaults differ")
    require(not torch.is_autocast_enabled() and not torch.is_autocast_enabled("cpu"),
            "Autocast changes the recorded float32 calculation")
    return dict(versions=versions, cpu_interop_threads=torch.get_num_interop_threads(),
                cuda_version=torch.version.cuda, **flags)


def checked_runtime_record(value, inputs):
    import torch

    require(isinstance(value, dict) and value.get("versions") == inputs.runtime
            and value.get("cpu_interop_threads") == inputs.runtime["cpu_reduction_threads"]
            and value.get("cuda_version") == torch.version.cuda
            and all(value.get(key) == expected for key, expected in PRECISION_FLAGS.items()),
            "Recorded runtime versions, threads or precision defaults differ")


def checked_checkpoint(path, inputs):
    """Check model dimensions, fixed splits and input identity without opening targets."""
    import torch
    from .checkpoint import validate_checkpoint

    payload = Path(path).read_bytes()
    candidate = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    assignment, fold, condition = (candidate.get(key) for key in ("assignment", "gene_fold", "condition"))
    require(type(assignment) is int and assignment in range(20)
            and type(fold) is int and fold in range(5) and condition in CONDITIONS,
            "Invalid checkpoint assignment, fold or condition")
    contract = candidate.get("training_contract_sha256")
    inputs.check_training_contract(contract)
    require(type(candidate.get("base_seed")) is int and candidate["base_seed"] == 0
            and candidate.get("all_seed_set") == [0]
            and all(type(seed) is int for seed in candidate["all_seed_set"]),
            "Prediction requires exactly seed 0")
    require(candidate.get("initial_state_sha256") == inputs.initial_state_sha256
            and candidate.get("cpu_reduction_threads") == inputs.runtime["cpu_reduction_threads"],
            "Checkpoint initialization or reduction threads differ")
    checked_runtime_record(candidate.get("runtime"), inputs)
    split = inputs.split(assignment, fold)
    td, gd = inputs.condition_donors(split, condition)
    expected = dict(base_seed=0, assignment=assignment, gene_fold=fold, condition=condition,
                    training_contract_sha256=contract, fresh_training=True, reused=False)
    saved = validate_checkpoint(io.BytesIO(payload), expected,
        inputs.tf_features.shape[1], inputs.tss_features.shape[1], inputs.parameters["hidden_dim"],
        expected_split=split, expected_tf_donors=td, expected_gene_donors=gd,
        expected_training_cells=inputs.training_cells,
        max_epochs=inputs.parameters["max_epochs"], patience=inputs.parameters["patience"])
    return saved, dict(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))


def validate_predictions(values, split, saved=None):
    import numpy as np
    from .workflow import SCOPES
    from .evaluation import rectangles

    require(set(values) == {scope + "__" + key for scope in SCOPES for key in ("b", "a", "total")},
            "Prediction scope/field inventory differs")
    for scope, tf, gene in rectangles(split):
        for key, shape in (("b", (len(gene),)), ("a", (len(tf),)), ("total", (len(tf), len(gene)))):
            value = values[scope + "__" + key]
            require(value.shape == shape and value.dtype == np.float32 and np.isfinite(value).all(),
                    "Invalid prediction axes, dtype or values")
        if saved is not None:
            if scope in (SCOPES[1], SCOPES[3]):
                require(np.array_equal(values[scope + "__b"], saved["B"].numpy()),
                        "Training-gene prediction lost fixed B")
            if scope in (SCOPES[2], SCOPES[3]):
                require(np.array_equal(values[scope + "__a"], saved["A"].numpy()),
                        "Training-TF prediction lost fixed A")


def save_arrays(path, values):
    import numpy as np

    with Path(path).open("xb") as handle:
        np.savez(handle, **values)


def load_arrays(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def train(args, *, inputs=None, audit=None):
    import torch
    from .inputs import PreparedInputs
    from .workflow import fit_split, state_sha256
    from .checkpoint import save_checkpoint

    inputs = PreparedInputs(args.data) if inputs is None else inputs
    observed = configure_runtime(inputs)
    split = inputs.split(args.assignment, args.fold)
    output = new_directory(args.output)
    science = fit_split(inputs, split, args.condition, inputs.parameters, seed=0, device=args.device)
    saved = dict(**science, scope="tfrise.seed0", base_seed=0, all_seed_set=[0],
                 assignment=args.assignment, gene_fold=args.fold, condition=args.condition,
                 n_tf=inputs.n_tf, training_contract_sha256=inputs.contract_sha256,
                 fresh_training=True, reused=False, training_cells=inputs.training_cells,
                 runtime=observed, cpu_reduction_threads=inputs.runtime["cpu_reduction_threads"],
                 execution_device=args.device)
    checkpoint = output / "checkpoint.pt"
    save_checkpoint(str(checkpoint), saved)
    reread, checkpoint_record = checked_checkpoint(checkpoint, inputs)
    require(state_sha256(reread["model_state_dict"]) == state_sha256(saved["model_state_dict"])
            and all(torch.equal(reread[key], saved[key]) for key in ("B", "A")),
            "Saved checkpoint differs from the fitted model")
    metadata = dict(format="tfrise.training.v2", complete=True, manifest_sha256=inputs.contract_sha256,
                    base_seed=0, assignment=args.assignment, gene_fold=args.fold, condition=args.condition,
                    checkpoint=checkpoint_record, runtime=observed)
    save_metadata(output, metadata, audit, inputs=inputs, args=args, saved=saved)
    return dict(complete=True, checkpoint=str(checkpoint), metadata=str(output / "metadata.json"))


def predict(args, *, inputs=None, audit=None):
    import numpy as np
    from .inputs import PreparedInputs
    from .workflow import predict_split

    inputs = PreparedInputs(args.data) if inputs is None else inputs
    observed = configure_runtime(inputs)
    saved, checkpoint_record = checked_checkpoint(args.checkpoint, inputs)
    output = new_directory(args.output)
    values = predict_split(saved, inputs, inputs.parameters["block_size"], device=args.device)
    validate_predictions(values, saved["split"], saved)
    path = output / "predictions.npz"
    save_arrays(path, values)
    reread = load_arrays(path)
    validate_predictions(reread, saved["split"], saved)
    require(all(np.array_equal(reread[key], value) for key, value in values.items()),
            "Saved prediction differs from the model output")
    metadata = dict(format="tfrise.split-prediction.v2", complete=True,
                    manifest_sha256=inputs.contract_sha256, base_seed=0,
                    assignment=saved["assignment"], gene_fold=saved["gene_fold"],
                    condition=saved["condition"], prediction_block_size=inputs.parameters["block_size"],
                    checkpoint=checkpoint_record, predictions=record(path), runtime=observed)
    save_metadata(output, metadata, audit, inputs=inputs, args=args, saved=saved)
    return dict(complete=True, predictions=str(path), metadata=str(output / "metadata.json"))


def checked_prediction(folder, inputs, assignment, fold, condition):
    path = Path(folder) / "predictions.npz"
    metadata = read_json(Path(folder) / "metadata.json")
    expected = dict(format="tfrise.split-prediction.v2", complete=True,
                    manifest_sha256=inputs.contract_sha256, base_seed=0,
                    assignment=assignment, gene_fold=fold, condition=condition,
                    prediction_block_size=inputs.parameters["block_size"])
    require(all(metadata.get(key) == value for key, value in expected.items())
            and type(metadata.get("base_seed")) is int,
            "Prediction metadata does not match the input, split or condition")
    checkpoint = metadata.get("checkpoint", {})
    require(type(checkpoint.get("bytes")) is int and checkpoint["bytes"] > 0
            and isinstance(checkpoint.get("sha256"), str) and len(checkpoint["sha256"]) == 64,
            "Prediction model identifier is missing")
    checked_runtime_record(metadata.get("runtime"), inputs)
    require(metadata.get("predictions") == record(path), "Prediction bytes differ from their metadata")
    validate_predictions(load_arrays(path), inputs.split(assignment, fold))
    return path, metadata


def evaluation_environment():
    """Set the original report's CPU defaults before importing numerical code."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "4")


def aggregate(args, *, inputs=None, audit=None):
    evaluation_environment()
    import numpy as np
    from .inputs import PreparedInputs
    from .evaluation import assemble_condition

    inputs = PreparedInputs(args.data) if inputs is None else inputs
    observed = configure_runtime(inputs)
    paths, sources = {}, []
    # Every completed split is validated before aggregation; targets stay closed.
    for assignment in range(20):
        for fold in range(5):
            folder = Path(args.runs) / f"assignment_{assignment:02d}_fold_{fold}"
            path, source = checked_prediction(folder, inputs, assignment, fold, args.condition)
            paths[assignment, fold, args.condition] = path
            sources.append(source)
    result = assemble_condition(inputs, paths, args.condition)
    values = {scope + "__" + key: value for scope, row in result.items() for key, value in row.items()}
    output = new_directory(args.output)
    path = output / "ensemble.npz"
    save_arrays(path, values)
    reread = load_arrays(path)
    require(set(reread) == set(values)
            and all(np.array_equal(reread[key], value) for key, value in values.items()),
            "Saved ensemble differs from the ordered split reduction")
    metadata = dict(format="tfrise.ensemble.v2", complete=True,
                    manifest_sha256=inputs.contract_sha256, base_seed=0, condition=args.condition,
                    split_count=100, ensemble=record(path), runtime=observed)
    save_metadata(output, metadata, audit, inputs=inputs, args=args, sources=sources)
    return dict(complete=True, predictions=str(path), split_count=100,
                metadata=str(output / "metadata.json"))


def checked_ensemble(folder, inputs):
    import numpy as np
    from .workflow import SCOPES
    from .evaluation import COMPONENTS, expected_coverage

    path = Path(folder) / "ensemble.npz"
    metadata = read_json(Path(folder) / "metadata.json")
    require(metadata.get("format") == "tfrise.ensemble.v2" and metadata.get("complete") is True
            and metadata.get("manifest_sha256") == inputs.contract_sha256
            and type(metadata.get("base_seed")) is int and metadata["base_seed"] == 0
            and metadata.get("condition") in CONDITIONS and metadata.get("split_count") == 100,
            "Ensemble metadata does not match the input or fixed split count")
    require(metadata.get("ensemble") == record(path), "Ensemble bytes differ from their metadata")
    checked_runtime_record(metadata.get("runtime"), inputs)
    values, coverage = load_arrays(path), expected_coverage(inputs)
    require(set(values) == {scope + "__" + key for scope in SCOPES for key in (*COMPONENTS, "coverage")},
            "Ensemble scope/field inventory differs")
    for scope in SCOPES:
        count = values[scope + "__coverage"]
        require(count.dtype == np.uint16 and np.array_equal(count, coverage[scope]),
                "Ensemble coverage differs from the fixed splits")
        for component in COMPONENTS:
            value = values[scope + "__" + component]
            require(value.shape == inputs.shape and value.dtype == np.float32 and np.isfinite(value).all(),
                    "Invalid ensemble axes, dtype or values")
    return metadata, values


def evaluate(args, *, inputs=None, audit=None):
    evaluation_environment()
    import numpy as np
    from .inputs import PreparedInputs
    from .workflow import SCOPES
    from .evaluation import COMPONENTS, blocks, checked_metrics, residual_vector

    inputs = PreparedInputs(args.data) if inputs is None else inputs
    observed = configure_runtime(inputs)
    metadata, predictions = checked_ensemble(args.predictions, inputs)
    # Opening the response is deliberately after complete prediction validation.
    truth = inputs.response()
    require(np.isfinite(truth).all(), "Response contains nonfinite values")
    indices = blocks(inputs)
    residual_truth = residual_vector(truth, indices)
    rows = []
    for scope in SCOPES:
        for component in COMPONENTS:
            prediction = predictions[scope + "__" + component]
            labels = dict(n_tf=inputs.n_tf, base_seed=0, condition=metadata["condition"],
                          scope=scope, component=component)
            rows.append(dict(**labels, transformation="raw", **checked_metrics(truth, prediction)))
            if scope == SCOPES[0] and component == "total":
                rows.append(dict(**labels, transformation="DC25",
                                 **checked_metrics(residual_truth, residual_vector(prediction, indices))))
    output = new_directory(args.output)
    path = output / "metrics.tsv"
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result_metadata = dict(format="tfrise.evaluation.v2", complete=True,
                           manifest_sha256=inputs.contract_sha256, base_seed=0,
                           condition=metadata["condition"], metric_rows=len(rows),
                           metrics=record(path), runtime=observed)
    save_metadata(output, result_metadata, audit, inputs=inputs, args=args, ensemble_metadata=metadata)
    return dict(complete=True, metrics=str(path), metric_rows=len(rows),
                metadata=str(output / "metadata.json"))


def parser():
    result = argparse.ArgumentParser(description="TF-RISE: fixed seed-zero mean-response prediction")
    commands = result.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train one fixed split with the recorded parameters")
    prediction = commands.add_parser("predict", help="Predict all four rectangles from one validated checkpoint")
    aggregation = commands.add_parser("aggregate", help="Validate and combine all 100 fixed split predictions")
    evaluation = commands.add_parser("evaluate", help="Evaluate a completed ensemble with raw and DC25 metrics")
    for command in (training, prediction, aggregation, evaluation):
        command.add_argument("--data", type=Path, required=True, help="Prepared mean-response data directory")
        command.add_argument("--output", type=Path, required=True, help="New output directory (must not exist)")
    training.add_argument("--assignment", type=int, choices=range(20), required=True)
    training.add_argument("--fold", type=int, choices=range(5), required=True)
    training.add_argument("--condition", choices=CONDITIONS, default="real")
    for command in (training, prediction):
        command.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda:0")
    prediction.add_argument("--checkpoint", type=Path, required=True)
    aggregation.add_argument("--runs", type=Path, required=True,
                             help="Parent of assignment_00_fold_0 through assignment_11_fold_4")
    aggregation.add_argument("--condition", choices=CONDITIONS, default="real")
    evaluation.add_argument("--predictions", type=Path, required=True, help="Completed aggregate output directory")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command in ("aggregate", "evaluate"):
        evaluation_environment()
    result = {"train": train, "predict": predict, "aggregate": aggregate, "evaluate": evaluate}[args.command](args)
    print(json.dumps(result, sort_keys=True))
    return 0
