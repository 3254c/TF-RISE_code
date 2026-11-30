"""Portable feature axes and fixed splits; response is opened only on request."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from .dataset import TFRISEDataManager, assignment_groups


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class PreparedInputs:
    """Read fixed distribution inputs without opening the response matrix."""

    def __init__(self, root):
        self.root = Path(root)
        manifest = self.root / "manifest.json"
        self.contract_sha256 = file_sha256(manifest)
        self.contract = json.loads(manifest.read_text())
        require(self.contract.get("format") == "tfrise.mean-response.graphpart5.v1", "Unsupported input format")
        require(self.contract.get("base_seeds") == [0], "Training/prediction inputs must use seed 0")
        self.parameters = self.contract["parameters"]
        self.runtime = self.contract["runtime"]
        self.training_cells = tuple(self.contract["training_cells"])
        self.initial_state_sha256 = self.contract["initial_state_sha256"]
        self.tf_names = np.asarray(self.contract["tf_names"], dtype=str)
        self.gene_ids = np.asarray(self.contract["gene_ids"], dtype=str)
        self.tf_groups = np.asarray(self.contract["tf_groups"], dtype=np.int64)
        self.chromosomes = np.asarray(self.contract["chromosomes"], dtype=str)
        self.n_tf = len(self.tf_names)
        self.shape = (self.n_tf, len(self.gene_ids))
        require(len(np.unique(self.tf_names)) == self.n_tf and len(np.unique(self.gene_ids)) == self.shape[1],
                "Duplicate TF or gene identifiers")
        require(self.tf_groups.shape == (self.n_tf,) and self.chromosomes.shape == (self.shape[1],),
                "Group/chromosome axes differ")
        require(set(np.unique(self.tf_groups)) == set(range(5)), "Expected five GraphPart TF groups")
        self.gene_folds = self.contract["gene_folds"]
        require(set(self.gene_folds) == {str(fold) for fold in range(5)},
                "Incomplete fixed chromosome fold inventory")
        test_coverage = np.zeros(self.shape[1], dtype=np.uint8)
        for fold in range(5):
            chromosomes = self.gene_folds[str(fold)]
            require(set(chromosomes) == {"train", "valid", "test"}, "Chromosome fold roles differ")
            roles = [chromosomes[role] for role in ("train", "valid", "test")]
            require(all(isinstance(role, list) and role and all(isinstance(name, str) for name in role)
                        for role in roles), "Invalid chromosome fold labels")
            all_names = [name for role in roles for name in role]
            require(len(set(all_names)) == len(all_names)
                    and set(self.chromosomes) <= set(all_names), "Chromosome fold roles overlap or omit genes")
            test_coverage += np.isin(self.chromosomes, chromosomes["test"])
        require(np.all(test_coverage == 1), "Fixed test chromosome folds do not partition every gene")
        self.tf_features = self._features("tf_features", self.n_tf)
        self.tss_features = self._features("tss_features", self.shape[1])
        self._splits = {}
        require(set(self.contract["splits"]) == {f"{a}_{f}" for a in range(20) for f in range(5)},
                "Incomplete fixed split inventory")
        for key, record in self.contract["splits"].items():
            split = json.loads(self.checked(record).read_text())
            require(set(split) == {"assignment", "gene_fold", "test_group", "validation_group", "train_groups",
                                   "train_tf", "validation_tf", "test_tf", "train_gene", "validation_gene", "test_gene"},
                    "Fixed split fields differ")
            assignment, fold = split["assignment"], split["gene_fold"]
            require(type(assignment) is int and assignment in range(20)
                    and type(fold) is int and fold in range(5), "Invalid fixed split identity")
            for axis, length in (("tf", self.n_tf), ("gene", self.shape[1])):
                parts = []
                for role in ("train", "validation", "test"):
                    name = f"{role}_{axis}"
                    values = np.asarray(split[name])
                    require(values.dtype.kind in "iu" and values.ndim == 1 and len(values)
                            and np.all(np.diff(values) > 0),
                            "Split indices must be nonempty and strictly ordered")
                    values = values.astype(np.int64)
                    split[name] = values
                    parts.append(values)
                require(np.array_equal(np.sort(np.concatenate(parts)), np.arange(length)),
                        "Split roles do not partition the input axis")
            split["train_groups"] = tuple(split["train_groups"])
            require(key == f'{split["assignment"]}_{split["gene_fold"]}', "Split identity differs")
            test, validation, train = assignment_groups(assignment, 5)
            require((split["test_group"], split["validation_group"], split["train_groups"])
                    == (test, validation, train), "Incorrect fixed TF role assignment")
            for role, groups in (("train", train), ("validation", (validation,)), ("test", (test,))):
                require(np.array_equal(split[f"{role}_tf"], np.flatnonzero(np.isin(self.tf_groups, groups))),
                        "Split differs from pinned GraphPart groups")
            for role, chromosome_key in (("train", "train"), ("validation", "valid"), ("test", "test")):
                expected = np.flatnonzero(np.isin(self.chromosomes, self.gene_folds[str(fold)][chromosome_key]))
                require(np.array_equal(split[f"{role}_gene"], expected),
                        "Split differs from pinned chromosome folds")
            self._splits[key] = split

    def check_training_contract(self, digest):
        require(digest == self.contract_sha256, "Checkpoint belongs to a different data contract")

    def checked(self, record):
        relative = Path(record["path"])
        path = (self.root / relative).resolve()
        require(not relative.is_absolute() and self.root.resolve() in path.parents,
                "Input path escapes the data directory")
        require(path.stat().st_size == record["bytes"] and file_sha256(path) == record["sha256"],
                "Input bytes differ: " + str(relative))
        return path

    def _features(self, key, rows):
        values = np.load(self.checked(self.contract[key]), allow_pickle=False)
        require(values.ndim == 2 and values.shape[0] == rows and values.dtype == np.float32
                and np.isfinite(values).all(), "Invalid feature array: " + key)
        return np.ascontiguousarray(values)

    def split(self, assignment, fold):
        original = self._splits[f"{int(assignment)}_{int(fold)}"]
        return {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in original.items()}

    def _check_split(self, split):
        expected = self._splits[f'{split["assignment"]}_{split["gene_fold"]}']
        require(set(split) == set(expected) and all(np.array_equal(split[k], v) for k, v in expected.items()),
                "Caller changed a fixed split")

    def condition_donors(self, split, condition):
        self._check_split(split)
        return TFRISEDataManager.condition_donors(self, split, condition)

    condition_features = TFRISEDataManager.condition_features

    def response(self):
        values = np.load(self.checked(self.contract["response"]), mmap_mode="r", allow_pickle=False)
        require(values.shape == self.shape and values.dtype == np.float32, "Invalid response axes/dtype")
        return values

    def arrays(self, split):
        self._check_split(split)
        y = self.response()
        arrays = {name: np.ascontiguousarray(y[np.ix_(split[tf], split[gene])]) for name, tf, gene in (
            ("train_y", "train_tf", "train_gene"), ("b_validation_y", "train_tf", "validation_gene"),
            ("a_validation_y", "validation_tf", "train_gene"),
            ("i_validation_y", "validation_tf", "validation_gene"))}
        require(all(np.isfinite(value).all() for value in arrays.values()), "Non-finite training/validation target")
        tensor = torch.as_tensor(arrays["train_y"], dtype=torch.float64)
        B = tensor.mean(dim=0)
        A = (tensor - B[None, :]).mean(dim=1)
        arrays["B"], arrays["A"] = B.float().numpy(), A.float().numpy()
        return arrays


def write_synthetic_inputs(folder):
    """Write the tutorial's random 10 TF by 10 gene dataset to a new directory."""
    from . import cli
    from .modules import TFRISE
    from .workflow import state_sha256

    folder = cli.new_directory(folder)
    random = np.random.default_rng(711)
    tf = random.normal(size=(10, 3)).astype(np.float32)
    gene = random.normal(size=(10, 4)).astype(np.float32)
    response = random.normal(size=(10, 10)).astype(np.float32)
    params = dict(hidden_dim=5, learning_rate=1e-5, max_epochs=2, patience=1,
                  tf_batch_size=2, gene_batch_size=2, block_size=3)
    torch.manual_seed(0)
    initial = state_sha256(TFRISE(3, 4, 5).state_dict())
    manifest = dict(format="tfrise.mean-response.graphpart5.v1", base_seeds=[0], parameters=params,
                    runtime=dict(python=platform.python_version(), numpy=np.__version__,
                                 torch=str(torch.__version__), cpu_reduction_threads=2),
                    training_cells=[f"cell_{n}" for n in range(7)], initial_state_sha256=initial,
                    tf_names=[f"TF_{n}" for n in range(10)],
                    gene_ids=[f"gene_{n}" for n in range(10)], tf_groups=np.repeat(np.arange(5), 2).tolist(),
                    chromosomes=np.repeat(np.arange(1, 6), 2).astype(str).tolist(), splits={},
                    gene_folds={str(f): dict(train=[str(g + 1) for g in range(5) if g not in (f, (f + 1) % 5)],
                                            valid=[str((f + 1) % 5 + 1)], test=[str(f + 1)]) for f in range(5)})
    for name, value in (("tf_features", tf), ("tss_features", gene), ("response", response)):
        path = folder / (name + ".npy")
        np.save(path, value, allow_pickle=False)
        manifest[name] = dict(path=path.name, **cli.record(path))
    groups = np.asarray(manifest["tf_groups"])
    folds = np.repeat(np.arange(5), 2)
    (folder / "splits").mkdir()
    for assignment in range(20):
        test, validation, train = assignment_groups(assignment, 5)
        for fold in range(5):
            split = dict(assignment=assignment, gene_fold=fold, test_group=test,
                         validation_group=validation, train_groups=list(train),
                         train_tf=np.flatnonzero(np.isin(groups, train)).tolist(),
                         validation_tf=np.flatnonzero(groups == validation).tolist(),
                         test_tf=np.flatnonzero(groups == test).tolist(),
                         train_gene=np.flatnonzero(~np.isin(folds, [fold, (fold + 1) % 5])).tolist(),
                         validation_gene=np.flatnonzero(folds == (fold + 1) % 5).tolist(),
                         test_gene=np.flatnonzero(folds == fold).tolist())
            name = f"{assignment}_{fold}"
            path = folder / "splits" / (name + ".json")
            cli.write_json(path, split)
            manifest["splits"][name] = dict(path="splits/" + path.name, **cli.record(path))
    cli.write_json(folder / "manifest.json", manifest)
    return folder
