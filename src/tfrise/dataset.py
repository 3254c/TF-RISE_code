"""Feature axes, response transformation, splits and shuffles within each split."""

import json

import numpy as np
import pandas as pd


class TFRISEDataManager:
    def __init__(
        self,
        tf_feature_path,
        tf_table_path,
        tss_feature_path,
        gene_table_path,
        graphpart_path,
        response_root,
        cell_names,
        gene_id_columns,
    ):
        from anndata.io import read_elem
        import h5py

        tf_table = pd.read_csv(tf_table_path, sep="\t", dtype={"TF": str})
        gene_table = pd.read_csv(gene_table_path, sep="\t", dtype=str)

        self.tf_names = tf_table["TF"].to_numpy(dtype=str)
        self.gene_ids = gene_table["gene_id"].to_numpy(dtype=str)
        self.gene_names = gene_table["gene_name"].to_numpy(dtype=str)
        self.chromosomes = gene_table["chromosome"].to_numpy(dtype=str)
        self.chromosomes = np.asarray(
            [
                chromosome if chromosome.startswith("chr") else "chr" + chromosome
                for chromosome in self.chromosomes
            ],
            dtype=str,
        )
        self.tf_features = np.ascontiguousarray(np.load(tf_feature_path), dtype=np.float32)
        self.tss_features = np.ascontiguousarray(np.load(tss_feature_path), dtype=np.float32)
        if self.tf_features.ndim != 2 or self.tf_features.shape[0] != len(self.tf_names):
            raise ValueError("TF特徴の形がTF軸と一致しません")
        if self.tss_features.ndim != 2 or self.tss_features.shape[0] != len(self.gene_ids):
            raise ValueError("TSS特徴の形が遺伝子軸と一致しません")
        if not np.isfinite(self.tf_features).all():
            raise ValueError("TF特徴に非有限値があります")
        if not np.isfinite(self.tss_features).all():
            raise ValueError("TSS特徴に非有限値があります")

        group_table = pd.read_csv(graphpart_path, sep="\t", usecols=["TF", "fold", "retained"])
        group_table = group_table.loc[group_table["retained"].astype(bool)]
        groups = dict(zip(group_table["TF"].astype(str), group_table["fold"].astype(int)))
        self.tf_groups = np.asarray([groups[tf] for tf in self.tf_names], dtype=np.int64)

        self.cells = {}
        for name in cell_names:
            path = f"{response_root}/{name}/{name}_TF_pseudobulk_mincells11.h5ad"
            with h5py.File(path, "r") as source:
                obs = read_elem(source["obs"])
                var = read_elem(source["var"])
            controls = obs["is_control"].to_numpy(dtype=bool)
            control_row = int(np.flatnonzero(controls)[0])
            source_tf_names = obs["TF"].astype(str).to_numpy()
            tf_lookup = {tf: row for row, tf in enumerate(source_tf_names) if not controls[row]}
            tf_rows = np.asarray([tf_lookup[tf] for tf in self.tf_names], dtype=np.int64)
            gene_id_column = gene_id_columns[name]
            if gene_id_column is None:
                source_gene_ids = var.index.astype(str).to_numpy()
            else:
                source_gene_ids = var[gene_id_column].astype(str).to_numpy()
            source_gene_ids = [normalize_gene_id(gene) for gene in source_gene_ids]
            gene_lookup = {gene: column for column, gene in enumerate(source_gene_ids)}
            gene_columns = np.asarray([gene_lookup[gene] for gene in self.gene_ids], dtype=np.int64)

            self.cells[name] = {
                "path": path,
                "control_row": control_row,
                "tf_rows": tf_rows,
                "gene_columns": gene_columns,
            }

    def make_split(self, assignment, gene_fold, gene_fold_directory, n_tf_groups):
        test_group, validation_group, train_groups = assignment_groups(assignment, n_tf_groups)
        with open(f"{gene_fold_directory}/fold_{gene_fold}.json", encoding="utf-8") as file:
            chromosomes = json.load(file)

        return {
            "assignment": assignment,
            "gene_fold": gene_fold,
            "test_group": test_group,
            "validation_group": validation_group,
            "train_groups": train_groups,
            "train_tf": np.flatnonzero(np.isin(self.tf_groups, train_groups)),
            "validation_tf": np.flatnonzero(self.tf_groups == validation_group),
            "test_tf": np.flatnonzero(self.tf_groups == test_group),
            "train_gene": np.flatnonzero(np.isin(self.chromosomes, chromosomes["train"])),
            "validation_gene": np.flatnonzero(np.isin(self.chromosomes, chromosomes["valid"])),
            "test_gene": np.flatnonzero(np.isin(self.chromosomes, chromosomes["test"])),
        }

    def load_y(self, cell, tf_indices=None, gene_indices=None):
        from anndata.io import sparse_dataset
        import h5py

        source = self.cells[cell]
        if tf_indices is None:
            tf_indices = np.arange(len(self.tf_names))
        if gene_indices is None:
            gene_indices = np.arange(len(self.gene_ids))
        tf_indices = np.asarray(tf_indices, dtype=np.int64)
        gene_indices = np.asarray(gene_indices, dtype=np.int64)

        rows = np.concatenate(([source["control_row"]], source["tf_rows"][tf_indices]))
        columns = source["gene_columns"][gene_indices]
        with h5py.File(source["path"], "r") as file:
            cpm = sparse_dataset(file["layers"]["cpm"])
            values = cpm[rows][:, columns].toarray()

        control = values[0]
        perturbation = values[1:]
        y = np.log2(perturbation + 1.0) - np.log2(control[None, :] + 1.0)
        return np.ascontiguousarray(y, dtype=np.float32)

    def load_y_by_cell(self, tf_indices=None, gene_indices=None):
        return np.stack([self.load_y(cell, tf_indices, gene_indices) for cell in self.cells])

    def mean_y(self, cells, tf_indices=None, gene_indices=None):
        shape = (
            len(self.tf_names) if tf_indices is None else len(tf_indices),
            len(self.gene_ids) if gene_indices is None else len(gene_indices),
        )
        total = np.zeros(shape, dtype=np.float64)
        for cell in cells:
            total += self.load_y(cell, tf_indices, gene_indices).astype(np.float64)
        return np.ascontiguousarray(total / len(cells), dtype=np.float32)

    def condition_features(self, split, condition):
        tf_donors, gene_donors = self.condition_donors(split, condition)
        return {
            "tf": np.ascontiguousarray(self.tf_features[tf_donors], dtype=np.float32),
            "tss": np.ascontiguousarray(self.tss_features[gene_donors], dtype=np.float32),
            "tf_donors": tf_donors,
            "gene_donors": gene_donors,
        }

    def condition_donors(self, split, condition):
        tf_donors = np.arange(len(self.tf_names), dtype=np.int64)
        gene_donors = np.arange(len(self.gene_ids), dtype=np.int64)
        if condition == "tf_shuffle":
            tf_donors = make_derangement(
                len(self.tf_names),
                split["train_tf"],
                split["validation_tf"],
                split["test_tf"],
                split["assignment"],
            )
        elif condition == "tss_shuffle":
            gene_donors = make_derangement(
                len(self.gene_ids),
                split["train_gene"],
                split["validation_gene"],
                split["test_gene"],
                split["gene_fold"],
            )
        elif condition != "real":
            raise ValueError(condition)

        return (tf_donors, gene_donors)


def normalize_gene_id(value):
    return ";".join(part.split(".", 1)[0] for part in str(value).split(";"))


def assignment_groups(assignment, n_tf_groups):
    pairs = [
        (test, validation)
        for test in range(n_tf_groups)
        for validation in range(n_tf_groups)
        if validation != test
    ]
    test, validation = pairs[assignment]
    train = tuple(group for group in range(n_tf_groups) if group not in (test, validation))
    return (test, validation, train)


def make_derangement(length, train, validation, test, seed):
    donors = np.arange(length, dtype=np.int64)
    for number, members in enumerate((train, validation, test)):
        generator = np.random.default_rng(seed + number)
        members = np.asarray(members, dtype=np.int64)
        targets = members[generator.permutation(len(members))]
        donors[targets] = np.roll(targets, 1)
    if np.any(donors == np.arange(length)) or len(np.unique(donors)) != length:
        raise ValueError("固定点なし役割内全単射を作れません")
    return donors
