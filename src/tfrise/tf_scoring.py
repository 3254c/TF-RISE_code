"""Signed TF seed products and pair-first region scoring.

The R100 reducer uses fixed float64 seed order and compensated
cross-products, including negative and zero values. Historical R5/R10 and
``oldN`` keys remain available for saved-result compatibility; ordinary new
saliency uses seed zero. R100 is not a signed mean across seeds.
"""

from itertools import combinations

import numpy as np
from scipy.stats import rankdata


def require(value, message):
    if not value:
        raise ValueError(message)


def rowwise_auroc(scores, labels):
    """Rank-sum AUROC including ties; a missing label class gives NaN per row."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    if scores.ndim != 2 or labels.dtype != np.bool_ or labels.shape != (scores.shape[1],):
        raise ValueError("Expected score rows and one matching boolean label axis")
    if not np.isfinite(scores).all():
        raise ValueError("AUROC scores on valid positions must be finite")
    output = np.full(scores.shape[0], np.nan, dtype=np.float64)
    n_idr = int(labels.sum())
    n_nonidr = int(labels.size - n_idr)
    if n_idr and n_nonidr:
        ranks = rankdata(scores, method="average", axis=1)
        output[:] = (ranks[:, labels].sum(axis=1, dtype=np.float64) - n_idr * (n_idr + 1) / 2) / (
            n_idr * n_nonidr
        )
    return output



SEED_COUNTS = (5, 10, 100)
SCORES = tuple(score for n in SEED_COUNTS for score in (f"old{n}", f"R{n}"))
SELECTED_SEEDS = {score: tuple(range(n)) for n in SEED_COUNTS for score in (f"old{n}", f"R{n}")}
PAIR_COUNTS = {f"R{n}": n * (n - 1) // 2 for n in SEED_COUNTS}
SEED_PAIRS = {f"R{n}": tuple(combinations(range(n), 2)) for n in SEED_COUNTS}
IDENTITY_TOLERANCE_EPS = 1024.0
R100_METHOD = "compensated_seed_order_cross_products"


def _validate(Z, valid):
    Z, valid = np.asarray(Z), np.asarray(valid)
    if Z.dtype != np.float64 or Z.ndim != 3 or Z.shape[0] != 100 or min(Z.shape[1:]) < 1:
        raise ValueError("Expected float64 [100 fixed seeds, nonempty genes, full residues]")
    if valid.dtype != np.bool_ or valid.shape != (Z.shape[2],) or not valid.any():
        raise ValueError("Expected nonempty boolean full-length valid-position mask")
    if not np.isfinite(Z[:, :, valid]).all() or not np.isnan(Z[:, :, ~valid]).all():
        raise ValueError("Valid values must be finite; invalid positions must remain NaN")
    return Z, valid


def _compensated_add(total, correction, value):
    adjusted = value - correction
    updated = total + adjusted
    correction = (updated - total) - adjusted
    return updated, correction


def _comparison(candidate, reference, second_moment):
    difference = np.abs(candidate - reference)
    tolerance = IDENTITY_TOLERANCE_EPS * np.finfo(np.float64).eps * second_moment
    scaled = np.zeros_like(difference)
    np.divide(difference, second_moment, out=scaled, where=second_moment > 0)
    passed = bool(np.isfinite(candidate).all() and np.all(difference <= tolerance))
    report = dict(
        passed=passed,
        max_absolute_difference=float(difference.max()),
        max_second_moment_scaled_difference=float(scaled.max()),
        tolerance_in_float64_eps=IDENTITY_TOLERANCE_EPS,
    )
    if not passed:
        raise ArithmeticError("Signed R100 numerical identity audit failed: " + str(report))
    return report


def _r100(z):
    total = np.zeros(z.shape[1:], dtype=np.float64)
    total_correction = np.zeros_like(total)
    cross = np.zeros_like(total)
    cross_correction = np.zeros_like(total)
    underflow = 0
    for seed in range(100):
        product = z[seed] * total
        underflow += int(((z[seed] != 0) & (total != 0) & (product == 0)).sum())
        cross, cross_correction = _compensated_add(cross, cross_correction, product)
        total, total_correction = _compensated_add(total, total_correction, z[seed])
    result = cross / 4950.0
    literal_total = z.sum(axis=0, dtype=np.float64)
    sum_square = np.sum(z * z, axis=0, dtype=np.float64)
    second_moment = sum_square / 100.0
    closed = (literal_total * literal_total - sum_square) / 9900.0
    audit = _comparison(result, closed, second_moment)
    # Fixed positions across the physical chunk, independent of score/annotation.
    positions = np.unique(np.linspace(0, result.size - 1, min(8, result.size), dtype=np.int64))
    probe_genes, probe_residues = np.unravel_index(positions, z.shape[1:])
    probe = z[:, probe_genes, probe_residues]
    direct = np.zeros(len(positions), dtype=np.float64)
    for left, right in SEED_PAIRS["R100"]:
        direct += probe[left] * probe[right]
    direct /= 4950.0
    probe_audit = _comparison(result.reshape(-1)[positions], direct, second_moment.reshape(-1)[positions])
    return result, dict(
        method=R100_METHOD,
        cross_product_underflow_count=underflow,
        sum_square_identity=audit,
        direct_4950_pair_probe=probe_audit,
        direct_probe_flat_positions=positions.tolist(),
    )


def score_maps(Z, valid_position):
    """Score one complete chunk shaped [100 seeds, genes, residues].

    ``oldN = abs(mean(Z[:N]))`` is the ordinary sensitivity comparison;
    ``RN`` is the signed mean of all distinct seed-pair products. The saved
    ``oldN`` keys are retained for file compatibility, not to name an old model.
    """
    Z, valid = _validate(Z, valid_position)
    z = Z[:, :, valid]
    result, diagnostics = {}, {}
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for n in SEED_COUNTS:
            mean = z[:n].mean(axis=0, dtype=np.float64)
            ordinary = np.abs(mean)
            if n < 100:
                R = np.zeros(z.shape[1:], dtype=np.float64)
                underflow = 0
                for left, right in SEED_PAIRS[f"R{n}"]:
                    product = z[left] * z[right]
                    underflow += int(((z[left] != 0) & (z[right] != 0) & (product == 0)).sum())
                    R += product
                R /= PAIR_COUNTS[f"R{n}"]
                audit = dict(
                    method="literal_lexicographic_seed_pairs", product_term_underflow_count=underflow
                )
            else:
                R, audit = _r100(z)
            for score, values in ((f"old{n}", ordinary), (f"R{n}", R)):
                if not np.isfinite(values).all():
                    raise ArithmeticError("Nonfinite saliency: " + score)
                result[score] = np.full(Z.shape[1:], np.nan, dtype=np.float64)
                result[score][:, valid] = values
                diagnostics[score] = dict(
                    negative_pair_position_count=int((values < 0).sum()),
                    zero_pair_position_count=int((values == 0).sum()),
                )
            diagnostics[f"R{n}"].update(audit)
    result["diagnostics"] = diagnostics
    return result


class TFAccumulator:
    """Strict equal-physical-gene scoring for one TF and one condition."""

    def __init__(self, idr, valid, expected_gene_indices, *, metadata=None, annotation_available=True):
        idr, valid, genes = map(np.asarray, (idr, valid, expected_gene_indices))
        if (
            valid.dtype != np.bool_
            or valid.ndim != 1
            or not valid.any()
            or idr.dtype != np.bool_
            or idr.shape != valid.shape
        ):
            raise ValueError("Expected boolean full-residue masks")
        if (
            genes.ndim != 1
            or not genes.size
            or genes.dtype.kind not in "iu"
            or np.any(genes < 0)
            or len(np.unique(genes)) != len(genes)
        ):
            raise ValueError("Expected distinct nonnegative physical genes")
        if type(annotation_available) is not bool:
            raise ValueError("Annotation availability must be explicit boolean")
        self.idr, self.valid, self.genes = idr.copy(), valid.copy(), genes.astype(np.int64, copy=True)
        self.annotation_available = annotation_available
        self.defined = bool(annotation_available and idr[valid].any() and (~idr[valid]).any())
        self.slots = {int(gene): slot for slot, gene in enumerate(self.genes)}
        self.seen = np.zeros(len(genes), dtype=bool)
        self.pair = {s: np.full(len(genes), np.nan, dtype=np.float64) for s in SCORES}
        self.sums = {s: np.zeros(len(valid), dtype=np.float64) for s in SCORES}
        self.metadata = dict(metadata or {})
        self.chunk_count = 0
        self.diagnostics = {
            s: dict(negative_pair_position_count=0, zero_pair_position_count=0) for s in SCORES
        }
        self.identity_maxima = {}

    def add(self, Z, gene_indices):
        genes = np.asarray(gene_indices)
        if (
            genes.ndim != 1
            or not genes.size
            or genes.dtype.kind not in "iu"
            or len(np.unique(genes)) != len(genes)
            or any(int(gene) not in self.slots for gene in genes)
        ):
            raise ValueError("Chunk has duplicated or unplanned genes")
        slots = np.asarray([self.slots[int(gene)] for gene in genes])
        if self.seen[slots].any():
            raise ValueError("A physical gene was already accumulated")
        Z, _ = _validate(Z, self.valid)
        if Z.shape[1] != len(genes):
            raise ValueError("Chunk gene IDs and score axis differ")
        maps = score_maps(Z, self.valid)
        sums, pair = {}, {}
        with np.errstate(over="raise", invalid="raise"):
            for score in SCORES:
                sums[score] = self.sums[score].copy()
                sums[score][self.valid] += maps[score][:, self.valid].sum(axis=0, dtype=np.float64)
                pair[score] = (
                    rowwise_auroc(maps[score][:, self.valid], self.idr[self.valid])
                    if self.defined
                    else np.full(len(genes), np.nan, dtype=np.float64)
                )
        self.sums = sums
        for score in SCORES:
            self.pair[score][slots] = pair[score]
            for key in self.diagnostics[score]:
                self.diagnostics[score][key] += maps["diagnostics"][score][key]
        for name in ("sum_square_identity", "direct_4950_pair_probe"):
            report = maps["diagnostics"]["R100"][name]
            stored = self.identity_maxima.setdefault(
                name,
                dict(
                    passed=True,
                    max_absolute_difference=0.0,
                    max_second_moment_scaled_difference=0.0,
                    tolerance_in_float64_eps=IDENTITY_TOLERANCE_EPS,
                ),
            )
            for key in ("max_absolute_difference", "max_second_moment_scaled_difference"):
                stored[key] = max(stored[key], report[key])
        self.seen[slots] = True
        self.chunk_count += 1
        return maps

    def summarize(self, *, require_complete=True):
        complete, count = bool(self.seen.all()), int(self.seen.sum())
        if require_complete and not complete:
            raise RuntimeError(f"Only {count}/{len(self.genes)} physical genes accumulated")
        metrics = dict(
            complete=complete,
            gene_count=count,
            expected_gene_count=len(self.genes),
            source_seed_count=100,
            seed_counts=list(SEED_COUNTS),
            scores=list(SCORES),
            selected_seeds={s: list(SELECTED_SEEDS[s]) for s in SCORES},
            seed_pair_counts=dict(PAIR_COUNTS),
            one_seed_R_defined=False,
            one_seed_R_calculated=False,
            residue_count=len(self.valid),
            n_valid=int(self.valid.sum()),
            n_idr=int((self.valid & self.idr).sum()),
            n_nonidr=int((self.valid & ~self.idr).sum()),
            annotation_available=self.annotation_available,
            evaluation_defined=self.defined and bool(count),
            annotation_status=(
                "missing" if not self.annotation_available else "defined" if self.defined else "single_class"
            ),
            chunk_count=self.chunk_count,
            negative_R_preserved=True,
            R_absolute_or_clipped=False,
            zero_pairs_in_denominator=True,
            ordinary_definition="abs(mean_seed Z)",
            R100_method=R100_METHOD,
            R100_identity_audits=self.identity_maxima,
            diagnostics=self.diagnostics,
            metadata=dict(self.metadata),
            primary_aggregation="pair AUROC then equal physical genes",
            map_aggregation="gene mean of signed R or absolute seed mean, then AUROC",
        )
        arrays = dict(
            gene_indices=self.genes.copy(),
            gene_present=self.seen.copy(),
            valid_position=self.valid.copy(),
            metapredict_idr=self.idr.copy(),
        )
        for score in SCORES:
            pair = self.pair[score][self.seen]
            mean_map = np.full(len(self.valid), np.nan, dtype=np.float64)
            if count:
                mean_map[self.valid] = self.sums[score][self.valid] / count
            metrics["pair_first_auroc_" + score] = float(pair.mean()) if count else float("nan")
            metrics["map_first_auroc_" + score] = (
                float(rowwise_auroc(mean_map[self.valid][None], self.idr[self.valid])[0])
                if count and self.defined
                else float("nan")
            )
            metrics["pair_auroc_" + score + "_defined_count"] = int(np.isfinite(pair).sum())
            arrays["pair_auroc_" + score] = self.pair[score].copy()
            arrays["gene_mean_" + score] = mean_map
            if score.startswith("R"):
                arrays["signed_gene_mean_" + score] = mean_map.copy()
        return dict(metrics=metrics, arrays=arrays)


def summarize(
    chunks,
    idr,
    valid,
    expected_gene_indices,
    *,
    metadata=None,
    annotation_available=True,
    require_complete=True,
):
    accumulator = TFAccumulator(
        idr, valid, expected_gene_indices, metadata=metadata, annotation_available=annotation_available
    )
    for genes, Z in chunks:
        accumulator.add(Z, genes)
    return accumulator.summarize(require_complete=require_complete)


def r100_score_maps(z, valid):
    """Return the canonical signed R100 and signed mean100 for every pair.

    Input is float64 [100 seeds, physical partners, full residues]. Each seed
    already contains the signed mean of its four eligible assignments. The
    ``old100`` compatibility field is absolute signed mean100, not R100.
    """
    z, valid = np.asarray(z), np.asarray(valid)
    require(z.dtype == np.float64 and z.ndim == 3 and z.shape[0] == 100
            and z.shape[1] > 0 and valid.dtype == np.bool_ and valid.shape == (z.shape[2],)
            and valid.any() and np.isfinite(z[..., valid]).all()
            and np.isnan(z[..., ~valid]).all(), 'Invalid full hundred-seed signed maps')
    values = z[..., valid]
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        r, diagnostic = _r100(values)
        signed_mean = values.mean(axis=0, dtype=np.float64)
    require(np.isfinite(r).all() and np.isfinite(signed_mean).all(), 'Nonfinite R100 maps')
    result = {}
    for name, value in (('old100', np.abs(signed_mean)), ('R100', r), ('signed_mean100', signed_mean)):
        result[name] = np.full(z.shape[1:], np.nan, dtype=np.float64)
        result[name][:, valid] = value
    result['diagnostics'] = dict(diagnostic, seed_pair_count=4950,
        negative_count=int((r < 0).sum()), negative_values_preserved=True)
    return result


class R100MapAccumulator:
    """Accumulate each physical partner once, retaining signed pair maps."""
    def __init__(self, valid, gene_count):
        self.valid = np.asarray(valid)
        require(self.valid.dtype == np.bool_ and self.valid.ndim == 1 and self.valid.any(),
                'Invalid residue mask')
        self.seen = np.zeros(gene_count, dtype=np.bool_)
        self.sums = np.zeros((2, len(valid)), dtype=np.float64)
        self.i_seed = np.full((100, gene_count), np.nan, dtype=np.float32)

    def add_maps(self, genes, r, signed_mean, predicted):
        genes, predicted = np.asarray(genes), np.asarray(predicted)
        require(genes.dtype == np.int64 and genes.ndim == 1 and len(genes) > 0
                and len(np.unique(genes)) == len(genes) and (genes >= 0).all()
                and (genes < len(self.seen)).all() and not self.seen[genes].any(),
                'Genes duplicated, outside the physical universe, or previously accumulated')
        require(r.dtype == signed_mean.dtype == np.float64
                and r.shape == signed_mean.shape == (len(genes), len(self.valid))
                and np.isfinite(r[:, self.valid]).all() and np.isfinite(signed_mean[:, self.valid]).all()
                and np.isnan(r[:, ~self.valid]).all() and np.isnan(signed_mean[:, ~self.valid]).all()
                and predicted.shape == (100, len(genes)) and predicted.dtype == np.float32
                and np.isfinite(predicted).all(), 'Pair map precision, values or axes differ')
        self.sums[0, self.valid] += np.abs(signed_mean[:, self.valid]).sum(axis=0, dtype=np.float64)
        self.sums[1, self.valid] += r[:, self.valid].sum(axis=0, dtype=np.float64)
        self.i_seed[:, genes] = predicted
        self.seen[genes] = True

    def add(self, genes, z, predicted):
        maps = r100_score_maps(z, self.valid)
        self.add_maps(genes, maps['R100'], maps['signed_mean100'], predicted)
        return maps['diagnostics']

    def finish(self):
        require(self.seen.all(), 'All physical genes must be present exactly once')
        mean = np.full(self.sums.shape, np.nan, dtype=np.float64)
        mean[:, self.valid] = self.sums[:, self.valid] / len(self.seen)
        return dict(gene_mean=mean, i_seed=self.i_seed, gene_present=self.seen.copy())
