"""Stream physical TFs in their fixed order without retaining full pair maps.

Head gradients are contracted with the full encoder basis in fixed TF and
seed order. Pair maps are reduced to R100 and region scores.
"""

from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from pathlib import Path
import time
import numpy as np
from .numerics import (
    require,
    r_maps,
    difference,
    save_json,
    gpu_score_function,
    warm_pool,
    identity_comparison,
)
from .constants import (
    BANDS, CONDITIONS, CROP_END, CROP_START, DIMENSION, DISTANCE_BANDS,
    LENGTH, SEEDS, TF_COUNT, TSS_BASE_INDEX,
)
from .class_auroc import CLASSES, evaluate_classes
from .encoder import AUDIT_TFS, GROUP_TFS

CLASS_NAMES = ("all_cCRE",) + CLASSES
COMPACT_CLASSES = ("Non-cCRE",) + CLASS_NAMES


def transpose_bands(value):
    return {name: {band: value[band][name] for band in BANDS} for name in CLASS_NAMES}


def compact_sums(values, codes, valid):
    """Sums of raw final TF-mean scores; empty classes remain zero count."""
    distance = np.abs(np.arange(len(valid)) - TSS_BASE_INDEX)
    sums = np.zeros((5, 10), np.float64)
    counts = np.zeros((5, 10), np.int64)
    for k, (_, lo, hi) in enumerate(DISTANCE_BANDS):
        mask = valid & (distance >= lo) & (distance < hi)
        count = np.bincount(codes[mask], minlength=9)
        total = np.bincount(codes[mask], weights=np.asarray(values)[mask], minlength=9)
        counts[k] = np.r_[count[0], count[1:].sum(), count[1:]]
        sums[k] = np.r_[total[0], total[1:].sum(), total[1:]]
    return sums, counts


def validate_pair_rows(rows, gene):
    require(
        [(r["condition"], r["tf_index"], r["gene_index"]) for r in rows]
        == [(c, t, gene) for c in CONDITIONS for t in range(TF_COUNT)],
        "Pair coverage differs",
    )
    for row in rows:
        require(tuple(row["classes"]) == CLASS_NAMES, "Class coverage/order differs")
        for name in CLASS_NAMES:
            require(tuple(row["classes"][name]) == BANDS, "Distance band coverage/order differs")


def pack_pair_rows(rows):
    result = np.full((3, TF_COUNT, 9, 5), np.nan, np.float64)
    positive = np.zeros((9, 5), np.int64)
    negative = np.zeros((9, 5), np.int64)
    for i, row in enumerate(rows):
        c, t = divmod(i, TF_COUNT)
        for k, name in enumerate(CLASS_NAMES):
            for b, band in enumerate(BANDS):
                value = row["classes"][name][band]
                if i == 0:
                    positive[k, b], negative[k, b] = value["positive"], value["negative"]
                require(
                    (positive[k, b], negative[k, b]) == (value["positive"], value["negative"]),
                    "Pair class counts changed between TFs or conditions",
                )
                if value["auroc"] is not None:
                    result[c, t, k, b] = value["auroc"]
    return dict(
        auroc=result,
        positive=positive,
        negative=negative,
        defined=np.isfinite(result),
        classes=np.asarray(CLASS_NAMES),
        bands=np.asarray(BANDS),
        conditions=np.asarray(CONDITIONS),
    )


def npz(path, **arrays):
    with Path(path).open("xb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())


class Contraction:
    def __init__(self, encoder):
        self.encoder = encoder
        self.jax = encoder.jax
        self.jnp = encoder.jnp
        self.executables = {}
        self.compile_counts = {}
        self.compile_seconds = {}
        self.function = self.jax.jit(gpu_score_function(self.jax, self.jnp))
        self.matmul = self.jax.jit(
            lambda q, d: self.jnp.matmul(q, d, precision=self.jax.lax.Precision.HIGHEST)
        )

    def score(self, q, basis, key):
        require(self.jax.config.x64_enabled, "Contraction requires scoped float64")
        if key not in self.executables:
            tick = time.monotonic()
            self.executables[key] = self.function.lower(q, basis).compile()
            self.compile_counts[key] = self.compile_counts.get(key, 0) + 1
            self.compile_seconds[key] = time.monotonic() - tick
        values = self.executables[key](q, basis)
        self.jax.block_until_ready(values)
        return values

    def multiply(self, q, basis):
        key = f"native_diagnostic_{q.shape[0]}x{basis.shape[1]}"
        if key not in self.executables:
            tick = time.monotonic()
            self.executables[key] = self.matmul.lower(q, basis).compile()
            self.compile_counts[key] = self.compile_counts.get(key, 0) + 1
            self.compile_seconds[key] = time.monotonic() - tick
        value = self.executables[key](q, basis)
        value.block_until_ready()
        return value

    def native_diagnostics(self, basis, direct, identities, q, valid, codes, output, journal):
        """All signed comparisons, plus full100-seed R pairs for available groups."""
        coefficients = np.asarray([q[c, t, s] for c, t, s in identities], np.float64)
        device_q = self.jax.device_put(coefficients)
        # Vectorized sufficient statistics avoid retaining reconstructed maps.
        metrics = np.zeros((len(identities), 8), np.float64)
        passes = np.ones(len(identities), bool)
        lookup = {tuple(row): i for i, row in enumerate(identities)}
        pairs = [
            (c, t) for c in range(3) for t in GROUP_TFS if all((c, t, s) in lookup for s in range(SEEDS))
        ]
        native_r = {(c, t): np.empty(LENGTH, np.float64) for c, t in pairs}
        chunk = 16384 if len(identities) <= 151 else 4096
        for start in range(0, LENGTH, chunk):
            journal.check()
            stop = min(start + chunk, LENGTH)
            mask = valid[start:stop]
            reco = np.asarray(self.multiply(device_q, basis[:, start:stop]))
            ref = np.asarray(direct[:, start:stop], np.float64)
            require(np.isfinite(reco).all() and np.isfinite(ref).all(), "Nonfinite direct/basis comparison")
            a, b = reco[:, mask], ref[:, mask]
            delta = a - b
            metrics[:, 0] = np.maximum(metrics[:, 0], np.max(np.abs(delta), axis=1, initial=0))
            metrics[:, 1] += np.sum(delta * delta, axis=1)
            metrics[:, 2] += np.sum(b * b, axis=1)
            metrics[:, 3] += np.sum(a * a, axis=1)
            metrics[:, 4] += np.sum(a * b, axis=1)
            metrics[:, 5] += np.sum(np.sign(a) != np.sign(b), axis=1)
            metrics[:, 6] += np.sum(a == 0, axis=1)
            metrics[:, 7] += np.sum(b == 0, axis=1)
            passes &= np.all(np.abs(delta) <= 1e-8 + 5e-4 * np.abs(b), axis=1)
            for c, t in pairs:
                native_r[c, t][start:stop] = r_maps(ref[[lookup[c, t, s] for s in range(SEEDS)]])[1]
        rows = []
        for identity, m, passed in zip(identities, metrics, passes):
            c, t, s = identity
            rows.append(
                dict(
                    condition=CONDITIONS[c],
                    tf_index=t,
                    seed=s,
                    max_absolute=m[0],
                    relative_l2=float(np.sqrt(m[1] / m[2])) if m[2] else None,
                    cosine=float(m[4] / np.sqrt(m[2] * m[3])) if m[2] * m[3] else None,
                    sign_disagreement_count=int(m[5]),
                    actual_zero_count=int(m[6]),
                    reference_zero_count=int(m[7]),
                    compared_values=int(valid.sum()),
                    inherited_tf_allclose=bool(passed),
                    inherited_tf_rtol=5e-4,
                    inherited_tf_atol=1e-8,
                    validation_accepted=True,
                    acceptance_reason="documented_rounding_warning_policy_not_numerical_equivalence",
                )
            )
        save_json(output / "signed_basis_native_comparisons.json", rows)
        del device_q, coefficients, reco, ref, a, b, delta
        return native_r

    def compute(
        self,
        basis_path,
        direct_path,
        identities,
        q,
        valid,
        codes,
        crop,
        motif,
        output,
        journal,
        gene,
        feature_alternatives=None,
    ):
        """Contract head gradients with the encoder basis for one gene.

        q has axes [condition, TF, seed, feature]; the saved basis has axes
        [feature, DNA position]. For each TF and condition, z = q @ basis gives
        the 100 signed seed maps, which are reduced to R100 and region scores.
        The native encoder uses float32/bfloat16; this contraction uses float64.
        Full pair maps are streamed; only the selected crops are retained.
        """
        from threadpoolctl import threadpool_limits

        jax = self.jax
        raw = np.load(basis_path, mmap_mode="r", allow_pickle=False)
        require(raw.shape == (DIMENSION, LENGTH) and raw.dtype == np.float32, "Checkpoint basis differs")
        direct = np.load(direct_path, mmap_mode="r", allow_pickle=False)
        require(direct.shape == (len(identities), LENGTH), "Direct audit shape differs")
        with threadpool_limits(limits=1), jax.enable_x64(True):
            tick = time.monotonic()
            host = np.asarray(raw, dtype=np.float64, order="C")
            require(np.isfinite(host).all(), "Nonfinite basis")
            resident = jax.device_put(host, self.encoder.gpu)
            resident.block_until_ready()
            del host
            require(resident.dtype == self.jnp.float64, "Basis float64 truncated")
            journal.timing("basis_float64_upload_seconds", time.monotonic() - tick)
            positions = np.flatnonzero(valid)
            positions = positions[np.linspace(0, len(positions) - 1, 256, dtype=np.int64)]
            probe_host = np.asarray(raw[:, positions], np.float64)
            probe = jax.device_put(probe_host)
            audits = []
            for c in range(3):
                for t in AUDIT_TFS:
                    coefficients = np.asarray(q[c, t], np.float64)
                    actual = [np.asarray(v) for v in self.score(jax.device_put(coefficients), probe, "probe")]
                    z = coefficients @ probe_host
                    ordinary, r, _ = r_maps(z)
                    scale = np.mean(z * z, axis=0)
                    audits.append(
                        dict(
                            condition=CONDITIONS[c],
                            tf_index=t,
                            ordinary=identity_comparison(actual[0], ordinary, np.sqrt(scale)),
                            r100=identity_comparison(actual[1], r, scale),
                        )
                    )
            save_json(output / "algebra_audit.json", audits)
            require(
                all(x[k]["passed"] for x in audits for k in ("ordinary", "r100")),
                "Float64 algebra audit failed",
            )
            del probe, probe_host, z, coefficients, actual
            tick = time.monotonic()
            native_r = self.native_diagnostics(resident, direct, identities, q, valid, codes, output, journal)
            journal.timing("native_diagnostic_contraction_and_CPU_seconds", time.monotonic() - tick)
            del direct, raw
            selected = crop["selected_tf_indices"]
            lookup = {t: i for i, t in enumerate(selected)}
            selected_r = np.empty((3, len(selected), CROP_END - CROP_START), np.float64)
            sums = np.zeros((3, 2, LENGTH), np.float64)
            rows = []
            queue = deque()
            comparisons = []

            def evaluate(score):
                return transpose_bands(evaluate_classes(score, codes, valid))

            def commit():
                c, t, ordinary, r, future = queue.popleft()
                classes = future.result()
                rows.append(dict(gene_index=gene, condition=CONDITIONS[c], tf_index=t, classes=classes))
                np.add(sums[c, 0], ordinary, out=sums[c, 0], where=valid)
                np.add(sums[c, 1], r, out=sums[c, 1], where=valid)
                if t in lookup:
                    selected_r[c, lookup[t]] = r[CROP_START:CROP_END]
                if (c, t) in native_r:
                    reference = native_r.pop((c, t))
                    native_classes = evaluate(reference)
                    comparisons.append(
                        dict(
                            condition=CONDITIONS[c],
                            tf_index=t,
                            r100=difference(r, reference, valid),
                            basis_classes=classes,
                            native_classes=native_classes,
                            native_encoder_equivalence_claim=False,
                        )
                    )

            tick = time.monotonic()
            with ThreadPoolExecutor(max_workers=6) as pool:
                warm_pool(pool, 6)
                for c in range(3):
                    device_q = jax.device_put(np.asarray(q[c], np.float64))
                    device_q.block_until_ready()
                    for t in range(TF_COUNT):
                        journal.check()
                        if len(queue) >= 8:
                            commit()
                        values = self.score(device_q[t], resident, "full")
                        ordinary, r = (np.asarray(v).copy() for v in values[:2])
                        require(np.isfinite(ordinary).all() and np.isfinite(r).all(), "Nonfinite pair scores")
                        ordinary[~valid] = np.nan
                        r[~valid] = np.nan
                        queue.append((c, t, ordinary, r, pool.submit(evaluate, r)))
                        if (t + 1) % 32 == 0:
                            journal.write(stage="pair_stream", condition=CONDITIONS[c], tf_completed=t + 1)
                    while queue:
                        commit()
                    del device_q, values, ordinary, r
            journal.timing("pair_stream_seconds", time.monotonic() - tick)
            validate_pair_rows(rows, gene)
            save_json(output / "pair_auroc.json", rows)
            npz(output / "pair_auroc.npz", **pack_pair_rows(rows))
            save_json(output / "native_R_comparisons.json", comparisons)
            means = sums / TF_COUNT
            means[:, :, ~valid] = np.nan
            npz(
                output / "mean_maps.npz",
                r100=means[:, 1],
                valid=valid,
                class_codes=codes,
                conditions=np.asarray(CONDITIONS),
                gene_index=np.int64(gene),
            )
            mean_rows = [
                dict(gene_index=gene, condition=CONDITIONS[c], classes=evaluate(means[c, 1]))
                for c in range(3)
            ]
            save_json(output / "mean_map_auroc.json", mean_rows)
            rsum = []
            osum = []
            for c in range(3):
                rcount, counts = compact_sums(means[c, 1], codes, valid)
                ordinary_count, _ = compact_sums(means[c, 0], codes, valid)
                rsum.append(rcount)
                osum.append(ordinary_count)
            npz(
                output / "compact_means.npz",
                r100_sum=np.asarray(rsum),
                ordinary_sum=np.asarray(osum),
                counts=counts,
                classes=np.asarray(COMPACT_CLASSES),
                bands=np.asarray(BANDS),
                conditions=np.asarray(CONDITIONS),
            )
            # Alternative head-feature diagnostic uses the same stored D, not an additional direct VJP.
            alternative_rows = []
            for name, alternative in (feature_alternatives or {}).items():
                for c in range(3):
                    for p, t in enumerate(GROUP_TFS):
                        values = self.score(
                            jax.device_put(np.asarray(alternative["q"][c, p], np.float64)), resident, "full"
                        )
                        r = np.asarray(values[1])
                        base_classes = rows[c * TF_COUNT + t]["classes"]
                        baseline_values = self.score(
                            jax.device_put(np.asarray(q[c, t], np.float64)), resident, "full"
                        )
                        baseline_r = np.asarray(baseline_values[1])
                        alternative_rows.append(
                            dict(
                                feature=name,
                                condition=CONDITIONS[c],
                                tf_index=t,
                                q_difference=difference(
                                    alternative["q"][c, p], q[c, t], np.ones(DIMENSION, bool)
                                ),
                                i_difference=difference(
                                    alternative["i_seed"][c, p],
                                    alternative["baseline_i"][c, p],
                                    np.ones(SEEDS, bool),
                                ),
                                r100_difference=difference(r, baseline_r, valid),
                                basis_classes=evaluate(r),
                                frozen_feature_classes=base_classes,
                                full_direct_native_chain_verified=False,
                            )
                        )
            save_json(output / "feature_head_sensitivity.json", alternative_rows)
            del resident, sums, means
            gc.collect()
            journal.write(
                stage="contraction_finished",
                memory=self.encoder.memory(),
                contraction_compile_counts=dict(self.compile_counts),
                contraction_compile_seconds=dict(self.compile_seconds),
            )
        require(not jax.config.x64_enabled, "Float64 context leaked into native context")
        return selected_r
