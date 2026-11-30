"""Persistent official AlphaGenome kernels; one physical DNA sequence at a time."""

from __future__ import annotations

import gc
from importlib.metadata import version
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np

from .constants import DIMENSION, LENGTH
from .numerics import difference, make_native_kernel, require, save_json
from .runtime import configure_runtime, verify_runtime

AUDIT_TFS = (0, 2, 3, 4, 255, 509)
GROUP_TFS = (4, 0, 2, 3)
CROP_START, CROP_END = 514287, 534287


def audit_identities(extended=False):
    rows = [(0, 0, s) for s in range(100)]
    rows += [(c, t, s) for c in range(3) for t in AUDIT_TFS for s in (0, 49, 99) if (c, t) != (0, 0)]
    if extended:
        present = set(rows)
        rows += [
            (c, t, s) for c in range(3) for t in GROUP_TFS for s in range(100) if (c, t, s) not in present
        ]
    require(
        len(rows) == (1218 if extended else 151) and len(set(rows)) == len(rows),
        "Direct native audit identity coverage differs",
    )
    return rows


def make_crop_kernel(jax, jnp, feature):
    @jax.jit
    def kernel(params, state, one_hot, organism, cotangents):
        def f(value):
            return feature(params, state, value, organism)

        _, pullback = jax.vjp(jax.checkpoint(f), one_hot)

        def step(_, q):
            gradient = pullback(q[None])[0][0]
            corrected = gradient - gradient.mean(axis=1, keepdims=True)
            crop = corrected[CROP_START:CROP_END]
            observed = (one_hot[0, CROP_START:CROP_END] * crop).sum(axis=1)
            return None, (crop, observed)

        return jax.lax.scan(step, None, cotangents)[1]

    return kernel


class Encoder:
    """Keep only immutable model state and explicit executables between genes."""

    def __init__(self, checkpoint_path, journal):
        configure_runtime()
        import jax
        import jax.numpy as jnp
        from alphagenome_research.model import dna_model

        runtime_receipt = verify_runtime()
        self.jax, self.jnp = jax, jnp
        require(not jax.config.x64_enabled, "Native precision context must begin x64=false")
        self.gpu = jax.devices("gpu")[0]
        require("H100" in self.gpu.device_kind, "Expected an NVIDIA H100 GPU")
        versions = {n: version(n) for n in ("jax", "jaxlib", "alphagenome", "alphagenome-research", "numpy")}
        require(
            versions["jax"] == versions["jaxlib"] == "0.10.2"
            and versions["alphagenome"] == "0.7.0"
            and versions["alphagenome-research"] == "0.3.0",
            "Frozen native software environment differs",
        )
        checkpoint = str(Path(checkpoint_path).resolve())
        alias = "/.." + checkpoint
        require(Path(checkpoint).is_dir() and os.path.samefile(alias, checkpoint), "Checkpoint alias differs")
        started = time.monotonic()
        with jax.enable_x64(False):
            model = dna_model.create(
                alias,
                organism_settings={
                    dna_model.Organism.HOMO_SAPIENS: dna_model.OrganismSettings(),
                    dna_model.Organism.MUS_MUSCULUS: dna_model.OrganismSettings(),
                },
                device=self.gpu,
            )
            self.params, self.state, self.trunk = model._params, model._state, model._trunk_apply_fn
            self.organism = jax.device_put(
                np.asarray(
                    [dna_model.convert_to_organism_index(dna_model.Organism.HOMO_SAPIENS)], dtype=np.int32
                ),
                self.gpu,
            )
        self.parameter_ids = tuple(id(x) for x in jax.tree_util.tree_leaves(self.params))
        require(
            all(x.dtype == jnp.float32 for x in jax.tree_util.tree_leaves(self.params)),
            "Native model parameter precision differs",
        )
        self.executables = {}
        self.compile_seconds = {}
        self.compile_counts = {}
        self.genes_started = 0

        def feature(params, state, one_hot, organism):
            embeddings = self.trunk(params, state, one_hot, organism)
            return (
                embeddings.embeddings_128bp[:, 4094:4098, :]
                .astype(jnp.float32)
                .mean(axis=1, dtype=jnp.float32)
            )

        self.feature = feature
        self.native_function = make_native_kernel(jax, jnp, feature)
        self.crop_function = make_crop_kernel(jax, jnp, feature)

        @jax.jit
        def forward(params, state, one_hot, organism):
            embeddings = self.trunk(params, state, one_hot, organism)
            center = embeddings.embeddings_128bp[:, 4094:4098, :].astype(jnp.float32)
            return center, center.mean(axis=1, dtype=jnp.float32)

        self.forward_function = forward
        self.provenance = dict(
            versions=versions,
            python=platform.python_version(),
            gpu_kind=self.gpu.device_kind,
            native_jax_x64=False,
            native_precision="params=float32, compute=bfloat16, output=bfloat16",
            checkpoint_path=checkpoint,
            encoder_restore_seconds=time.monotonic() - started,
            runtime=runtime_receipt,
        )
        journal.write(stage="encoder_ready", **self.provenance)

    def memory(self):
        current = None
        status = Path("/proc/self/status")
        if status.exists():
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    current = int(line.split()[1])
        return dict(
            host_current_rss_kib=current,
            host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=self.gpu.memory_stats(),
            compilation_counts=dict(self.compile_counts),
            compilation_seconds=dict(self.compile_seconds),
            genes_started=self.genes_started,
            parameter_object_ids_unchanged=self.parameter_ids
            == tuple(id(x) for x in self.jax.tree_util.tree_leaves(self.params)),
        )

    def invoke(self, kind, one_hot, vectors=None):
        jax = self.jax
        with jax.enable_x64(False):
            verify_runtime()
            arguments = (self.params, self.state, one_hot, self.organism)
            if vectors is not None:
                require(
                    vectors.shape == (8, DIMENSION) and vectors.dtype == np.float32,
                    "Native block contract differs",
                )
                arguments += (jax.device_put(vectors, self.gpu),)
            if kind not in self.executables:
                function = dict(
                    native=self.native_function, crop=self.crop_function, forward=self.forward_function
                )[kind]
                tick = time.monotonic()
                self.executables[kind] = function.lower(*arguments).compile()
                self.compile_seconds[kind] = time.monotonic() - tick
                self.compile_counts[kind] = self.compile_counts.get(kind, 0) + 1
            result = self.executables[kind](*arguments)
            jax.block_until_ready(result)
            return result

    def prepare_gene(
        self,
        one_hot,
        saved_feature,
        saved_center,
        q,
        motif_tfs,
        output,
        journal,
        extended=False,
        reuse=None,
        isolated_check=False,
        basis_ready=None,
    ):
        """Return paths to restartable basis/direct maps; final pair maps are not retained."""
        self.genes_started += 1
        require(
            self.memory()["parameter_object_ids_unchanged"], "Cached encoder parameter identities changed"
        )
        jax = self.jax
        with jax.enable_x64(False):
            device_input = jax.device_put(one_hot[None], self.gpu)
        identities = audit_identities(extended)
        metadata = dict(
            identities=identities,
            physical_tf_indices=True,
            extended=extended,
            actual_map_count=len(identities),
            padded_directions=((len(identities) + 7) // 8) * 8,
        )
        save_json(output / "native_audit_identities.json", metadata)
        probe = np.eye(DIMENSION, dtype=np.float32)[:8]
        feature, first = self.invoke("native", device_input, probe)
        f1 = np.asarray(feature[0]).copy()
        np.save(output / "native_feature.npy", f1, allow_pickle=False)
        np.save(output / "frozen_feature.npy", saved_feature, allow_pickle=False)
        diagnostics = dict(
            feature_vs_training=difference(f1, saved_feature, np.ones(DIMENSION, bool)),
            native_encoder_equivalence_claim=False,
            numerical_differences_are_diagnostics=True,
        )
        if isolated_check:
            isolated_started = time.monotonic()
            with jax.enable_x64(False):
                independent = make_native_kernel(jax, self.jnp, self.feature)
                args = (self.params, self.state, device_input, self.organism, jax.device_put(probe, self.gpu))
                started = time.monotonic()
                isolated = independent.lower(*args).compile()
                self.compile_counts["isolated_native_reference"] = (
                    self.compile_counts.get("isolated_native_reference", 0) + 1
                )
                self.compile_seconds["isolated_native_reference"] = time.monotonic() - started
                second_feature, second = isolated(*args)
                jax.block_until_ready((second_feature, second))
                diagnostics["isolated_vs_persistent_feature"] = difference(
                    np.asarray(second_feature[0]), f1, np.ones(DIMENSION, bool)
                )
                diagnostics["isolated_vs_persistent_maps"] = difference(
                    np.asarray(second), np.asarray(first), one_hot.sum(axis=1).astype(bool)
                )
                del independent, isolated, args, second, second_feature
            journal.timing("isolated_native_reference_seconds", time.monotonic() - isolated_started)
        del feature, first
        if extended:
            forward_started = time.monotonic()
            center, forward = self.invoke("forward", device_input)
            center, forward = np.asarray(center[0]).copy(), np.asarray(forward[0]).copy()
            np.savez(
                output / "forward_features.npz",
                frozen_center=saved_center,
                forward_center=center,
                frozen_feature=saved_feature,
                forward_feature=forward,
                native_feature=f1,
            )
            diagnostics.update(
                forward_vs_training=difference(forward, saved_feature, np.ones(DIMENSION, bool)),
                native_vs_forward=difference(f1, forward, np.ones(DIMENSION, bool)),
                forward_center_vs_saved=difference(center, saved_center, np.ones(DIMENSION, bool)),
                saved_pool_bitwise=bool(
                    np.array_equal(
                        (
                            ((saved_center[0] + saved_center[2]) + (saved_center[1] + saved_center[3]))
                            * np.float32(0.25)
                        ).view(np.uint32),
                        saved_feature.view(np.uint32),
                    )
                ),
                forward_pool_bitwise=bool(
                    np.array_equal(
                        (((center[0] + center[2]) + (center[1] + center[3])) * np.float32(0.25)).view(
                            np.uint32
                        ),
                        forward.view(np.uint32),
                    )
                ),
            )
            for name, a, b in [
                ("forward_vs_training", forward, saved_feature),
                ("native_vs_forward", f1, forward),
            ]:
                diagnostics[name]["bitwise_equal"] = bool(
                    np.array_equal(a.view(np.uint32), b.view(np.uint32))
                )
            journal.timing(
                "standalone_forward_compile_execute_save_seconds", time.monotonic() - forward_started
            )
        save_json(output / "feature_diagnostics.json", diagnostics)
        basis_path = output / "basis_observed.npy"
        direct_path = output / "native_audit.npy"
        if reuse is None:
            basis = np.lib.format.open_memmap(
                basis_path, mode="w+", dtype=np.float32, shape=(DIMENSION, LENGTH)
            )
            tick = time.monotonic()
            for start in range(0, DIMENSION, 8):
                journal.check()
                vectors = np.zeros((8, DIMENSION), np.float32)
                vectors[np.arange(8), np.arange(start, start + 8)] = 1
                _, maps = self.invoke("native", device_input, vectors)
                host = np.asarray(maps)
                require(host.dtype == np.float32 and np.isfinite(host).all(), "Native basis values differ")
                basis[start : start + 8] = host
                if (start + 8) % 64 == 0:
                    basis.flush()
                    journal.write(stage="basis", basis_directions_completed=start + 8)
                del maps, host
            basis.flush()
            del basis
            journal.timing("basis_seconds", time.monotonic() - tick)
        else:
            basis_path = Path(reuse)
            journal.write(stage="basis_reused", basis_path=str(basis_path))
        if basis_ready is not None:
            basis_ready(basis_path)
        direct = np.lib.format.open_memmap(
            direct_path, mode="w+", dtype=np.float32, shape=(len(identities), LENGTH)
        )
        tick = time.monotonic()
        for start in range(0, len(identities), 8):
            journal.check()
            current = identities[start : start + 8]
            vectors = np.zeros((8, DIMENSION), np.float32)
            vectors[: len(current)] = [q[c, t, s] for c, t, s in current]
            _, maps = self.invoke("native", device_input, vectors)
            host = np.asarray(maps)[: len(current)]
            require(np.isfinite(host).all(), "Nonfinite direct native audit")
            direct[start : start + len(current)] = host
            direct.flush()
            journal.write(stage="native_audit", native_rows_completed=start + len(current))
            del maps, host
        del direct
        journal.timing("direct_native_seconds", time.monotonic() - tick)
        motif_tfs = np.asarray(motif_tfs, dtype=np.int64)
        exact_mean_q = q[:, motif_tfs].mean(axis=2, dtype=np.float64)
        mean_q = np.asarray(exact_mean_q, dtype=np.float32)
        hypothetical = np.zeros((3, len(motif_tfs), CROP_END - CROP_START, 4), np.float32)
        observed = np.zeros(hypothetical.shape[:-1], np.float32)
        crop_diagnostics = []
        tick = time.monotonic()
        for c in range(3):
            for start in range(0, len(motif_tfs), 8):
                journal.check()
                size = min(8, len(motif_tfs) - start)
                vectors = np.zeros((8, DIMENSION), np.float32)
                vectors[:size] = mean_q[c, start : start + size]
                hyp, obs = self.invoke("crop", device_input, vectors)
                hypothetical[c, start : start + size] = np.asarray(hyp)[:size]
                observed[c, start : start + size] = np.asarray(obs)[:size]
                if start == 0:
                    _, full = self.invoke("native", device_input, vectors)
                    crop_diagnostics.append(
                        dict(
                            condition=c,
                            observed_vs_native=difference(
                                np.asarray(obs)[:size],
                                np.asarray(full)[:size, CROP_START:CROP_END],
                                one_hot[CROP_START:CROP_END].sum(axis=1).astype(bool),
                            ),
                        )
                    )
                    del full
                del hyp, obs
        journal.timing("motif_native_seconds", time.monotonic() - tick)
        valid_crop = one_hot[CROP_START:CROP_END].sum(axis=1).astype(bool)
        hypothetical[:, :, ~valid_crop, :] = 0
        observed[:, :, ~valid_crop] = 0
        require(
            np.isfinite(hypothetical).all() and np.isfinite(observed).all(), "Nonfinite signed motif crop"
        )
        require(
            np.allclose(
                observed,
                (hypothetical * one_hot[None, None, CROP_START:CROP_END]).sum(axis=-1),
                rtol=0,
                atol=0,
            ),
            "Observed motif attribution differs from its hypothetical channels",
        )
        save_json(output / "motif_native_diagnostics.json", crop_diagnostics)
        del device_input
        gc.collect()
        journal.write(stage="native_finished", memory=self.memory())
        return (
            basis_path,
            direct_path,
            identities,
            dict(
                hypothetical=hypothetical,
                observed=observed,
                mean_q=mean_q,
                mean_q_float64=exact_mean_q,
                mean_q_casting=np.asarray(
                    "signed mean_seed of float32 seed-internal four-head q; float64 mean then native float32 cast"
                ),
            ),
            f1,
        )
