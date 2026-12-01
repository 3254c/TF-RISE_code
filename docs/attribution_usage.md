# Sequence attribution

Attribution arithmetic is in `tfrise.saliency`, `tfrise.tf_scoring` and
`tfrise.dna_saliency`. The caller supplies eligible models, sequences and
annotations. Encoder weights are loaded when an encoder is created.

## TF, ordinary seed 0

The caller supplies the four eligible `i` branches in saved assignment order,
the complete physical partner batch and the full protein sequence. A feature
Jacobian can be reused across partner batches:

```python
import numpy as np
from tfrise.saliency import (
    full_length_graph, feature_jacobian, seed0_heads, seed0_signed_maps,
    validate_direct_vjp,
)

# sequence: complete protein string; encoder_directory: local ESM-C files.
# models: four eligible model.dec_tf_tss2i branches, in assignment order.
# partner_features: physical TSS features in the original batch order/shape.
# saved_tf_feature: this TF's float32 row from the frozen training features.
valid = np.array([aa in "ACDEFGHIKLMNPQRSTVWY" for aa in sequence])
feature, one_hot, encoder = full_length_graph(sequence, encoder_directory)
jacobian = feature_jacobian(feature, one_hot, valid)
heads = seed0_heads(models, saved_tf_feature, partner_features)
signed = seed0_signed_maps(heads["cotangent"], jacobian, valid)
check = validate_direct_vjp(feature, one_hot, jacobian, valid, heads["cotangent"][0])
```

Heads are differentiated at the saved training feature. The recomputed encoder
feature supplies the Jacobian and direct-VJP graph. Compare these features and
record their difference: using the recomputed feature for the head changes the
differentiation point when their values differ.

Invalid residues remain NaN in maps. Keep signed pair maps for pair-specific
interpretation. The ordinary whole-TF map takes absolute values per pair and
then averages partners. The Jacobian uses the full sequence and feature graph.
The direct-VJP check compares the reusable Jacobian with direct differentiation.

The TF encoder environment is Python 3.12.12, PyTorch 2.12.0+cu130,
Biohub Transformers 4.57.6 and esm 3.3.0. Use the local ESM-C 6B checkpoint and
tokenizer. The graph fixes float32 precision, disables autocast and TF32, and
uses two CPU threads. Preserve the recorded BLAS/thread environment too.
`encoder_environment()` checks these versions before loading the encoder.
The core training environment is separate from this encoder environment.

## Cross-seed attribution products

```python
from tfrise.tf_scoring import r100_score_maps
maps = r100_score_maps(z, valid)
```

`z` is float64 `[100 seeds, physical partners, full residues]`. Each entry
is the signed attribution at the observed residue, obtained by differentiating
the mean `i` output of the four eligible models for that seed and correcting
the gradients across the 20 amino acids at the position. For each TF–gene pair
and position, the cross-seed attribution score is the mean of the products
of the two signed attributions over all 4,950 distinct seed pairs.
`maps["R100"]` contains these scores, including negative and zero values.
`maps["signed_mean100"]` contains the arithmetic mean of the residue attributions.

Fig. 5a compares these scores between annotated residues and the remaining
residues of the same protein. It averages the pair-level AUROCs over all 6,531 genes for each TF.
Fig. 5b groups genes separately for each TF and gene test fold. The ranking
uses the absolute value of the signed mean `i` prediction across the 100 seeds.
For each annotation, the paper averages pair-level AUROCs over genes within
each quintile, then equally across test folds and finally across TFs.

`compute_seed_maps` calls `iter_seed_heads` and `seed_heads` in 20 blocks of
five seeds. Each block contains 20 `i` branches, ordered by assignment then seed.
`five_seed_heads` is a separate helper for the same five-seed head arithmetic
with descriptive difference records.

## DNA

`dna_saliency.heads.seed_tss_heads(models, tf_features, tss_feature)` returns
signed cotangents and `i` predictions from four eligible `i` heads. Head preparation
uses CPU float32, four threads and the complete TF-group batch.
Select requested rows after that full-batch forward pass to preserve rounding.
`all_tf_cotangents` requires the paper's 510 TFs and 100 seeds.

The encoder accepts a local checkpoint through
`dna_saliency.encoder.Encoder(checkpoint_path, journal)`. Its `prepare_gene` and
`invoke` methods manage the kernels. The caller's journal must supply
`write(**fields)`, `check()` and `timing(name, elapsed_seconds)` for progress,
time-budget checks and timing measurements. The caller also constructs inputs
and selects eligible models and artifacts.

The full DNA input is 1,048,576 bases in reference-genome orientation for both
strands. The central feature uses `embeddings_128bp[:,4094:4098,:]`, cast to
float32 before its four-bin mean. Native parameters stay float32 and trunk
compute/output stay bfloat16. Non-ACGT bases and chromosome padding use zero
one-hot vectors.

The encoder requires H100, JAX/JAXlib 0.10.2,
AlphaGenome 0.7.0 and alphagenome-research 0.3.0. JAX kernels and PyTorch head
preparation run in separate processes with their original precision contexts.
GPU plugins, drivers and local weights are separate prerequisites. Installing
only the listed Python packages is not a verified environment reconstruction.

### GPU execution policy

The shared `Encoder` configures the following policy **before importing
JAX** and verifies it before each invocation:

```text
TFRISE_DNA_RUNTIME_MODE=native
XLA_FLAGS=
JAX_ENABLE_COMPILATION_CACHE=true
```

GPU reductions and compiler choices can produce different rounded values between
repeated runs; bitwise equality is not promised. JAX compilation caching is
enabled. A persistent cache is used only when a cache directory is configured;
the runtime records that directory and does not create one.
The native configuration is fixed to CUDA and x64=false. Conflicting settings,
configuration after JAX has already been imported, and subsequent configuration
changes raise an error. Modes cannot change within a configured process.
Use the installed `tfrise` namespace consistently within a process.

When using the low-level kernel factories directly, configure the same policy
in a fresh process before importing JAX:

```python
from tfrise.dna_saliency.runtime import configure_runtime, verify_runtime
configure_runtime()
import jax
import jax.numpy as jnp
verify_runtime()  # also verify before compiling/executing a native kernel
```

To explicitly request deterministic implementations, set
`TFRISE_DNA_RUNTIME_MODE=deterministic` before starting the process. That mode
requires `XLA_FLAGS=--xla_gpu_exclude_nondeterministic_ops=true` and disables
persistent compilation caching. The runtime sets these values when absent and
rejects conflicting supplied values.
This mode can be slower and produce different rounded values from the default.
It does not promise identical values across GPU architectures or versions.

Runtime metadata records the selected mode and effective settings. Keep results
associated with their code and runtime, and use a new output directory when
changing modes. Check numerical variation and its effect on downstream results
for the workload being studied.

The official AlphaGenome loader uses float32 parameters with bfloat16
compute/output. Changing precision is a separate numerical experiment.

For Fig. 4c, the paper selected the 250 genes with the largest absolute
observed residual responses for each of the 72 TFs matched to HOCOMOCO v14
CORE. Each TF–gene pair contributes its one-hot DNA sequence and the signed
gradients for A, C, G and T in the central 20 kb. At each position, the
gradient for each base is corrected by subtracting the mean across the four
bases. The input to TF-MoDISco is the equal-weight mean of these corrected
gradients over seeds 0–99. The encoder implements this by averaging the
100 seed-specific feature cotangents in float64, casting the mean to float32
and passing it to the signed crop kernel. Gene selection, TF-MoDISco and
Tomtom matching are downstream analyses described in the paper.

The source tests cover numerical fixtures and runtime guards. They do not run
the full encoders or establish bitwise agreement across hardware environments.
