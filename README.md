# TF-RISE

This repository accompanies [*Paired protein and regulatory DNA sequences predict TF perturbation responses shared across cellular contexts*](https://www.biorxiv.org/content/10.64898/2026.11.29.770097v1).

TF-RISE predicts the shared transcriptional response to CRISPRi perturbation
from the TF protein sequence and DNA surrounding each gene's transcription
start site (TSS). After Mixscale filtering, 510 TFs retained at least 11
perturbed cells in each of seven cellular contexts. For each TF and each of
6,531 genes, the response is the equal-weight mean of
`log2(perturbation CPM + 1) - log2(control CPM + 1)` across those contexts.

The model learns a gene-specific term (b), a TF-specific term (a) and a
pair-dependent term (i), in that order. The interaction uses the elementwise
product of projected ESM-C 6B protein and AlphaGenome DNA features. Prediction
performance in Figs. 2, 3 and S1–S3 is evaluated at seed 0. For a held-out TF
and gene in Fig. 2, the prediction averages b + a + i over the four models
sharing that test pair in the five-group GraphPart and chromosome splits.

## Installation

The prepared paper data require **Python 3.13.12, PyTorch 2.12.0+cu130 and
NumPy 2.4.6**. The CLI checks these exact versions, including on CPU.
The package metadata permits Python >=3.11 for the separate encoder
environments described in the [attribution guide](docs/attribution_usage.md).

Start a separate environment with an existing Python 3.13.12 interpreter:

```bash
python3.13 -c 'import platform; assert platform.python_version() == "3.13.12"'
python3.13 -m venv .venv
. .venv/bin/activate
```

Install the PyTorch **2.12.0+cu130** build before the following commands.
The matching wheel and CUDA driver must be supplied separately. A complete
environment lock is not included; `torch==2.12.0` alone does not select this
CUDA build.

```bash
python -c 'import torch; assert str(torch.__version__) == "2.12.0+cu130"'
python -m pip install -e '.[test]'
python -c 'import numpy; assert numpy.__version__ == "2.4.6"'
python -m tfrise --help
```

For an existing environment with these dependencies, use
`python -m pip install --no-deps -e .`. Cross-device bitwise equivalence has not
been established.

## Experiment 1 tutorial

[experiment1_seed0.ipynb](experiment1_seed0.ipynb) uses the bundled real data to
train and predict all 100 fixed splits with seed 0 and real TF–gene correspondence.
It then draws Fig. 2b and the real-condition column of Fig. 2c, including the
25 block scores and pooled metrics. For a redraw from the frozen seed-0 prediction, set `RETRAIN = False` in the first code cell. The original training parameters are retained.
Install the notebook dependencies with `python -m pip install -e '.[tutorial]'`
in the environment above, then open it with `jupyter notebook experiment1_seed0.ipynb`.

### Run the synthetic example

In the first notebook cell, set `SYNTHETIC = True`, keep `RETRAIN = True` and
run all cells. Use `DEVICE = "cuda:0"` for an NVIDIA GPU or `DEVICE = "cpu"` for
CPU. The example generates random features and responses for 10 TFs and 10
genes, trains all 100 splits at seed 0, and plots the pooled predictions and
25 block scores. It uses no pretrained embeddings. The resulting plots
illustrate the workflow and have different values from Fig. 2 in the paper.

The example writes its inputs, models, predictions and figures under
`runs/experiment1_seed0_synthetic/`. To redraw its plots after training,
keep `SYNTHETIC = True` and set `RETRAIN = False`. To train again, choose a
fresh `RUN` directory.

## Prepared inputs

```text
manifest.json       identifier order, settings, runtime and input checksums
response.npy        float32 [TF, gene], seven-cell mean perturbation response
tf_features.npy     float32 [TF, feature], ESM-C 6B
tss_features.npy    float32 [gene, feature], AlphaGenome
tfs.tsv, genes.tsv  named axes, per-line TF cell counts and TSS metadata
splits/*.json       20 TF assignments × 5 chromosome folds
reference.json      checksum and provenance of the frozen seed-0 test prediction
reference/test.npy  real-condition total prediction, averaged across four eligible heads
```

The source-and-data release includes the prepared paper inputs in `./data`.
Run the examples from this directory with `--data ./data`.
The manifest records the original teacher/feature source contract, the five-group TF partition and the five-group ordered axes. The reference receipt records the training-source contract of the frozen seed-0 prediction. The arrays and fixed splits are used as saved. Training uses their
train/validation rectangles; prediction reads only features, and evaluation
reads the full response after validating completed predictions.
The Python wheel contains code only. Its data and model inputs must be supplied
separately; the installed package does not download or generate them.

Prediction requires a compatible seed-0 checkpoint supplied separately or trained
with the commands below. An unknown-TF × unknown-gene ensemble needs all 100 fixed
splits.

### Data sources and terms of use

For `data/response.npy`, we applied Mixscale filtering, calculated the perturbed-minus-control log2(CPM + 1) response in each of seven cellular contexts and averaged the seven responses with equal weight. The cell counts in `data/tfs.tsv` also come from these filtered datasets.

- K562 and RPE1 come from Replogle et al. [Dataset](https://doi.org/10.25452/figshare.plus.20029387) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- HepG2 and Jurkat come from Nadig et al. [GEO series GSE264667](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667)
- KOLF2.1J comes from Nourreddine et al. [Dataset](https://doi.org/10.25452/figshare.plus.27261219) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- HCT116 and HEK293T come from Huang et al. The X-Atlas/Orion contribution to the processed response and cell-count tables is distributed under CC BY-NC-SA 4.0. [Dataset](https://doi.org/10.25452/figshare.plus.29190726) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

`data/tf_features.npy` contains protein embeddings generated with Biohub's ESM-C 6B. [Model card](https://huggingface.co/biohub/ESMC-6B/tree/45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a)

**AlphaGenome output terms.** Use of the AlphaGenome-derived material in this release is subject to the AlphaGenome Output Terms of Use. We generated the embeddings in `data/tss_features.npy` on 31 July 2026 using the downloaded model parameters. We extracted the four central 128-bp bins from each TSS-centered sequence, converted them to float32 and averaged them. TF-RISE used these features to produce the predictions in `data/reference/test.npy`. [AlphaGenome Output Terms of Use](https://deepmind.google.com/science/alphagenome/output-terms) · [AlphaGenome Model Parameters Terms of Use](https://storage.googleapis.com/alphagenome/terms/AlphaGenome-Model-Terms-of-Use.pdf)

## Train and predict

`workflow.fit_split` and `workflow.predict_split` implement training and
prediction. Checkpoints retain the data identity, split, seed and model settings
for compatibility checks. Use new output directories:

```bash
python -m tfrise train --data ./data --assignment 0 --fold 0 \
  --condition real --device cuda:0 --output /path/to/models/assignment_00_fold_0
python -m tfrise predict --data ./data \
  --checkpoint /path/to/models/assignment_00_fold_0/checkpoint.pt \
  --device cuda:0 --output /path/to/predictions/assignment_00_fold_0
```

Repeat for assignments 0–19 and folds 0–4, retaining seed 0. Optional
`tf_shuffle` and `tss_shuffle` conditions use the saved role-local donors;
use separate output trees for each condition. Predictions contain b, a and
total for four train/test TF/gene scopes, including original known-side B/A.
After all 100 split predictions for one condition:

```bash
python -m tfrise aggregate --data ./data --runs /path/to/predictions \
  --condition real --output /path/to/ensemble
python -m tfrise evaluate --data ./data --predictions /path/to/ensemble \
  --output /path/to/evaluation
```

Aggregation retains assignment/fold order, float32 b+a, float64 accumulation
and final float32 conversion. Evaluation uses the original raw metrics and DC25.
Runtime/artifact mismatches fail; existing output directories are not overwritten.
Each command writes `metadata.json` alongside its numerical outputs.

## Sequence attribution

The scientific code for both sequence sides is under `src/tfrise`:

| Module | Calculation |
|---|---|
| `saliency` | Full-length ESM-C graph, simplex correction, Jacobian and head gradients |
| `tf_scoring` | Compensated R100 reduction and pair-first evaluation |
| `dna_saliency.heads` | Signed average of four eligible i-branch head gradients |
| `dna_saliency.runtime` | Native GPU setup and runtime verification, with an explicit deterministic option |
| `dna_saliency.encoder` | Native full-length AlphaGenome forward/VJP and signed crops |
| `dna_saliency.numerics`, `contraction` | Native kernels, ordered contractions and R100 |

The paper calculates attributions for the i branch using the correct TF and
TSS sequence assignments. Within each seed, it averages the four eligible
models' i outputs for each held-out TF–gene pair. Three quantities are used
across Figs. 4 and 5.

- **Figs. 4a, 4b, 4d and 5** use R100. At each position of each TF–gene pair,
  R100 is the mean of the 4,950 products of signed observed-letter attributions
  from distinct pairs of training seeds (0–99). The calculation retains
  negative and zero values and precedes any averaging over partner sequences.
- **Fig. 4c** uses the signed, simplex-corrected gradients for A, C, G and T,
  averaged across seeds 0–99. TF-MoDISco takes these four channels and the
  one-hot DNA sequence from the 20-kb window centered on each selected TSS.
- **Fig. 5b** ranks genes within each TF and gene test fold by the absolute
  value of the signed mean i prediction across seeds 0–99. It reports
  R100-based AUROCs by quintile for each of the five protein annotations.

Attribution requires full sequences, local encoder weights, eligible trained
heads and the encoder environments in the [attribution guide](docs/attribution_usage.md).
DNA execution requires H100 and the specified JAX/AlphaGenome environment.
Install `threadpoolctl==3.6.0` for DNA R100 contraction with
`python -m pip install -e '.[dna-contraction]'` in that environment.
DNA runs default to XLA GPU execution with no added XLA flags.
Repeated gradients are not guaranteed to be bitwise identical. An explicit
deterministic mode is available; it can be slower and change rounded values.
Keep results associated with the runtime that produced them.
Large attribution results are not included in the source package.

## Verification

```bash
python -m pytest tests -q
```

The tests cover input validation, the command-line workflow, CPU training and
attribution fixtures, and runtime guards. Full encoder execution requires the
hardware, weights and environments described in the attribution guide.

## License

The TF-RISE source code is distributed under the [MIT License](LICENSE).
