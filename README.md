# TF-RISE

[![Zenodo DOI 10.5281/zenodo.24967493](https://zenodo.org/badge/DOI/10.5281/zenodo.24967493.svg)](https://doi.org/10.5281/zenodo.24967493)

[*Paired protein and regulatory DNA sequences predict TF perturbation responses shared across cellular contexts*](https://www.biorxiv.org/content/10.64898/2026.11.29.770097v1).

TF-RISE predicts the shared transcriptional response to CRISPRi perturbation directly from a transcription factor's protein sequence and the regulatory DNA surrounding each target gene's transcription start site (TSS). After Mixscale filtering across seven cellular contexts, our dataset retains 510 TFs with at least 11 perturbed cells per context. For each TF and each of the 6,531 target genes, we define the shared response as the equal-weight mean of `log2(perturbation CPM + 1) - log2(control CPM + 1)` across all seven contexts.

The model sequentially learns a gene-specific term (`b`), a TF-specific term (`a`), and a pair-dependent interaction term (`i`) driven by the elementwise product of projected ESM-C 6B protein embeddings and AlphaGenome DNA features. All prediction benchmarks in Figs. 2, 3, and S1–S3 are evaluated at seed 0. For each held-out TF–gene pair in Fig. 2, the final prediction averages `b + a + i` across the four models that share that test pair under our five-group GraphPart and chromosome splits.

## Installation

Reproducing the results on the prepared paper data requires **Python 3.13.12**, **PyTorch 2.12.0+cu130**, and **NumPy 2.4.6**. Because the CLI strictly enforces these exact versions (even on CPU), we recommend setting up a dedicated virtual environment with an existing Python 3.13.12 interpreter:

```bash
python3.13 -c 'import platform; assert platform.python_version() == "3.13.12"'
python3.13 -m venv .venv
. .venv/bin/activate
```

Note: While `pyproject.toml` permits `Python >=3.11`, this broader range is only intended for the separate encoder environments described in the [attribution guide](docs/attribution_usage.md).

Before installing tfrise, install the 2.12.0+cu130 build of PyTorch using the matching wheel and CUDA driver for your system (a full environment lockfile is not included, and plain `torch==2.12.0` will not select this CUDA build automatically):

```bash
python -c 'import torch; assert str(torch.__version__) == "2.12.0+cu130"'
python -m pip install -e '.[test]'
python -c 'import numpy; assert numpy.__version__ == "2.4.6"'
python -m tfrise --help
```

If you already have an environment with these exact dependencies installed, you can install the package without modifying them via `python -m pip install --no-deps -e .`. Note that cross-device bitwise equivalence has not been established.

## Quickstart & Experiment 1 Tutorial

The notebook [experiment1_seed0.ipynb](experiment1_seed0.ipynb) walks through training and predicting across all 100 fixed splits (seed 0, real TF–gene correspondence) using the bundled dataset, and reproduces Fig. 2b along with the real-condition column of Fig. 2c (including the 25 block scores and pooled metrics).

To run the notebook, install the tutorial extras in the environment above and launch Jupyter:

```bash
python -m pip install -e '.[tutorial]'
jupyter notebook experiment1_seed0.ipynb
```

- Redrawing without retraining: Set `RETRAIN = False` in the first code cell to plot directly from the frozen seed-0 predictions while keeping the original training parameters intact.
- Running a lightweight synthetic example: If you want to test the pipeline without pretrained embeddings, set `SYNTHETIC = True` and `RETRAIN = True` in the first cell (with `DEVICE = "cuda:0"` or `"cpu"`), then run all cells. This generates random features and responses for 10 TFs and 10 genes, trains all 100 splits at seed 0, and writes all inputs, checkpoints, predictions, and plots under `runs/experiment1_seed0_synthetic/`. To redraw the synthetic plots afterward, set `RETRAIN = False`; to run a fresh synthetic training pass, point `RUN` to a new directory. (Since inputs are random, plot values will naturally differ from Fig. 2.)

## Prepared Inputs

The source-and-data archive includes the prepared paper inputs under `./data` (pass `--data ./data` when running CLI commands from the repository root):

```text
manifest.json       identifier order, settings, runtime, and input checksums
response.npy        float32 [TF, gene], seven-context mean perturbation response
tf_features.npy     float32 [TF, feature], ESM-C 6B embeddings
tss_features.npy    float32 [gene, feature], AlphaGenome embeddings
tfs.tsv, genes.tsv  named axes, per-line TF cell counts, and TSS metadata
splits/*.json       20 TF assignments × 5 chromosome folds
reference.json      checksum and provenance of the frozen seed-0 test prediction
reference/test.npy  real-condition total prediction, averaged across four eligible heads
```

All arrays and fixed splits are consumed directly as saved:

- `manifest.json` records the original teacher/feature source contract, the five-group TF partition, and the ordered five-group axes, while `reference.json` logs the training provenance for the frozen seed-0 predictions.
- During execution, `train` reads only the train/validation rectangles, `predict` reads only the sequence features, and `evaluate` loads the full response matrix only after verifying that all expected predictions are complete.
- Wheel installations: Building or installing the Python wheel packages the code only—it does not bundle, download, or generate `./data` or model checkpoints, which must be provided separately. Running predictions requires a compatible seed-0 checkpoint (either supplied externally or trained below), and assembling the full unknown-TF × unknown-gene ensemble requires all 100 fixed splits.

## Data Sources and Terms of Use

To build `data/response.npy` (and the per-line cell counts in `data/tfs.tsv`), we applied Mixscale filtering to seven CRISPRi single-cell datasets, computed the perturbed-minus-control log2(CPM + 1) response within each cellular context, and averaged across contexts with equal weight:

- K562 and RPE1: Replogle et al. ([Dataset](https://doi.org/10.25452/figshare.plus.20029387) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- HepG2 and Jurkat: Nadig et al. ([GEO: GSE264667](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667))
- KOLF2.1J: Nourreddine et al. ([Dataset](https://doi.org/10.25452/figshare.plus.27261219) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- HCT116 and HEK293T: Huang et al. The X-Atlas/Orion contribution to our processed response and cell-count tables is distributed under CC BY-NC-SA 4.0 ([Dataset](https://doi.org/10.25452/figshare.plus.29190726) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)).

Sequence embeddings were generated as follows:

- Protein features (`data/tf_features.npy`): Generated with Biohub's ESM-C 6B ([Model card](https://huggingface.co/biohub/ESMC-6B/tree/45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a)).
- DNA features (`data/tss_features.npy`) & AlphaGenome terms: Generated on 31 July 2026 using downloaded AlphaGenome model parameters by extracting the four central 128-bp bins from each TSS-centered sequence, casting to float32, and averaging them. These embeddings were also used to produce `data/reference/test.npy`. Use of any AlphaGenome-derived material in this release is subject to the [AlphaGenome Output Terms of Use](https://deepmind.google.com/science/alphagenome/output-terms) (see also the [AlphaGenome Model Parameters Terms of Use](https://storage.googleapis.com/alphagenome/terms/AlphaGenome-Model-Terms-of-Use.pdf)).

## Training and Prediction via CLI

Training and inference are implemented in `workflow.fit_split` and `workflow.predict_split`. Each checkpoint stores the data checksums, split index, random seed, and model hyperparameters for strict compatibility verification, and CLI commands will refuse to overwrite existing output directories or proceed on runtime/artifact mismatches (writing a `metadata.json` receipt alongside all numerical outputs).

To train and predict a single split:

```bash
python -m tfrise train --data ./data --assignment 0 --fold 0 \
  --condition real --device cuda:0 --output /path/to/models/assignment_00_fold_0
```

```bash
python -m tfrise predict --data ./data \
  --checkpoint /path/to/models/assignment_00_fold_0/checkpoint.pt \
  --device cuda:0 --output /path/to/predictions/assignment_00_fold_0
```

Repeat this across assignments 0–19 and folds 0–4 at seed 0. (If running the optional `tf_shuffle` or `tss_shuffle` control conditions, which draw from the saved role-local donors, keep each condition in its own output tree.) Split-level predictions store `b`, `a`, and `total` across all four train/test TF/gene scopes, preserving the original known-side `B` and `A` estimates.

Once all 100 splits for a condition have finished, aggregate the ensemble and run evaluation:

```bash
python -m tfrise aggregate --data ./data --runs /path/to/predictions \
  --condition real --output /path/to/ensemble
```

```bash
python -m tfrise evaluate --data ./data --predictions /path/to/ensemble \
  --output /path/to/evaluation
```

`aggregate` preserves assignment and fold order. It computes `b + a` in float32, accumulates in float64, and casts the final ensemble back to float32.

`evaluate` reports raw and residual metrics. For the pooled residual Pearson *r* and *R*² in Fig. 2d, it removes average TF and gene effects separately from the observed responses and total predictions within each of the 25 test sets, then calculates the metrics across all held-out pairs.

## Sequence Attribution

Attribution routines for both protein and DNA encoders live under `src/tfrise`:

| Module | Role |
| --- | --- |
| `saliency` | Full-length ESM-C graph, simplex correction, Jacobian, and head gradients |
| `tf_scoring` | Compensated cross-seed product reduction and pair-first evaluation |
| `dna_saliency.heads` | Signed average of the four eligible i-branch head gradients |
| `dna_saliency.runtime` | Native GPU setup and runtime verification (with optional deterministic mode) |
| `dna_saliency.encoder` | Native full-length AlphaGenome forward/VJP passes and signed crops |
| `dna_saliency.numerics`, `contraction` | Native kernels, ordered contractions, and cross-seed product computation |

In the paper, all attributions target the interaction (`i`) branch under true TF and TSS sequence pairings. Within each training seed, we first average the `i` outputs of the four eligible models for each held-out TF–gene pair, yielding three downstream attribution quantities across Figs. 4 and 5:

1. Cross-seed attribution products (Figs. 4a, 4b, 4d, and 5): At each sequence position of a TF–gene pair, we compute the mean over all 4,950 pairwise products of signed observed-letter attributions across distinct training seeds (0–99). Negative and zero values are kept intact, and this cross-seed reduction is always computed before averaging across partner sequences.
2. Simplex-corrected DNA gradients (Fig. 4c): Signed, simplex-corrected gradients across A, C, G, and T, averaged over seeds 0–99. TF-MoDISco takes these four attribution channels together with the one-hot DNA sequence from the 20-kb window centered on each selected TSS.
3. Stratified annotation AUROCs (Fig. 5b): Within each TF and gene test fold, target genes are ranked by the absolute value of their signed mean `i` prediction across seeds 0–99, and AUROCs based on the cross-seed attribution products are reported by quintile across five protein annotations.

### Hardware & Environment Notes for Attribution

Running full attributions requires the raw sequences, local encoder weights, eligible trained heads, and the dedicated encoder environments detailed in the [attribution guide](docs/attribution_usage.md) (large raw attribution arrays are omitted from this repository):

- DNA attribution requires an NVIDIA H100 GPU with the specified JAX/AlphaGenome environment, plus `threadpoolctl==3.6.0` for cross-seed contraction (`python -m pip install -e '.[dna-contraction]'`).
- By default, DNA passes run on XLA GPU with no extra XLA flags, meaning repeated gradient passes are not guaranteed to be bitwise identical. An explicit deterministic mode is supported, though it runs slower and may slightly shift rounded values—always keep attribution outputs paired with the runtime metadata that produced them.

## Verification

To run the test suite (covering input validation, CLI workflows, CPU training/attribution fixtures, and runtime guards):

```bash
python -m pytest tests -q
```

(Full end-to-end encoder tests require the external weights, hardware, and encoder environments described in the [attribution guide](docs/attribution_usage.md).)

## License

The TF-RISE source code is released under the [MIT License](LICENSE).
