# SpaLIFT

**Spatial Laplace-informed Framework for Generative Transport**

See the [SpaLiFT tutorial](https://bxslalala.github.io/SpaLiFT-Tutorial/) for a step-by-step CPU walkthrough. The [Jupyter notebook](https://github.com/bxslalala/SpaLiFT-Tutorial/blob/main/notebooks/SpaLiFT_step_by_step.ipynb) includes example outputs.

SpaLIFT couples molecular representation learning with conditional generation for spatial RNA expression and ATAC-derived gene scores. A shared encoder maps a molecular profile to a latent representation, a conditional decoder produces a target-modality endpoint, and a Laplace bridge trains a score network around that endpoint.

The model supports reconstruction, masked recovery, cross-modal prediction and correspondence across slices. See the [method guide](https://bxslalala.github.io/SpaLiFT-Tutorial/method.html).

## Installation

Use Python 3.10–3.12 in a dedicated environment. From the repository root:

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux/macOS, then install:

```bash
python -m pip install -e .
```

For Leiden clustering, use `python -m pip install -e ".[clustering]"`. The synthetic example runs on CPU. Real-data configurations request CUDA and require a compatible PyTorch installation and GPU.

## Quick start

Run these commands from the repository root:

```bash
python examples/make_demo_data.py
spalift train --config configs/demo.yaml
```

The example creates four H5AD files in `data/demo/`: two slices (`a`, `b`), each with RNA and ATAC gene scores, 24 spots per context and 32 genes. Training writes `outputs/demo/checkpoint.pt` and diagnostic records.

Export a source embedding, a conditional molecular prediction, and a full correspondence matrix:

```bash
spalift encode --checkpoint outputs/demo/checkpoint.pt --source data/demo/a_rna.h5ad --source-modality rna --output outputs/demo/a_rna_embedding.h5
spalift generate --checkpoint outputs/demo/checkpoint.pt --source data/demo/a_rna.h5ad --source-modality rna --target-modality atac --target-slice b --output outputs/demo/a_to_b_atac.h5
spalift correspondence --checkpoint outputs/demo/checkpoint.pt --source data/demo/a_rna.h5ad --source-modality rna --target data/demo/b_atac.h5ad --target-modality atac --target-slice b --output outputs/demo/a_to_b_correspondence.h5
```

`python -m spalift` is an alias for `spalift`. Use `spalift --help` or a subcommand's `--help` to inspect options. Exports default to CPU; pass `--device cuda` to use a GPU.

Training and exports refuse to overwrite existing destinations. For another training run, choose a new directory:

```bash
spalift train --config configs/demo.yaml --output-dir outputs/demo_repeat
```

## Missing-modality prediction with two S1 references

Use [the S1 predictor](src/spalift/s1_reference_prediction) to train one
direction and one seed per run. The following short CPU examples create
synthetic data and train both directions separately.

```bash
python examples/make_demo_data.py --s1
python -m spalift.s1_reference_prediction --data-dir data/s1_demo --direction rna_to_atac --output-dir outputs/s1_rna_to_atac --device cpu --warmup 0 --max-updates 8 --validation-interval 8
python -m spalift.s1_reference_prediction --data-dir data/s1_demo --direction atac_to_rna --output-dir outputs/s1_atac_to_rna --device cpu --warmup 0 --max-updates 8 --validation-interval 8
```

The demo creates six S1 files in total. Each direction reads **five** files.
Each of the other two stages supplies paired RNA and ATAC gene scores.
The query supplies only its observed modality, even if the target file is
present. No same-stage reference is used. Use `<sample>_spatial_rna.h5ad` for RNA and
`<sample>_genescore_spatial_rna.h5ad` for ATAC gene scores. Each paired
sample needs at least five occupied blocks on a 4 × 4 spatial grid.

| Direction | Paired S1 references | Query source | Withheld in this run |
| --- | --- | --- | --- |
| `rna_to_atac` | 11_S1, 18_S1 | 13_S1 RNA | 13_S1 ATAC |
| `atac_to_rna` | 11_S1, 13_S1 | 18_S1 ATAC | 18_S1 RNA |

These are two independent fits. The withheld modality in one run is observed
on a paired reference in the other. Each run fits its own preprocessing,
feature selection and model. Source preprocessing and self-reconstruction
include all query inputs. Target preprocessing and the target support mask
use only the reference training blocks. The trainer samples each reference
with probability 0.5 for paired supervision and gives each reference a weight
of 0.5 in validation. Earlier three-reference checkpoints are incompatible.

The S1 predictor enables Pij-weighted cross-slice denoising score matching
(DSM) by default. Both the CLI and Python `train_task` use a weight of
`0.05`. To disable this term, pass `--pij-weight 0` or `pij_weight=0`.
Paired supervision remains active in both cases. Every fourth update after
warmup, the trainer alternates between the two references in the order
listed above. It independently samples up to eight query source spots and
up to eight target-modality training spots from that reference. Each batch
therefore has a single target slice. The mean of four row-normalized
attention heads gives the pair weights. The extra term is
`pij_weight * sum(Pij * loss_ij) / sum(Pij)`. Gradients update both query
and key projections.

For a full run, omit the three short-run options `--warmup`, `--max-updates`
and `--validation-interval`. The defaults are 100, 1800 and 100 respectively.
With Pij enabled, the first cross-slice update occurs at step 104 and only
checkpoints trained with Pij are eligible for selection. Check
`best.pij_updates` in `training_summary.json` for the selected model.

The run saves `best_prediction.pt`, `data_access_and_splits.json`,
`history.json`, `training_summary.json` and `prediction.h5ad`. The selected
endpoint decoder uses only query source profiles at prediction time.
`prediction.h5ad` retains the query spot order and coordinates. Its `X`
contains nonnegative predictions on the log1p scale at a library size of
10,000. Unavailable genes and genes with no training signal are set to zero.

### Optional H&E features for cross-slice correspondence

Omit `--he-manifest` for the original molecular-only run. To try image input
with synthetic RGB tiles and a known spot-to-pixel mapping, run from this repository.

```bash
python -m pip install -e ".[histology]"
python examples/make_demo_data.py --s1 --he --output-dir data/s1_he
python -m spalift.s1_reference_prediction --data-dir data/s1_he --he-manifest data/s1_he/he.json --direction rna_to_atac --output-dir outputs/s1_he --device cpu --warmup 0 --max-updates 8 --validation-interval 8
```

For registered tissue images, create a JSON manifest keyed by slice ID. Paths
are relative to the manifest. Supply the query S1 and both reference S1 slices.
Use the same feature definition and column order across all slices.

```json
{
  "11_S1": {"image": "11_S1.jpg", "pixels": "11_S1.npz"},
  "13_S1": {"image": "13_S1.jpg", "pixels": "13_S1.npz"},
  "18_S1": {"image": "18_S1.jpg", "pixels": "18_S1.npz"}
}
```

* Save registered centers with `np.savez(path, spot_ids=np.asarray(ids, dtype=str), xy=xy)`.
  Each row of `xy` gives zero-based pixel coordinates (column, row) from the top left.
  For axis-aligned registration, replace `"pixels": "11_S1.npz"` with
  `"scale": [sx, sy], "offset": [dx, dy]` using measured numbers. Centers are
  `round(scale * spatial_xy + offset)`. Use `"scale": 1` only for pixel coordinates.
  Array indices alone do not establish registration.
* The default `patch_size` is 32 pixels. Choose an even side length. Each of four
  quadrants contributes the RGB means and standard deviations in [0, 1] units
  for 24 features. Edge pixels are repeated. Out-of-image centers raise an error.
* To use precomputed descriptors, supply `{"features": "11_S1_features.npz"}` per slice.
  Save `spot_ids` and a finite `features` matrix of shape `(spots, he_dim)`.
  Both NPZ formats require unique IDs matching the slice exactly and support shuffled rows.
  Precomputed features work without Pillow.

For each sampled spot, a shared trainable linear projection gives
`z_he = z + W_he h`. The model computes queries and keys from `z_he` and uses
Pij to weight cross-slice DSM. The S1 trainer requires positive `pij_weight`
and saves input hashes and geometry in `he_audit` in the summary and checkpoint.
The endpoint decoder still uses molecular `z` alone. The image branch adds no S2
reference and requires no query target assay.

For general training, set `he_manifest` relative to the YAML file and enable
`cross_slice` or `multi_slice_multi_omics`. When exporting `correspondence`
from an image-conditioned model, add `--source-slice a --he-manifest data/demo/he.json`
for source `a` and provide the target slice as usual. `encode` and `generate`
need no images.

### Pij in the general bridge trainer

After creating the demo data, run this example to withhold ATAC on slice
`a` and use slice `b` as a paired reference.

```bash
python -m spalift train --config configs/cross_modal_pij.yaml
python -m spalift generate --checkpoint outputs/cross_modal_pij/checkpoint.pt --source data/demo/a_rna.h5ad --source-modality rna --target-modality atac --target-slice a --output outputs/cross_modal_pij/a_atac_predicted.h5
```

The `cross_modal` task uses known spot pairs within `b`.
`multi_slice_multi_omics` learns query/key weights Pij between observed
`a/rna` and `b/atac` spots and uses them to weight the cross-slice score loss.
Check `active_tasks` and `attention_entropy` in `summary.json` for this task.
Generation uses only the source profile and the requested target context.
The separate `correspondence` command requires two observed inputs.

## Inputs and outputs

Each context is one slice and one modality, stored as an AnnData H5AD file.

| Input | Requirement |
| --- | --- |
| `X` | Finite, non-negative linear-scale values on available genes; dense, CSR or CSC |
| `obs_names` | Unique spot identifiers; paired modalities must have the same spot set |
| `var_names` | Unique gene identifiers in the same order across all contexts |
| `obsm['spatial']` | Finite coordinates with shape `(n_spots, 2)`; paired coordinates must agree |
| `var['genescore_annotation_available']` | Boolean gene-availability mask required for ATAC gene scores |

The loader expects prepared gene scores and applies library normalization, `log1p`, and training-fitted gene standardization. See [data preparation](https://bxslalala.github.io/SpaLiFT-Tutorial/data.html) for missing contexts, splitting and normalization details.

The general `spalift` CLI writes the following HDF5 exports. The separate
S1 predictor above writes AnnData H5AD.

| Command | Main arrays |
| --- | --- |
| `encode` | `z` |
| `generate` | `standardized`, `log_normalized`, `target_feature_available` |
| `correspondence` | `P`, `target_spots` |

Every export retains source spot identifiers, the gene axis, source spatial coordinates and checkpoint provenance. Generated profiles remain indexed by **source spots**, including when the requested target slice differs. `log_normalized` contains unclipped continuous values and can be negative; it is not a raw-count matrix. Full correspondence requires storage proportional to the product of source and target spot counts.

## Python API

```python
from spalift.config import RunConfig
from spalift.trainer import train
from spalift.exports import export

config = RunConfig.load("configs/demo.yaml")
config.output_dir = "outputs/demo_api"  # Use a new directory.
summary = train(config)

export(
    "outputs/demo_api/checkpoint.pt",
    source_path="data/demo/a_rna.h5ad",
    source_modality="rna",
    output_path="outputs/demo_api/embedding.h5",
    kind="encode",
    device="cpu",
)
```

YAML input/output paths resolve relative to the configuration file. A CLI `--output-dir` override or a path assigned directly in Python resolves relative to the current working directory.

## Paired clustering

The clustering extension adds training-feature selection, endpoint reconstruction and paired contrastive supervision. Its two profiles are `configs/clustering_global.yaml` and `configs/clustering_local.yaml`. Clustering uses molecular latent features and is accessed through Python functions in `spalift.clustering`; there is no clustering CLI subcommand.

See the [clustering guide](https://bxslalala.github.io/SpaLiFT-Tutorial/clustering.html) for a runnable example.

## Spot-specific RNA and ATAC fusion weights

The P22 analysis in Fig. 4f uses the [PairedFusionV2 workflow](src/spalift/paired_fusion).
For each observed modality at a spot, a shared network scores the encoder's
posterior mean, log variance and log-transformed library size. The gate applies
a softmax over the observed modalities and takes a weighted sum of the
posterior means. The gate receives gradients from joint reconstruction and
fusion contrastive alignment. The weighted sum has the same dimension as
each modality's posterior mean. The clustering workflow in
`spalift.clustering` concatenates scaled modality blocks using a shared
coefficient.

Install the workflow and run the CPU demonstration from the repository root:

```bash
python -m pip install -e ".[paired-fusion]"
python examples/make_demo_data.py
python -m spalift.paired_fusion --config configs/paired_fusion_demo.yaml --device cpu
```

For study data, copy the example YAML to a new file and set the paired input
paths, training settings and output directory for the analysis. YAML paths
are relative to the configuration file. The two H5AD files must share ordered
spot and gene identifiers and identical `obsm['spatial']` coordinates. The ATAC
gene-score file must contain the Boolean
`var['genescore_annotation_available']` and a `layers['spatial_rna']` matrix
identical to the RNA file's `X`. The demonstration uses synthetic profiles
and a short training schedule.

The full training run writes `embedding.npz`, which contains `obs_names` and
the two-column `gate_weights` array in RNA, ATAC order. To plot the gates, use
the corresponding cluster assignment CSV with columns `spot_id` and
`cluster`. Each spot must appear exactly once in both inputs:

```bash
python examples/plot_modality_weights.py --embedding path/to/embedding.npz --clusters path/to/clusters.csv --output-csv path/to/weights.csv --output-figure path/to/weights.pdf
```

The script joins weights and labels by spot identifier and plots the observed
weight distributions by cluster. Recreating the study panel requires the
original P22 weight archive and C1–C14 labels or the P22 data, settings and
corresponding labels. This repository provides the implementation and
synthetic example.

## Repository layout

```text
src/spalift/     Model, bridge, trainer, data loading, exports and clustering
configs/        Synthetic demo and portable real-data configurations
examples/       Synthetic input generator
```
