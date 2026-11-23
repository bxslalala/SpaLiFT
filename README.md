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

Exports are standard HDF5 files, not AnnData H5AD files:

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

## Repository layout

```text
src/spalift/     Model, bridge, trainer, data loading, exports and clustering
configs/        Synthetic demo and portable real-data configurations
examples/       Synthetic input generator
```
