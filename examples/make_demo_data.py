"""Create artificial paired H5AD files for the CPU quick start.

This is a software example, not a simulated biological benchmark.
"""

import argparse
from pathlib import Path

import torch  # Import before AnnData to support the tested Windows runtime.
import anndata as ad
import numpy as np
import scipy.sparse as sp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "demo",
    )
    args = parser.parse_args()
    files = [args.output_dir / f"{sid}_{modality}.h5ad"
             for sid in ("a", "b") for modality in ("rna", "atac")]
    if any(path.exists() for path in files):
        parser.error("Demo files already exist; use a new --output-dir to avoid overwriting.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    coordinates = np.column_stack((np.arange(24) % 6, np.arange(24) // 6))
    for sid in ("a", "b"):
        rates = rng.gamma(2.0, 1.5, size=(24, 32)) + 0.5
        for modality in ("rna", "atac"):
            values = rng.poisson(rates).astype(np.float32)
            values[:, 0] += 1  # Ensure every observation has positive library size.
            data = ad.AnnData(sp.csr_matrix(values))
            data.obs_names = [f"{sid}_spot_{i:02d}" for i in range(24)]
            data.var_names = [f"gene_{i:02d}" for i in range(32)]
            data.obsm["spatial"] = coordinates.astype(np.float64)
            if modality == "rna":
                paired_rna = data.X.copy()
            else:
                data.var["genescore_annotation_available"] = np.ones(32, dtype=bool)
                data.layers["spatial_rna"] = paired_rna
            data.uns["description"] = "Artificial SpaLIFT software demonstration; not biological data."
            path = args.output_dir / f"{sid}_{modality}.h5ad"
            data.write_h5ad(path)
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
