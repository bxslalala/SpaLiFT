"""Create artificial paired H5AD files for the CPU quick start.

This is a software example, not a simulated biological benchmark.
"""

import argparse
import json
from pathlib import Path

import torch  # Import before AnnData to support the tested Windows runtime.
import anndata as ad
import numpy as np
import scipy.sparse as sp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--s1", action="store_true", help="Create inputs for both independent S1 prediction directions.")
    parser.add_argument("--he", action="store_true", help="Add registered synthetic RGB test patterns for Q/K.")
    args = parser.parse_args()
    default_dir = "s1_demo" if args.s1 else "demo"
    output = args.output_dir or Path(__file__).resolve().parents[1] / "data" / default_dir
    samples = ("11_S1", "13_S1", "18_S1") if args.s1 else ("a", "b")
    suffixes = {"rna": "spatial_rna", "atac": "genescore_spatial_rna"} if args.s1 else {"rna": "rna", "atac": "atac"}
    files = [output / f"{sid}_{suffix}.h5ad" for sid in samples for suffix in suffixes.values()]
    if args.he:
        from PIL import Image
        files.extend(output / f"{sid}.png" for sid in samples)
        files.append(output / "he.json")
    if any(path.exists() for path in files):
        parser.error("Demo files already exist; use a new --output-dir to avoid overwriting.")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    coordinates = np.column_stack((np.arange(24) % 6, np.arange(24) // 6))
    for sid in samples:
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
                if not args.s1:
                    data.layers["spatial_rna"] = paired_rna
            data.uns["description"] = "Artificial SpaLIFT software demonstration; not biological data."
            path = output / f"{sid}_{suffixes[modality]}.h5ad"
            data.write_h5ad(path)
            print(path)
    if args.he:
        manifest = {}
        for sid in samples:
            # Artificial color tiles with centers on the same grid as the assays.
            tiles = rng.integers(0, 256, size=(4, 6, 3), dtype=np.uint8)
            Image.fromarray(tiles.repeat(32, 0).repeat(32, 1)).save(output / f"{sid}.png")
            manifest[sid] = dict(image=f"{sid}.png", scale=32, offset=[16, 16], patch_size=32)
        (output / "he.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
