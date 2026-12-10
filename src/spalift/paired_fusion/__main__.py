"""Train PairedFusionV2 and export spot-specific RNA and ATAC gate weights."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

# Import torch before AnnData for compatibility with Windows runtimes.
import torch

from .config import load_config
from .trainer import run_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=("full", "select", "refit"), default="full")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    changes = {name: value for name, value in (("seed", args.seed), ("output_dir", args.output_dir)) if value is not None}
    if changes:
        config = replace(config, **changes)
    run_pipeline(config, device=args.device, mode=args.mode)


if __name__ == "__main__":
    main()
