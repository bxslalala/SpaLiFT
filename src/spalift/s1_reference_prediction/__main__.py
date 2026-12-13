"""Train one S1-only predictor and export profiles on the query spots."""

import argparse
from pathlib import Path

import torch
import anndata as ad
import numpy as np
import pandas as pd

from .data import TASK_LAYOUTS, prepare_task
from .endpoint import predict
from .training import DEFAULT_PIJ_WEIGHT, load_prediction_model, train_task, validate_pij


def _export_query(bundle, summary, output_dir, device):
    model, state = load_prediction_model(summary["checkpoint_path"], device)
    if state["pij_weight"] != summary["pij_weight"] or (state["pij_weight"] and not state["pij_updates"]):
        raise ValueError("checkpoint does not match the requested Pij training")
    if state["direction"] != bundle["direction"] or state["audit_semantic_hashes"] != bundle["audit"]["semantic_sha256"]:
        raise ValueError("checkpoint and observed inputs disagree")

    query = bundle["contexts"][state["query_key"]]
    source = query.modality
    target = TASK_LAYOUTS[state["direction"]]["forbidden_key"].split("/")[1]
    pres = bundle["preprocessors"]
    values = np.empty(query.matrix.shape, dtype=np.float32)
    for start in range(0, len(query.spots), 64):
        rows = slice(start, start + 64)
        x = pres[source].transform(query.matrix[rows])
        raw = predict(model, x, source, target, query.available, device)
        values[rows] = np.maximum(pres[target].inverse(raw), 0.)
    support = state["training_target_nonzero"].numpy()
    values[:, ~support] = 0.
    if not np.isfinite(values).all():
        raise ValueError("nonfinite query prediction")

    result = ad.AnnData(
        values,
        obs=pd.DataFrame(index=query.spots),
        var=pd.DataFrame(
            {"target_annotation_available": pres[target].available, "training_target_nonzero": support},
            index=query.genes,
        ),
    )
    result.obsm["spatial"] = query.coordinates.copy()
    result.uns["prediction"] = {
        "scale": "log1p_total_10000",
        "method": "endpoint",
        "source_modality": source,
        "target_modality": target,
        "query_key": state["query_key"],
        "paired_slices": state["paired_slices"],
        "seed": state["seed"],
        "step": state["step"],
        "pij_weight": state["pij_weight"],
        "pij_updates": state["pij_updates"],
    }
    if model.he_dim:
        result.uns["prediction"]["he_dim"] = model.he_dim
    result.write_h5ad(output_dir / "prediction.h5ad", compression="gzip", compression_opts=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--direction", choices=tuple(TASK_LAYOUTS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-updates", type=int, default=1800)
    parser.add_argument("--validation-interval", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--he-manifest", type=Path, help="Registered S1 H&E images or spot features for Q/K")
    parser.add_argument("--pij-weight", type=float, default=DEFAULT_PIJ_WEIGHT,
                        help="Cross-slice DSM weight (default: %(default)s). Set to 0 to disable Pij.")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    try:
        validate_pij(args.pij_weight, args.max_updates, args.warmup)
    except ValueError as exc:
        parser.error(str(exc))

    torch.set_num_threads(min(8, torch.get_num_threads()))
    bundle = prepare_task(args.data_dir.resolve(), args.direction)
    summary = train_task(
        bundle, args.output_dir, seed=args.seed,
        max_updates=args.max_updates, validation_interval=args.validation_interval,
        patience=args.patience, warmup=args.warmup, device=args.device, pij_weight=args.pij_weight, he_manifest=args.he_manifest,
    )
    if torch.device(args.device).type == "cuda":
        # Release the optimizer's cached buffers before reloading the selected model.
        torch.cuda.empty_cache()
    _export_query(bundle, summary, args.output_dir, args.device)
    print(f"Saved {args.output_dir / 'prediction.h5ad'} (Pij updates at selection: {summary['best']['pij_updates']})")


if __name__ == "__main__":
    main()
