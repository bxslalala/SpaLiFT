"""Plot saved RNA/ATAC fusion gates grouped by an external table of spatial domains."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd


def load_weights(embedding, clusters):
    """Join legacy gate rows to domain labels without changing the embedding order."""
    with np.load(embedding, allow_pickle=False) as archive:
        if not {"obs_names", "gate_weights"}.issubset(archive.files):
            raise ValueError("The embedding archive must contain obs_names and gate_weights.")
        names = archive["obs_names"]
        weights = archive["gate_weights"]
    if names.ndim != 1 or not len(names) or names.dtype.kind not in "US":
        raise ValueError("obs_names must be a nonempty, one-dimensional string array.")
    if names.dtype.kind == "S":
        names = np.char.decode(names, "utf-8")
    ids = pd.Index(names, name="spot_id")
    if not ids.is_unique or any(not name.strip() for name in ids):
        raise ValueError("The embedding contains a duplicate or blank spot identifier.")
    if weights.shape != (len(ids), 2) or weights.dtype.kind not in "fiu":
        raise ValueError("gate_weights must contain two numeric columns per spot (RNA, ATAC).")
    weights = weights.astype(np.float64, copy=False)
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError("Gate weights must be finite and within [0, 1].")
    if not np.allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-6):
        raise ValueError("The two gate weights must sum to one at every spot (tolerance 1e-6).")

    labels = pd.read_csv(clusters, usecols=["spot_id", "cluster"], dtype=str,
                         keep_default_na=False, encoding="utf-8-sig")
    if labels["spot_id"].str.strip().eq("").any() or labels["cluster"].str.strip().eq("").any():
        raise ValueError("The cluster table contains a blank spot identifier or cluster label.")
    labels = labels.set_index("spot_id", verify_integrity=True)
    missing = ids.difference(labels.index)
    extra = labels.index.difference(ids)
    if len(missing) or len(extra):
        raise ValueError(f"Spot identifiers differ: {len(missing)} missing from the cluster table, "
                         f"{len(extra)} absent from the embedding.")
    result = labels.loc[ids].copy()
    result[["rna_gate_weight", "atac_gate_weight"]] = weights
    return result.reset_index()


def plot_weights(rows):
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from scipy.stats import gaussian_kde

    def natural_key(label):
        return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", label))

    clusters = sorted(rows["cluster"].unique(), key=natural_key)
    styles = [("rna_gate_weight", "RNA (left)", -1, "#0072B2"),
              ("atac_gate_weight", "ATAC (right)", 1, "#D55E00")]
    fig = Figure(figsize=(max(5, 0.78 * len(clusters) + 1.6), 4.3), layout="constrained")
    ax = fig.subplots()
    for x, cluster in enumerate(clusters):
        group = rows.loc[rows["cluster"] == cluster]
        for column, _, side, color in styles:
            values = group[column].to_numpy()
            if len(values) < 3 or np.ptp(values) <= 1e-12:
                ax.scatter(np.full(len(np.unique(values)), x + side * 0.16), np.unique(values),
                           color=color, edgecolors="black", linewidths=0.4, s=18, zorder=3)
                continue
            grid = np.linspace(values.min(), values.max(), 128)
            density = gaussian_kde(values, bw_method="scott")(grid)
            width = 0.43 * density / density.max()
            ax.fill_betweenx(grid, x, x + side * width, facecolor=color, alpha=0.85,
                             edgecolor=color, linewidth=0.8)
    ax.set(xticks=range(len(clusters)), xticklabels=clusters, xlabel="Spatial cluster",
           ylabel="Learned fusion gate weight", ylim=(-0.03, 1.03), xlim=(-0.55, len(clusters) - 0.45))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(facecolor=color, label=label) for _, label, _, color in styles],
              loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding", required=True, type=Path,
                        help="NPZ with obs_names and learned gate_weights in RNA, ATAC order.")
    parser.add_argument("--clusters", required=True, type=Path,
                        help="CSV with spot_id and cluster columns from the matched domain analysis.")
    parser.add_argument("--output-csv", required=True, type=Path, help="Per-spot weights and cluster labels.")
    parser.add_argument("--output-figure", required=True, type=Path, help="Split violin plot (.pdf, .png or .svg).")
    args = parser.parse_args()
    if len({p.resolve() for p in vars(args).values()}) != 4:
        parser.error("Use different paths for both inputs and both outputs.")
    if args.output_figure.suffix.lower() not in {".png", ".pdf", ".svg"}:
        parser.error("The figure path must end in .pdf, .png or .svg.")
    try:
        rows = load_weights(args.embedding, args.clusters)
        fig = plot_weights(rows)
        for path in (args.output_csv, args.output_figure):
            path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output_figure, dpi=300)
        rows.to_csv(args.output_csv, index=False)
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
