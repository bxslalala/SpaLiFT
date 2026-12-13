"""Exercise both S2 prediction directions without access to a query target."""

import json
import subprocess
import sys

import torch  # Load torch before AnnData on Windows.
import anndata as ad
import numpy as np
import pytest

from spalift.model import SpaLIFT
from spalift.s2_reference_prediction.data import prepare_task
from spalift.s2_reference_prediction.training import load_prediction_model, train_task


def write_observed(directory, direction):
    """Write three paired samples and just the observed modality of the query."""
    if direction == "rna_to_atac":
        anchors, query, source = ("11_S1", "18_S1", "13_S2"), "13_S1", "rna"
    else:
        anchors, query, source = ("11_S1", "13_S1", "18_S2"), "18_S1", "atac"
    rng = np.random.default_rng(42)
    coordinates = np.indices((5, 5)).reshape(2, -1).T.astype(float)
    for sample in (*anchors, query):
        # Unequal query and reference sizes rule out matching rows by position.
        n = 7 if sample == query else 25
        for modality in ((source,) if sample == query else ("rna", "atac")):
            data = ad.AnnData(rng.poisson(4, (n, 8)).astype(np.float32))
            data.obs_names = [f"{sample}_{i}" for i in range(n)]
            data.obsm["spatial"] = coordinates[:n]
            suffix = "spatial_rna"
            if modality == "atac":
                suffix = "genescore_spatial_rna"
                data.var["genescore_annotation_available"] = [True] * 7 + [False]
            data.write_h5ad(directory / f"{sample}_{suffix}.h5ad")


@pytest.mark.parametrize("direction,task", [
    ("rna_to_atac", "13_S1/rna->13_S2/atac"),
    ("atac_to_rna", "18_S1/atac->18_S2/rna"),
])
def test_pij_trains_projections_and_preserves_paired_supervision(tmp_path, direction, task):
    write_observed(tmp_path, direction)
    bundle = prepare_task(tmp_path, direction)
    options = dict(seed=7, device="cpu", hidden_dims=(16, 8), max_updates=6,
                   warmup=2, validation_interval=1, patience=1)
    train_task(bundle, tmp_path / "disabled", pij_weight=0, **options)
    summary = train_task(bundle, tmp_path / "default", **options)
    disabled, off_state = load_prediction_model(tmp_path / "disabled/best_prediction.pt", "cpu")
    enabled, state = load_prediction_model(tmp_path / "default/best_prediction.pt", "cpu")
    assert off_state["pij_weight"] == 0 and off_state["pij_updates"] == 0
    assert state["pij_weight"] == summary["pij_weight"] == 0.05
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        initial = SpaLIFT(**state["architecture"])
    for name in ("query.weight", "key.weight"):
        before = initial.state_dict()[name]
        assert torch.equal(disabled.state_dict()[name], before)
        delta = enabled.state_dict()[name] - before
        assert torch.isfinite(delta).all() and delta.abs().max() > 1e-6
    assert state["step"] == 6  # The first eligible update follows two warmup steps.
    assert state["pij_updates"] == 1
    assert state["bridge_task_counts"][task] == 1
    assert state["bridge_task_counts"]["11_S1/rna->11_S1/atac"] == 1
    for key, rows in summary["training_rows_used"].items():
        assert set(rows) <= set(bundle["contexts"][key].train_indices)


def test_rejects_run_that_would_never_use_pij(tmp_path):
    write_observed(tmp_path, "rna_to_atac")
    bundle = prepare_task(tmp_path, "rna_to_atac")
    with pytest.raises(ValueError, match="pij"):
        train_task(bundle, tmp_path / "invalid", device="cpu",
                   warmup=2, max_updates=5)


@pytest.mark.parametrize("args,weight,updates", [
    ([], 0.05, 1),
    (["--pij-weight", "0"], 0, 0),
])
def test_cli_exports_predictions_on_query_spots(tmp_path, args, weight, updates):
    write_observed(tmp_path, "rna_to_atac")
    out = tmp_path / "run"
    subprocess.run([
        sys.executable, "-m", "spalift.s2_reference_prediction",
        "--data-dir", str(tmp_path), "--direction", "rna_to_atac",
        "--output-dir", str(out), "--device", "cpu", "--warmup", "0",
        "--max-updates", "4", "--validation-interval", "4", *args,
    ], check=True)
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["pij_weight"] == weight and summary["best"]["pij_updates"] == updates
    prediction = ad.read_h5ad(out / "prediction.h5ad")
    assert prediction.uns["prediction"]["pij_weight"] == weight
    assert prediction.uns["prediction"]["pij_updates"] == updates
    assert prediction.shape == (7, 8)
    assert prediction.obs_names.tolist() == [f"13_S1_{i}" for i in range(7)]
    assert np.isfinite(prediction.X).all()
    assert (prediction.X[:, -1] == 0).all()  # Unavailable ATAC feature.
