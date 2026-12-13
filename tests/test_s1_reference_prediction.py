"""Exercise both S1 prediction directions without access to a query target."""

import json
import subprocess
import sys

import torch  # Load torch before AnnData on Windows.
import anndata as ad
import h5py
import numpy as np
import pytest

from spalift.model import SpaLIFT
from spalift.s1_reference_prediction.data import prepare_task
from spalift.s1_reference_prediction.training import load_prediction_model, train_task


def write_observed(directory, direction):
    """Write two paired samples and just the observed modality of the query."""
    if direction == "rna_to_atac":
        anchors, query, source = ("11_S1", "18_S1"), "13_S1", "rna"
    else:
        anchors, query, source = ("11_S1", "13_S1"), "18_S1", "atac"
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


@pytest.mark.parametrize("direction,refs,query,target", [
    ("rna_to_atac", ["11_S1", "18_S1"], "13_S1/rna", "atac"),
    ("atac_to_rna", ["11_S1", "13_S1"], "18_S1/atac", "rna"),
])
def test_only_five_s1_inputs_are_opened(tmp_path, monkeypatch, direction, refs, query, target):
    write_observed(tmp_path, direction)
    allowed = set(tmp_path.glob("*.h5ad"))
    assert len(allowed) == 5
    # Make unwanted inputs discoverable, but fail on any attempt to read them.
    for sid in ("13_S2", "18_S2", query.split("/")[0]):
        for suffix in ("spatial_rna", "genescore_spatial_rna"):
            path = tmp_path / f"{sid}_{suffix}.h5ad"
            if path not in allowed:
                path.write_bytes(b"must never be opened")
    opened = []
    original = h5py.File

    def check_open(path, *args, **kwargs):
        assert path in allowed
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(h5py, "File", check_open)
    bundle = prepare_task(tmp_path, direction)
    assert set(opened) == allowed
    assert bundle["paired_slices"] == refs
    assert bundle["query_key"] == query
    assert bundle["validation_weights"] == dict.fromkeys(refs, 0.5)
    assert set(bundle["contexts"]) == {f"{s}/{m}" for s in refs for m in ("rna", "atac")} | {query}
    audit = bundle["audit"]
    assert set(audit["semantic_sha256"]) == set(bundle["contexts"])
    assert set(audit["normalization"]["fit_contexts"][target]) == {f"{s}/{target}" for s in refs}
    assert not audit["forbidden_target_opened"]


@pytest.mark.parametrize("direction,query,second,target", [
    ("rna_to_atac", "13_S1/rna", "18_S1", "atac"),
    ("atac_to_rna", "18_S1/atac", "13_S1", "rna"),
])
def test_pij_trains_projections_and_preserves_paired_supervision(tmp_path, direction, query, second, target):
    write_observed(tmp_path, direction)
    bundle = prepare_task(tmp_path, direction)
    options = dict(seed=7, device="cpu", hidden_dims=(16, 8), max_updates=10,
                   warmup=2, validation_interval=1, patience=10)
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
    assert summary["history"][0]["step"] == 6  # First eligible update after warmup.
    assert state["step"] >= 6 and state["pij_updates"] >= 1
    assert state["bridge_task_counts"][f"{query}->11_S1/{target}"] == 1
    assert summary["bridge_task_counts"][f"{query}->{second}/{target}"] == 1
    assert summary["pij_updates"] == 2
    assert state["architecture"]["n_slices"] == 3
    assert state["sampling_weights"] == state["validation_weights"] == {"11_S1": .5, second: .5}
    assert state["bridge_task_counts"]["11_S1/rna->11_S1/atac"] == 1
    for key, rows in summary["training_rows_used"].items():
        assert set(rows) <= set(bundle["contexts"][key].train_indices)


def test_rejects_old_checkpoint_and_mixed_layout(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"format": "s2-reference-v1"}, path)
    with pytest.raises(ValueError, match="S1-only"):
        load_prediction_model(path, "cpu")
    write_observed(tmp_path, "rna_to_atac")
    bundle = prepare_task(tmp_path, "rna_to_atac")
    bundle["paired_slices"].append("13_S2")
    with pytest.raises(ValueError, match="layout"):
        train_task(bundle, tmp_path / "invalid", device="cpu")
    assert not (tmp_path / "invalid").exists()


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
        sys.executable, "-m", "spalift.s1_reference_prediction",
        "--data-dir", str(tmp_path), "--direction", "rna_to_atac",
        "--output-dir", str(out), "--device", "cpu", "--warmup", "0",
        "--max-updates", "4", "--validation-interval", "4", *args,
    ], check=True)
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["pij_weight"] == weight and summary["best"]["pij_updates"] == updates
    prediction = ad.read_h5ad(out / "prediction.h5ad")
    assert prediction.uns["prediction"]["pij_weight"] == weight
    assert prediction.uns["prediction"]["pij_updates"] == updates
    assert list(prediction.uns["prediction"]["paired_slices"]) == ["11_S1", "18_S1"]
    assert prediction.shape == (7, 8)
    assert prediction.obs_names.tolist() == [f"13_S1_{i}" for i in range(7)]
    assert np.isfinite(prediction.X).all()
    assert (prediction.X[:, -1] == 0).all()  # Unavailable ATAC feature.


@pytest.mark.parametrize('direction', ['rna_to_atac', 'atac_to_rna'])
def test_he_image_conditioning_and_checkpoint(tmp_path, direction):
    Image = pytest.importorskip('PIL.Image')
    write_observed(tmp_path, direction)
    bundle = prepare_task(tmp_path, direction)
    manifest = tmp_path / 'he.json'
    entries = {'13_S2': {'image': 'never-open.png', 'scale': 1}}
    rng = np.random.default_rng(42)
    for sid in bundle['slice_ids']:
        Image.fromarray(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)).save(tmp_path / f'{sid}.png')
        entries[sid] = dict(image=f'{sid}.png', patch_size=8, scale=8, offset=[4, 4])
    manifest.write_text(json.dumps(entries))
    opts = dict(he_manifest=manifest, seed=11, max_updates=8, warmup=0,
                validation_interval=8, device='cpu', hidden_dims=(16, 8))
    with pytest.raises(ValueError, match='pij_weight'):
        train_task(bundle, tmp_path / 'invalid', pij_weight=0, **opts)
    summary = train_task(bundle, tmp_path / 'trained', **opts)
    model, state = load_prediction_model(summary['checkpoint_path'], 'cpu')
    assert state['he_audit'] == summary['he_audit']
    assert set(state['he_audit']) == {'11_S1', '13_S1', '18_S1'}
    assert model.he_dim == 24 and state['pij_updates'] == 2
    z, zt = torch.randn(3, 64), torch.randn(5, 64)
    a, b = torch.rand(3, 24), torch.rand(5, 24)
    p = model.correspondence(z, zt, a, b)
    torch.testing.assert_close(p.sum(1), torch.ones(3))
    assert not torch.allclose(p, model.correspondence(z, zt, a.flip(0), b))
    assert not torch.allclose(p, model.correspondence(z, zt, a, b.flip(0)))
    with pytest.raises(ValueError, match='H&E'):
        model.correspondence(z, zt)
    assert model.he_projection.weight.grad is None
    p[0, 0].backward()
    assert model.he_projection.weight.grad.abs().sum() > 0
