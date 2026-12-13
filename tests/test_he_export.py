"""Check shared H&E inputs across general training and streamed correspondence."""
import json

import torch
import anndata as ad
import h5py
import numpy as np
import pytest

from spalift.cli import main
from spalift.config import RunConfig
from spalift.data import load_contexts
from spalift.histology import load_he
from spalift.trainer import build_tasks, export, load_run, train, _load_histology


def make_run(tmp_path):
    rng = np.random.default_rng(12)
    contexts, manifest = [], {}
    for sid, n in [('a', 11), ('b', 13)]:
        ids = np.array([f'{sid}{i}' for i in range(n)])
        np.savez(tmp_path/f'{sid}.npz', spot_ids=ids[::-1], features=rng.normal(size=(n, 5)))
        manifest[sid] = dict(features=f'{sid}.npz')
        for modality in ['rna', 'atac']:
            data = ad.AnnData((1 + rng.poisson(3, (n, 8))).astype('f4'))
            data.obs_names = ids
            data.obsm['spatial'] = np.column_stack([np.arange(n), np.zeros(n)])
            if modality == 'atac':
                data.var['genescore_annotation_available'] = True
                data = data[::-1].copy()
            filename = f'{sid}_{modality}.h5ad'
            data.write_h5ad(tmp_path/filename)
            contexts.append(dict(slice=sid, modality=modality, path=filename))
    contexts.append(dict(slice='hidden', modality='rna', path='missing.h5ad', observed=False))
    (tmp_path/'he.json').write_text(json.dumps(manifest))
    path = tmp_path/'run.yaml'
    path.write_text(json.dumps(dict(contexts=contexts, he_manifest='he.json', output_dir='out',
        generation_diagnostics=False, epochs=1, steps_per_epoch=3, latent_dim=8, hidden_dims=[12],
        batch_size=4, task_weights=dict(cross_slice=1, multi_slice_multi_omics=1, cross_modal=1))))
    return RunConfig.load(path)


@pytest.mark.parametrize('fixed', [False, True])
def test_he_train_and_stream(tmp_path, fixed):
    cfg = make_run(tmp_path)
    if fixed:
        cfg.max_updates = 8
        cfg.balanced_tasks = cfg.independent_rng = True
    contexts, audit = load_contexts(cfg)
    features, dim = _load_histology(cfg.he_manifest, build_tasks(contexts,cfg.task_weights), audit)
    assert dim == 5
    for c in contexts:
        expected, _ = load_he(cfg.he_manifest, c.slice, c.spots, c.coordinates)
        np.testing.assert_array_equal(features[c.key], expected)
    train(cfg)
    out = tmp_path/'out'
    access = json.loads((out/'data_access_audit.json').read_text())
    assert [r['slice_id'] for r in access if r['component']=='H&E'] == ['a','b']
    checkpoint = out/('final_checkpoint.pt' if fixed else 'checkpoint.pt')
    model, state, pres = load_run(checkpoint)
    assert state['architecture']['he_dim'] == 5
    a, b = contexts[0], contexts[-1]
    output = tmp_path/'p.h5'
    options = dict(source_path=a.path, source_modality='rna', target_path=b.path,
                   target_modality='atac', target_slice='b', output_path=output, kind='correspondence')
    with pytest.raises(ValueError, match='he-manifest'):
        export(checkpoint, **options)
    main(['correspondence', '--checkpoint', str(checkpoint), '--source', a.path, '--source-slice', 'a',
          '--source-modality', 'rna', '--target', b.path, '--target-modality', 'atac', '--target-slice', 'b',
          '--output', str(output), '--he-manifest', cfg.he_manifest, '--batch-size', '4'])
    def encode(c):
        x = torch.tensor(c.batch(np.arange(len(c.spots)), pres[c.modality]))
        return model.encode(x, state['modalities'].index(c.modality))
    with torch.no_grad(), h5py.File(output) as f:
        p = model.correspondence(encode(a), encode(b), torch.tensor(features[a.key]), torch.tensor(features[b.key]))
        np.testing.assert_allclose(f['P'][:], p.numpy(), atol=1e-6)
        np.testing.assert_allclose(f['P'][:].sum(axis=1), 1, atol=1e-6)
        assert json.loads(f.attrs['he_audit'])['source']['slice_id'] == 'a'


def test_he_requires_active_task_and_matching_dimension(tmp_path):
    cfg = make_run(tmp_path)
    np.savez(tmp_path/'b.npz', spot_ids=[f'b{i}' for i in range(13)], features=np.ones((13, 3)))
    with pytest.raises(ValueError, match='dimensions'):
        train(cfg)
    cfg.task_weights = dict(cross_modal=1)
    with pytest.raises(ValueError, match='active cross-slice'):
        train(cfg)
    cfg.he_manifest = None
    train(cfg)
    model, state, _ = load_run(tmp_path/'out'/'checkpoint.pt')
    assert 'he_manifest' not in state['config'] and 'he_dim' not in state['architecture']
    assert not hasattr(model, 'he_projection')
