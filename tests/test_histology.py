"""Check registration, spot identity and provenance for optional H&E inputs."""
import hashlib
import json

import numpy as np
import pytest

from spalift.histology import load_he


def manifest(directory, **spec):
    path = directory / 'he.json'
    path.write_text(json.dumps({'11_S1': spec, 'unused': {'image': 'missing.png'}}))
    return path


@pytest.fixture
def image(tmp_path):
    image_module = pytest.importorskip('PIL.Image')
    colors = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    image_module.fromarray(colors).save(tmp_path / 'patch.png')
    return 'patch.png'


def test_descriptor_xy_quadrants_and_padding(tmp_path, image):
    path = manifest(tmp_path, image=image, patch_size=2, scale=[2, 3], offset=[-1, -2])
    result, audit = load_he(path, '11_S1', ['a', 'b'], [[1, 1], [1, 2/3]])
    assert result.shape == (2, 24) and result.dtype == np.float32
    patches = result.reshape(2, 4, 6)
    np.testing.assert_array_equal(patches[0, :, :3], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    np.testing.assert_array_equal(patches[1, :, :3], [[1, 0, 0], [0, 1, 0]] * 2)
    assert not patches[:, :, 3:].any()
    assert audit['sha256'] == hashlib.sha256((tmp_path / image).read_bytes()).hexdigest()
    assert audit['scale'] == [2, 3] and audit['patch_size'] == 2
    json.dumps(audit)


def test_registered_pixels_override_spatial_and_match_by_id(tmp_path, image):
    np.savez(tmp_path / 'coords.npz', spot_ids=['b', 'a'], xy=[[0, 1], [1, 1]])
    path = manifest(tmp_path, image=image, pixels='coords.npz')
    features, audit = load_he(path, '11_S1', ['a', 'b'], [[150, 300], [100, 300]])
    assert audit['patch_size'] == 32 and 'sha256' in audit['pixels']
    assert not np.array_equal(features[0], features[1])
    path = manifest(tmp_path, image=image, scale=1)
    expected, _ = load_he(path, '11_S1', ['a', 'b'], [[1, 1], [0, 1]])
    np.testing.assert_array_equal(expected, features)


@pytest.mark.parametrize('spec, error', [
    ({}, 'scale'), ({'scale': 0}, 'scale'), ({'scale': True}, 'scale'),
    ({'scale': 1, 'patch_size': 3}, 'patch_size'), ({'scale': 2}, 'outside'),
    ({'scale': 1, 'offset': [3]}, 'offset'), ({'scale': 1, 'pixels': 'bad.npz'}, 'pixels'),
    ({'features': 'bad.npz'}, 'Invalid'),
])
def test_invalid_image_geometry(tmp_path, image, spec, error):
    with pytest.raises(ValueError, match=error):
        load_he(manifest(tmp_path, image=image, **spec), '11_S1', ['a'], [[1, 1]])


def test_precomputed_spot_order(tmp_path):
    np.savez(tmp_path / 'feats.npz', spot_ids=['b', 'a'], features=[[1, 2], [3, 4]])
    path = manifest(tmp_path, features='feats.npz')
    features, audit = load_he(path, '11_S1', ['a', 'b'], None)
    assert features.dtype == np.float32
    np.testing.assert_array_equal(features, [[3, 4], [1, 2]])
    assert audit['shape'] == [2, 2]
    with pytest.raises(ValueError, match='Missing'):
        load_he(path, 'missing', ['a'], None)


@pytest.mark.parametrize('ids, matrix, error', [
    (['a', 'a'], [[1], [2]], 'unique'), (['a', 'c'], [[1], [2]], 'match'),
    (['a', 'b'], [[1], [np.nan]], 'finite'), (['a', 'b'], [1, 2], 'matrix'),
])
def test_bad_precomputed(tmp_path, ids, matrix, error):
    np.savez(tmp_path / 'feats.npz', spot_ids=ids, features=matrix)
    with pytest.raises(ValueError, match=error):
        load_he(manifest(tmp_path, features='feats.npz'), '11_S1', ['a', 'b'], None)
