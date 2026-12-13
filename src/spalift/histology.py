"""Spot-aligned H&E descriptors for cross-slice correspondence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _spot_ids(values):
    ids = np.asarray(values)
    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'USiuO':
        raise ValueError('expected a non-empty vector of H&E spot IDs')
    ids = ids.astype(str)
    if not np.all(np.char.str_len(ids)) or len(set(ids)) != len(ids):
        raise ValueError('H&E spot IDs must be non-empty and unique')
    return ids


def _precomputed(path, spots, key):
    with np.load(path, allow_pickle=False) as archive:
        if not {'spot_ids', key}.issubset(archive.files):
            raise ValueError(f'H&E NPZ requires spot_ids and {key} arrays')
        ids = _spot_ids(archive['spot_ids'])
        matrix = archive[key]
    if matrix.ndim != 2 or matrix.shape[0] != len(ids) or not matrix.shape[1] or matrix.dtype.kind not in 'iuf':
        raise ValueError(f'H&E {key} must be a real spot-by-feature matrix')
    if set(ids) != set(spots):
        raise ValueError('H&E spot IDs must match the requested slice exactly')
    index = {spot: i for i, spot in enumerate(ids)}
    with np.errstate(over='ignore'):
        ordered = matrix[[index[spot] for spot in spots]].astype(np.float32 if key == 'features' else np.float64, copy=False)
    if not np.isfinite(ordered).all():
        raise ValueError(f'H&E {key} must be finite')
    return ordered


def _file_audit(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return dict(path=str(path.resolve()), sha256=digest.hexdigest())


def _centers(spec, directory, spots, coords):
    if 'pixels' in spec:
        if 'scale' in spec or 'offset' in spec or not isinstance(spec['pixels'], str) or not spec['pixels'].strip():
            raise ValueError('H&E pixels requires an NPZ path and excludes scale and offset')
        path = directory / spec['pixels']
        centers = _precomputed(path, spots, 'xy')
        geometry = dict(pixels=_file_audit(path))
    else:
        scale = np.asarray(spec.get('scale'))
        offset = np.asarray(spec.get('offset', [0, 0]))
        if (scale.shape not in ((), (2,)) or scale.dtype.kind not in 'iuf'
                or not np.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError('H&E scale must be an explicit positive scalar or [x, y] pair')
        if offset.shape != (2,) or offset.dtype.kind not in 'iuf' or not np.isfinite(offset).all():
            raise ValueError('H&E offset must be a finite [x, y] pixel pair')
        coords = np.asarray(coords, dtype=np.float64)
        if coords.shape != (len(spots), 2):
            raise ValueError('H&E requires (x, y) coordinates for each spot')
        centers = coords * scale + offset
        geometry = dict(scale=scale.tolist(), offset=offset.tolist())
    if centers.shape != (len(spots), 2) or not np.isfinite(centers).all():
        raise ValueError('H&E requires finite (x, y) coordinates for each spot')
    return np.rint(centers), geometry


def _image_descriptors(path, size, centers):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError('Install Pillow for H&E images or provide precomputed NPZ features') from exc

    if type(size) is not int or size < 2 or size % 2:
        raise ValueError('H&E patch_size must be a positive even integer')
    features = np.empty((len(centers), 24), dtype=np.float32)
    half = size // 2
    with Image.open(path) as image:
        width, height = image.size
        if (centers < 0).any() or (centers >= [width, height]).any():
            raise ValueError(f'H&E spot center outside {width} x {height} image, check scale and offset')
        for i, (x, y) in enumerate(centers.astype(int).tolist()):
            left, top = max(0, x-half), max(0, y-half)
            right, bottom = min(width, x+half), min(height, y+half)
            patch = np.asarray(image.crop((left, top, right, bottom)).convert('RGB'))
            # Repeat edge pixels so padding never introduces a new stain color.
            patch = np.pad(patch, ((top-y+half, y+half-bottom), (left-x+half, x+half-right), (0, 0)), mode='edge')
            quadrants = patch.reshape(2, half, 2, half, 3).astype(np.float32) / 255
            features[i] = np.concatenate((quadrants.mean((1, 3)), quadrants.std((1, 3))), axis=-1).ravel()
    return features, dict(extractor='rgb_quadrant_mean_std_v1', patch_size=size,
                          image_size=[width, height])


def load_he(manifest: str | Path, slice_id: str, spot_ids, coords) -> tuple[np.ndarray, dict]:
    """Read one slice from a JSON manifest, resolving paths relative to it.

    Image centers are round(scale * spatial_xy + offset) in zero-based pixels
    or come from a registered pixels archive with spot_ids and xy arrays.
    Each quadrant contributes RGB means then population standard deviations
    in [0, 1] RGB units, ordered top left to bottom right. Alternatively a
    NumPy archive supplies spot_ids and features in any row order.
    """
    manifest = Path(manifest)
    entries = json.loads(manifest.read_text(encoding='utf-8-sig'))
    if not isinstance(entries, dict) or not isinstance(entries.get(slice_id), dict):
        raise ValueError(f'Missing H&E manifest entry for {slice_id}')
    spec = entries[slice_id]
    if set(spec) == {'features'}:
        kind = 'features'
    elif 'image' in spec and set(spec) <= {'image', 'patch_size', 'scale', 'offset', 'pixels'}:
        kind = 'image'
    else:
        raise ValueError(f'Invalid H&E entry for {slice_id}, specify image with optional geometry or features alone')
    if not isinstance(spec[kind], str) or not spec[kind].strip():
        raise ValueError(f'Invalid H&E {kind} path for {slice_id}')
    path = manifest.parent / spec[kind]
    spots = _spot_ids(spot_ids)
    if kind == 'image':
        centers, geometry = _centers(spec, manifest.parent, spots, coords)
        features, audit = _image_descriptors(path, spec.get('patch_size', 32), centers)
        audit.update(geometry)
    else:
        features, audit = _precomputed(path, spots, 'features'), dict(extractor='precomputed')
    audit.update(slice_id=slice_id, **_file_audit(path), shape=list(features.shape),
                 features_sha256=hashlib.sha256(features.astype('<f4', copy=False).tobytes()).hexdigest())
    return features, audit
