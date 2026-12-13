"""Seven-context S2 reference preparation with explicit, separate sample identities.

Each task contains three paired anchors and one observed query modality. Full
sample IDs such as ``13_S1`` and ``13_S2`` remain distinct even when barcodes or
coordinates coincide. Pair alignment happens only within a declared sample.
Only X, identities, spatial coordinates and annotation availability are read.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..data import Context, Preprocessor, fit_preprocessors, load_contexts

GRID_SIZE = 4
VARIANCE_EPSILON = 1e-12

TASK_LAYOUTS = {
    "rna_to_atac": {
        "paired_slices": ("11_S1", "18_S1", "13_S2"),
        "query_key": "13_S1/rna", "forbidden_key": "13_S1/atac",
        "reference_slice": "13_S2",
    },
    "atac_to_rna": {
        "paired_slices": ("11_S1", "13_S1", "18_S2"),
        "query_key": "18_S1/atac", "forbidden_key": "18_S1/rna",
        "reference_slice": "18_S2",
    },
}


def _block_ids(coordinates: np.ndarray) -> np.ndarray:
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) < 5:
        raise ValueError("spatial split requires at least five spots with N x 2 coordinates")
    if not np.isfinite(coordinates).all():
        raise ValueError("spatial coordinates must be finite")
    minimum = coordinates.min(axis=0)
    width = coordinates.max(axis=0) - minimum
    normalized = np.divide(coordinates - minimum, width, out=np.zeros_like(coordinates), where=width > 0)
    bins = np.minimum(np.floor(normalized * GRID_SIZE).astype(np.int64), GRID_SIZE - 1)
    return bins[:, 0] * GRID_SIZE + bins[:, 1]


def spatial_block_split(coords: np.ndarray, seed: int = 20261013) -> dict[str, np.ndarray]:
    """Split a shuffled 4 x 4 grid into approximately 60/20/20% of spots.

    This reproduces the original spatial validation partition. S2 training
    later merges the two other partitions, keeping each block intact.
    """
    block_ids = _block_ids(coords)
    blocks, counts = np.unique(block_ids, return_counts=True)
    if len(blocks) < 5:
        raise ValueError("spatial split requires at least five occupied grid blocks")
    order = np.random.default_rng(seed).permutation(len(blocks))
    blocks, counts = blocks[order], counts[order]
    cumulative = np.cumsum(counts)
    n = len(block_ids)
    candidates = [
        (first, second)
        for first in range(1, len(blocks) - 1)
        for second in range(first + 1, len(blocks))
        if cumulative[first - 1] >= 2
    ]
    first, second = min(
        candidates,
        key=lambda pair: (
            (cumulative[pair[0] - 1] / n - 0.6) ** 2
            + ((cumulative[pair[1] - 1] - cumulative[pair[0] - 1]) / n - 0.2) ** 2
            + ((n - cumulative[pair[1] - 1]) / n - 0.2) ** 2,
            pair,
        ),
    )
    return {
        name: np.flatnonzero(np.isin(block_ids, selected)).astype(np.int64)
        for name, selected in [
            ("train", blocks[:first]),
            ("validation", blocks[first:second]),
            ("test", blocks[second:]),
        ]
    }


def _align_pair(reference: Context, other: Context) -> None:
    """Align all ATAC row payloads to the paired RNA identity order."""
    lookup = {spot: i for i, spot in enumerate(other.spots)}
    order = np.asarray([lookup[spot] for spot in reference.spots], dtype=np.int64)
    other.matrix = other.matrix[order].tocsr()
    other.spots = other.spots[order]
    other.coordinates = other.coordinates[order]


def _semantic_sha256(context: Context) -> str:
    """Fingerprint only loaded visible values, never the containing H5AD bytes.

    Canonical CSR storage and fixed little-endian numeric types make this
    independent of HDF5 compression, sparse storage widths, and unread layers.
    Spot/gene strings are length-prefixed UTF-8, so boundaries are unambiguous.
    The paired ATAC context has already been aligned to the RNA row order.
    """
    digest = hashlib.sha256(b"cross-modal-visible-context-v1\0")
    matrix = context.matrix.copy()
    matrix.sum_duplicates()
    matrix.sort_indices()
    matrix.eliminate_zeros()

    def numeric(name: str, values: np.ndarray, dtype: str) -> None:
        array = np.ascontiguousarray(values, dtype=np.dtype(dtype))
        digest.update(name.encode("ascii") + b"\0")
        digest.update(np.asarray([array.ndim, *array.shape], dtype="<i8").tobytes())
        digest.update(memoryview(array).cast("B"))

    numeric("matrix_shape", np.asarray(matrix.shape), "<i8")
    numeric("data", matrix.data, "<f8")
    numeric("indices", matrix.indices, "<i8")
    numeric("indptr", matrix.indptr, "<i8")
    for name, strings in [("spots", context.spots), ("genes", context.genes)]:
        digest.update(name.encode("ascii") + b"\0")
        digest.update(len(strings).to_bytes(8, "little"))
        for value in strings:
            encoded = str(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    numeric("coordinates", context.coordinates, "<f8")
    numeric("availability", context.available, "u1")
    return digest.hexdigest()


def _subset_audit(context, indices, block_ids=None):
    return {
        "count": int(len(indices)),
        "fraction": float(len(indices) / len(context.spots)),
        "indices": indices.tolist(),
        "spot_ids": context.spots[indices].tolist(),
        "blocks": [] if block_ids is None else np.unique(block_ids[indices]).tolist(),
    }


def _path(directory: Path, key: str) -> Path:
    sample_id, modality = key.split("/")
    suffix = "spatial_rna" if modality == "rna" else "genescore_spatial_rna"
    return directory / f"{sample_id}_{suffix}.h5ad"


def prepare_task(data_dir: str | Path, direction: str, seed: int = 20261013,
                 hvg_count: int = 3000) -> dict:
    """Prepare seven visible contexts with direction-specific preprocessing.

    Context keys use full sample IDs. Paired train indices combine prior train
    and test blocks, validation retains prior validation blocks, and every test
    index array is empty. The query source uses all its observed rows for fit.
    Main evaluation masks cover annotation availability; supported masks use
    pooled positive variance from all three paired training sets only.

    ``slice_ids`` maps the four sorted sample names to 0..3. Validation weights
    are fixed at 0.6 for the S2 reference and 0.2 for each S1 anchor. ``audit``
    records these contracts and fingerprints already-loaded canonical values.
    """
    if direction not in TASK_LAYOUTS:
        raise ValueError("direction must be rna_to_atac or atac_to_rna")
    if isinstance(hvg_count, bool) or not isinstance(hvg_count, (int, np.integer)) or hvg_count < 1:
        raise ValueError("hvg_count must be a positive integer")
    directory = Path(data_dir)
    layout = TASK_LAYOUTS[direction]
    paired_slices = list(layout["paired_slices"])
    query_key, reference_slice = layout["query_key"], layout["reference_slice"]
    visible_keys = [f"{sample_id}/{modality}" for sample_id in paired_slices for modality in ["rna", "atac"]]
    visible_keys.append(query_key)
    sample_names = sorted({key.split("/")[0] for key in visible_keys})
    slice_ids = {sample_id: index for index, sample_id in enumerate(sample_names)}
    validation_weights = {sample_id: .6 if sample_id == reference_slice else .2 for sample_id in paired_slices}
    specs = []
    for key in visible_keys:
        sample_id, modality = key.split("/")
        specs.append(dict(slice=sample_id, modality=modality, path=str(_path(directory, key))))
    config = SimpleNamespace(contexts=specs, seed=seed, split_seed=seed,
                             max_rows=None, max_features=None,
                             validation_fraction=0.2, test_fraction=0.0)
    loaded, accesses = load_contexts(config, inference=True)
    contexts = {context.key: context for context in loaded}
    splits = {}
    for sample_id in paired_slices:
        rna, atac = contexts[f"{sample_id}/rna"], contexts[f"{sample_id}/atac"]
        _align_pair(rna, atac)
        old_split = spatial_block_split(rna.coordinates, seed)
        split = {
            "train": np.sort(np.concatenate([old_split["train"], old_split["test"]])).astype(np.int64),
            "validation": old_split["validation"].copy(),
            "test": np.empty(0, dtype=np.int64),
        }
        for context in (rna, atac):
            context.train_indices = split["train"].copy()
            context.val_indices = split["validation"].copy()
            context.test_indices = split["test"].copy()
        block_ids = _block_ids(rna.coordinates)
        splits[sample_id] = {
            "role": "paired_S2_reference" if sample_id == reference_slice else "paired_S1_anchor",
            "grid": [GRID_SIZE, GRID_SIZE],
            "occupied_blocks": int(len(np.unique(block_ids))),
            "method": "sample-specific prior coordinate-block train plus test; prior validation preserved",
            "subsets": {name: _subset_audit(rna, indices, block_ids) for name, indices in split.items()},
        }
    query = contexts[query_key]
    query.train_indices = np.arange(len(query.spots), dtype=np.int64)
    query.val_indices = np.empty(0, dtype=np.int64)
    query.test_indices = np.empty(0, dtype=np.int64)
    splits[query.slice] = {
        "role": "query_S1_source",
        "method": "all observed query-source rows; no validation or test",
        "subsets": {name: _subset_audit(query, indices) for name, indices in [
            ("train", query.train_indices), ("validation", query.val_indices), ("test", query.test_indices)]},
    }

    preprocessors = fit_preprocessors(loaded, target_sum=1e4)
    evaluation_masks, supported_masks, hvg_by_modality = {}, {}, {}
    for modality, preprocessor in preprocessors.items():
        paired = [contexts[f"{sample_id}/{modality}"] for sample_id in paired_slices]
        paired_training = Preprocessor.fit(
            [context.matrix[context.train_indices] for context in paired],
            preprocessor.available, target_sum=1e4,
        )
        evaluation_masks[modality] = preprocessor.available.copy()
        supported_masks[modality] = preprocessor.available & (paired_training.variance > VARIANCE_EPSILON)
        candidates = np.flatnonzero(preprocessor.available & (preprocessor.variance > VARIANCE_EPSILON))
        ranking = np.lexsort((candidates, -preprocessor.variance[candidates]))
        hvg_by_modality[modality] = candidates[ranking[:hvg_count]].astype(np.int64)
    hvg_indices = np.unique(np.concatenate(list(hvg_by_modality.values()))).astype(np.int64)
    audit = {
        "protocol": "s2-reference-prediction-v1",
        "direction": direction, "seed": int(seed),
        "paired_slices": paired_slices.copy(), "query_key": query_key,
        "reference_slice": reference_slice, "slice_ids": slice_ids.copy(),
        "validation_weights": validation_weights.copy(),
        "sample_identity_rule": "full S1/S2 sample ID plus barcode; pair only within declared sample",
        "visible_contexts": visible_keys,
        "forbidden_context": layout["forbidden_key"],
        "forbidden_path": str(_path(directory, layout["forbidden_key"])),
        "forbidden_target_opened": False, "paired_layers_read": False, "labels_read": False,
        "accesses": accesses,
        "semantic_hash_version": 1,
        "semantic_sha256": {context.key: _semantic_sha256(context) for context in loaded},
        "gene_count": int(query.matrix.shape[1]), "splits": splits,
        "normalization": {
            "expression": "log1p(10000 * X / sum(X over available genes))",
            "rna_availability": "all genes",
            "atac_availability": "fixed annotation mask, identical in every visible ATAC context",
            "library_sizes": "recomputed from each observed X; zero rows remain zero",
            "fit_contexts": {modality: {context.key: int(len(context.train_indices))
                for context in loaded if context.modality == modality} for modality in preprocessors},
        },
        "hvg": {
            "count_per_modality_requested": int(hvg_count),
            "indices_by_modality": {key: indices.tolist() for key, indices in hvg_by_modality.items()},
            "union_count": int(len(hvg_indices)),
            "ranking": "descending fitted log-normalized variance; gene index breaks ties",
        },
        "evaluation": {
            "mask_source": "all annotation-available genes, independent of training expression",
            "supported_mask_source": "positive log-normalized variance in three pooled paired training sets only",
            "variance_epsilon": VARIANCE_EPSILON,
            "gene_counts": {key: int(mask.sum()) for key, mask in evaluation_masks.items()},
            "supported_gene_counts": {key: int(mask.sum()) for key, mask in supported_masks.items()},
        },
    }
    return dict(contexts=contexts, preprocessors=preprocessors, hvg_indices=hvg_indices,
                evaluation_masks=evaluation_masks, supported_evaluation_masks=supported_masks,
                paired_slices=paired_slices, query_key=query_key, direction=direction,
                reference_slice=reference_slice, slice_ids=slice_ids,
                validation_weights=validation_weights, audit=audit)
