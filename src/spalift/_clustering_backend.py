"""Internal graph helpers relocated without algorithmic changes.

Provenance: the Leiden implementation and its exact validation dependency
closure came from DDBM/code/msm_dbt/clustering.py; embedding_graph came from
DDBM/code/msm_dbt/single_slice_v2/evaluation.py. Keeping these helpers local
removes the unrelated legacy model package from SpaLIFT's import graph.
"""
from __future__ import annotations

import math
import numbers
import warnings
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


@contextmanager
def _legacy_scipy_sparse_boundary():
    """Silence SciPy 1.10's known NumPy 1.25 deprecation at sparse boundaries."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="np.find_common_type is deprecated.*",
            category=DeprecationWarning,
        )
        yield


def _positive_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _integer(name: str, value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _csr_matrix(value: object, name: str, *, square: bool = False) -> sp.csr_matrix:
    with _legacy_scipy_sparse_boundary():
        if sp.issparse(value):
            if value.dtype.kind not in "fiu":
                raise TypeError(f"{name} must contain numeric values")
            sparse_format = getattr(value, "format", None)
            if sparse_format == "dok":
                stored = np.fromiter(value.values(), dtype=value.dtype, count=value.nnz)
                promoted = value.copy()
                promoted._dict = {
                    key: float(stored_value) for key, stored_value in value.items()
                }
                promoted.dtype = np.dtype(np.float64)
            elif sparse_format == "lil":
                stored = np.asarray(
                    [stored_value for row in value.data for stored_value in row],
                    dtype=value.dtype,
                )
                promoted = value.copy()
                promoted_rows = np.empty(value.shape[0], dtype=object)
                for row_index, row in enumerate(value.data):
                    promoted_rows[row_index] = np.asarray(
                        row, dtype=np.float64
                    ).tolist()
                promoted.data = promoted_rows
                promoted.dtype = np.dtype(np.float64)
            else:
                stored = np.asarray(value.data)
                promoted = value.copy()
                # Assigning converted stored values is deliberate: SciPy 1.9's
                # sparse ``astype`` canonicalizes duplicate COO coordinates first.
                promoted.data = stored.astype(np.float64, copy=True)
            if not np.isfinite(stored).all():
                raise ValueError(f"{name} must contain only finite values")
            if np.any(stored < 0):
                raise ValueError(f"{name} must be non-negative")
            # Promote before CSR canonicalization: COO duplicate coordinates are
            # summed by ``tocsr`` and integer dtypes can otherwise overflow.
            matrix = promoted.tocsr(copy=False)
        else:
            array = np.asarray(value)
            if array.ndim != 2:
                raise ValueError(f"{name} must be 2-D")
            if array.dtype.kind not in "fiu":
                raise TypeError(f"{name} must contain numeric values")
            matrix = sp.csr_matrix(array.astype(np.float64, copy=True))
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be 2-D")
    if square and matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square")
    if not np.isfinite(matrix.data).all():
        raise ValueError(f"{name} must contain only finite values")
    if np.any(matrix.data < 0.0):
        raise ValueError(f"{name} must be non-negative")
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def leiden_clusters(
    adjacency: object, resolution: float = 0.5, seed: int = 42
) -> np.ndarray:
    """Return Leiden membership, importing optional graph packages on demand."""
    matrix = _csr_matrix(adjacency, "adjacency", square=True)
    if matrix.shape[0] == 0:
        raise ValueError("adjacency must contain at least one vertex")
    if (matrix != matrix.transpose()).nnz:
        raise ValueError("adjacency must be symmetric")
    parameter = _positive_real("resolution", resolution)
    random_seed = _integer("seed", seed)
    try:
        import igraph
        import leidenalg
    except (ImportError, ModuleNotFoundError) as error:
        raise ImportError(
            "leiden_clusters requires optional dependencies igraph and leidenalg"
        ) from error
    with _legacy_scipy_sparse_boundary():
        upper = sp.triu(matrix, k=0, format="coo")
    edges = list(zip(upper.row.tolist(), upper.col.tolist()))
    graph = igraph.Graph(n=matrix.shape[0], edges=edges, directed=False)
    graph.es["weight"] = upper.data.tolist()
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=parameter,
        seed=random_seed,
    )
    membership = np.asarray(partition.membership, dtype=np.int64)
    if membership.shape != (matrix.shape[0],):
        raise RuntimeError("Leiden backend returned the wrong membership cardinality")
    return membership


def embedding_graph(values,neighbors=15):
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=2 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('embedding must be finite with at least two rows')
    k=min(neighbors,len(values)-1)
    ds,ix=NearestNeighbors(n_neighbors=k+1).fit(values).kneighbors(values)
    rows=[];cols=[];distances=[]
    for row in range(len(values)):
        for distance,column in [(d,c) for d,c in zip(ds[row],ix[row]) if c!=row][:k]:
            rows.append(row);cols.append(column);distances.append(distance)
    distances=np.asarray(distances)
    bandwidth=float(np.median(distances[distances>0])) if np.any(distances>0) else 1.0
    graph=sp.csr_matrix((np.exp(-(distances/bandwidth)**2),(rows,cols)),shape=(len(values),len(values)))
    return graph.maximum(graph.T).tocsr()
