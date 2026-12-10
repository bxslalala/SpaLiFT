"""Distance-pruned symmetric spatial graphs and exact two-hop loss batches."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from scipy.spatial.distance import cdist
import torch


def _coordinates(coords) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] == 0 or coords.shape[1] == 0 or not np.isfinite(coords).all():
        raise ValueError("coords must be a nonempty finite (N, spatial_dimensions) array")
    return coords


def _check_distance_factor(distance_factor):
    if isinstance(distance_factor, bool) or not isinstance(distance_factor, Real) or not np.isfinite(distance_factor) or distance_factor <= 0:
        raise ValueError("distance_factor must be finite and positive")


def _cutoff_from_distances(distances, distance_factor) -> float:
    positive = np.where(distances > 0, distances, np.inf).min(axis=1)
    positive = positive[np.isfinite(positive)]
    cutoff = float(distance_factor * np.median(positive)) if len(positive) else 0.
    if not np.isfinite(cutoff):
        raise ValueError("estimated distance cutoff must be finite")
    return cutoff


def estimate_distance_cutoff(coords, distance_factor=3.0) -> float:
    """Fit the spacing threshold on training coordinates, for reuse on validation.

    Use positive per-row nearest distances; an all-coincident slice gives zero.
    Pairwise distance computation uses O(N squared) memory.
    """
    coords = _coordinates(coords)
    _check_distance_factor(distance_factor)
    return _cutoff_from_distances(cdist(coords, coords), distance_factor)


def build_graph(coords, neighbors=8, distance_factor=3.0, *, distance_cutoff=None) -> torch.Tensor:
    """Build a CPU D^-1/2 A D^-1/2 COO graph with unit pre-normalization loops.

    Unlike a union kNN graph, mutual kNN keeps both symmetry and the maximum
    number of nonself neighbors; nodes without mutual neighbors retain self-loops.
    Equal distances break by global row index. The cutoff uses the median of
    per-row nearest strictly positive distances, so duplicates do not set it to zero.
    Supply a training-fitted distance_cutoff to keep validation geometry on the
    same distance scale. Explicit zero permits only coincident nonself neighbors.
    Dense pairwise distances use O(N squared) memory, appropriate for the S1 slice.
    """
    coords = _coordinates(coords)
    if isinstance(neighbors, bool) or not isinstance(neighbors, Integral) or neighbors < 1:
        raise ValueError("neighbors must be a positive integer")
    _check_distance_factor(distance_factor)
    if distance_cutoff is not None and (isinstance(distance_cutoff, bool) or not isinstance(distance_cutoff, Real)
                                        or not np.isfinite(distance_cutoff) or distance_cutoff < 0):
        raise ValueError("distance_cutoff must be finite and nonnegative")
    n = len(coords)
    distances = cdist(coords, coords)
    cutoff = (_cutoff_from_distances(distances, distance_factor) if distance_cutoff is None
              else float(distance_cutoff))
    np.fill_diagonal(distances, np.inf)
    # Stable sort makes tied distances use ascending global indices.
    order = np.argsort(distances, axis=1, kind="stable")[:, :min(int(neighbors), n - 1)]
    directed = np.zeros((n, n), dtype=bool)
    for row in range(n):
        selected = order[row]
        selected = selected[distances[row, selected] <= cutoff]
        directed[row, selected] = True
    adjacency = directed & directed.T
    np.fill_diagonal(adjacency, True)
    degree = adjacency.sum(axis=1)
    rows, columns = np.nonzero(adjacency)
    weights = (1. / np.sqrt(degree[rows] * degree[columns])).astype(np.float32)
    return torch.sparse_coo_tensor(torch.from_numpy(np.stack((rows, columns))),
                                   torch.from_numpy(weights), (n, n)).coalesce()


def two_hop_batch(graph: torch.Tensor, centers) -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
    """Extract all two-hop dependencies without recalculating normalized weights.

    Returned nodes are sorted global indices; local centers retain caller order.
    The induced COO stays on the input graph's device, including for CUDA graphs.
    """
    if not isinstance(graph, torch.Tensor) or graph.layout != torch.sparse_coo:
        raise TypeError("graph must be a sparse COO tensor")
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1] or not graph.is_coalesced():
        raise ValueError("graph must be square and coalesced")
    centers = np.asarray(centers)
    if centers.ndim != 1 or not len(centers):
        raise ValueError("centers must be a nonempty one-dimensional array")
    if not np.issubdtype(centers.dtype, np.integer):
        raise TypeError("centers must be integer indices")
    n = graph.shape[0]
    if np.any(centers < 0) or np.any(centers >= n) or len(np.unique(centers)) != len(centers):
        raise ValueError("centers must be unique valid node indices")
    indices = graph.indices()
    included = torch.zeros(n, dtype=torch.bool, device=graph.device)
    included[torch.as_tensor(centers, dtype=torch.long, device=graph.device)] = True
    for _ in range(2):
        neighbors = indices[1, included[indices[0]]]
        included[neighbors] = True
    nodes_tensor = included.nonzero(as_tuple=False).flatten()
    remap = torch.full((n,), -1, dtype=torch.long, device=graph.device)
    remap[nodes_tensor] = torch.arange(len(nodes_tensor), device=graph.device)
    edge_mask = included[indices[0]] & included[indices[1]]
    subgraph = torch.sparse_coo_tensor(remap[indices[:, edge_mask]], graph.values()[edge_mask],
                                     (len(nodes_tensor), len(nodes_tensor)), device=graph.device).coalesce()
    nodes = nodes_tensor.cpu().numpy()
    return nodes, subgraph, np.searchsorted(nodes, centers)
