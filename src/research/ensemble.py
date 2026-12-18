"""Weighted co-association ensembles with dense and sparse consensus paths."""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, SpectralClustering

from .base_algorithms import ALGORITHMS, ClusterResult, default_parameters, run_algorithm


@dataclass
class EnsembleConfig:
    algorithms: tuple[str, ...] = ("kmeans", "dbscan", "optics", "agglomerative",
                                   "gaussian_mixture", "spectral")
    weights: dict[str, float] | None = None
    n_clusters: int = 3
    consensus_method: str = "spectral"
    threshold: float = 0.5
    max_dense_samples: int = 2500
    sparse_neighbors: int = 30
    algorithm_parameters: dict[str, dict] | None = None


@dataclass
class EnsembleResult:
    labels: np.ndarray
    base_results: list[ClusterResult]
    weights: dict[str, float]
    coassociation: sparse.csr_matrix | np.ndarray
    execution_time: float
    consensus_parameters: dict
    diversity: float


def collect_results(X, algorithms, parameters=None, random_state=42):
    parameters = parameters or {}
    n_clusters = int(parameters.get("n_clusters", 3))
    params_by_name = {}
    for name in algorithms:
        params = default_parameters(name, len(X), np.asarray(X).shape[1], n_clusters)
        params.update(parameters.get(name, {}))
        params_by_name[name] = params
    return [run_algorithm(name, X, params_by_name[name], random_state + i)
            for i, name in enumerate(algorithms)]


def _normalize_weights(results, weights):
    raw = np.array([max(0.0, float((weights or {}).get(r.algorithm, 1.0))) for r in results])
    if not len(raw) or raw.sum() == 0:
        raise ValueError("At least one ensemble member must have positive weight.")
    raw /= raw.sum()
    return {r.algorithm: float(w) for r, w in zip(results, raw)}


def coassociation_matrix(labels_list, weights=None, max_dense_samples=2500, n_neighbors=30):
    """Compute weighted co-assignment frequency.

    Dense output is exact. For larger data, agreement is computed on a kNN graph
    and returned sparse; absent edges mean unobserved/unconnected similarity.
    DBSCAN noise points are treated as unassigned, not a shared cluster.
    """
    labels_list = [np.asarray(y) for y in labels_list]
    if not labels_list or any(len(y) != len(labels_list[0]) for y in labels_list):
        raise ValueError("Provide non-empty label arrays of equal length.")
    n = len(labels_list[0])
    w = np.asarray(weights if weights is not None else np.ones(len(labels_list)), dtype=float)
    if len(w) != len(labels_list) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Weights must be non-negative, match labels, and sum positive.")
    w = w / w.sum()
    if n <= max_dense_samples:
        matrix = np.zeros((n, n), dtype=np.float32)
        for weight, labels in zip(w, labels_list):
            valid = labels != -1
            same = (labels[:, None] == labels[None, :]) & valid[:, None] & valid[None, :]
            matrix += weight * same
        np.fill_diagonal(matrix, 1.0)
        return matrix
    k = min(n_neighbors, n - 1)
    # Sample uniformly from all point pairs. This is an unbiased sparse estimate
    # of pairwise agreement and has O(n*k) storage rather than O(n^2).
    rng = np.random.default_rng(42)
    rows = np.repeat(np.arange(n), k)
    cols = rng.integers(0, n, size=len(rows))
    keep = rows != cols
    rows, cols = rows[keep], cols[keep]
    values = np.zeros(len(rows), dtype=np.float32)
    denominator = np.zeros(len(rows), dtype=np.float32)
    for weight, labels in zip(w, labels_list):
        together = (labels[rows] == labels[cols]) & (labels[rows] != -1)
        values += weight * together
        denominator += weight
    numerator = sparse.coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
    denominator = sparse.coo_matrix((denominator, (rows, cols)), shape=(n, n)).tocsr()
    graph = numerator.multiply(denominator.power(-1))
    graph = (graph + graph.T) * 0.5
    graph.setdiag(1.0)
    graph.eliminate_zeros()
    return graph


def _consensus(matrix, n_clusters, method, threshold, random_state):
    n = matrix.shape[0]
    if sparse.issparse(matrix):
        graph = matrix.tocsr(copy=True)
        graph.data[graph.data < threshold] = 0
        graph.eliminate_zeros()
        if method == "agglomerative":
            if n > 2500:
                method = "spectral"
            else:
                dense = graph.toarray()
                return AgglomerativeClustering(n_clusters=n_clusters, linkage="average", metric="precomputed").fit_predict(1 - dense)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Graph is not fully connected")
            return SpectralClustering(n_clusters=n_clusters, affinity="precomputed",
                                      assign_labels="kmeans", random_state=random_state).fit_predict(graph)
    affinity = np.asarray(matrix).copy()
    affinity[affinity < threshold] = 0
    if method == "agglomerative":
        return AgglomerativeClustering(n_clusters=n_clusters, linkage="average", metric="precomputed").fit_predict(1 - affinity)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Graph is not fully connected")
        return SpectralClustering(n_clusters=n_clusters, affinity="precomputed",
                                  assign_labels="kmeans", random_state=random_state).fit_predict(affinity)


def ensemble_cluster(X, config: EnsembleConfig | None = None, parameters=None, random_state=42,
                     base_results=None):
    import time
    config = config or EnsembleConfig()
    unknown = set(config.algorithms) - set(ALGORITHMS)
    if unknown:
        raise ValueError(f"Unsupported ensemble algorithms: {sorted(unknown)}")
    start = time.perf_counter()
    configured_parameters = {"n_clusters": config.n_clusters, **(parameters or {}),
                             **(config.algorithm_parameters or {})}
    results = base_results or collect_results(X, config.algorithms, configured_parameters, random_state)
    results = [r for r in results if r.error is None and len(np.unique(r.labels)) > 1]
    if not results:
        raise ValueError("No base clustering algorithm produced a usable result.")
    weights = _normalize_weights(results, config.weights)
    coassoc = coassociation_matrix([r.labels for r in results],
                                   [weights[r.algorithm] for r in results],
                                   config.max_dense_samples, config.sparse_neighbors)
    labels = _consensus(coassoc, config.n_clusters, config.consensus_method,
                        config.threshold, random_state)
    # Diversity: mean pairwise 1 - ARI is permutation invariant.
    from sklearn.metrics import adjusted_rand_score
    diversity = float(np.mean([1 - adjusted_rand_score(a.labels, b.labels)
                               for i, a in enumerate(results) for b in results[i + 1:]])) if len(results) > 1 else 0.0
    return EnsembleResult(labels, results, weights, coassoc, time.perf_counter() - start,
                          {"method": config.consensus_method, "threshold": config.threshold,
                           "n_clusters": config.n_clusters}, diversity)
