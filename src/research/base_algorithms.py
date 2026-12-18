"""Uniform adapters for supported clustering algorithms."""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import psutil
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import (AgglomerativeClustering, DBSCAN, KMeans, OPTICS,
                             SpectralClustering)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid

ALGORITHMS = ("kmeans", "dbscan", "optics", "agglomerative",
              "gaussian_mixture", "spectral")


@dataclass
class ClusterResult:
    algorithm: str
    labels: np.ndarray
    parameters: dict
    execution_time: float
    cluster_count: int
    noise_ratio: float
    error: str | None = None
    rss_change_mb: float = 0.0
    diagnostics: dict = field(default_factory=dict)


def default_parameters(name: str, n_samples: int, n_features: int, n_clusters: int = 3):
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {name!r}; choose from {ALGORITHMS}.")
    return {
        "kmeans": {"n_clusters": n_clusters, "init": "k-means++", "max_iter": 300, "n_init": 10},
        "dbscan": {"eps": 0.35, "min_samples": max(5, min(15, int(np.log2(n_samples)))), "metric": "euclidean"},
        "optics": {"min_samples": max(5, min(15, int(np.log2(n_samples)))), "max_eps": 2.0,
                   "metric": "euclidean", "cluster_method": "xi", "xi": 0.05},
        "agglomerative": {"n_clusters": n_clusters, "linkage": "ward", "metric": "euclidean"},
        "gaussian_mixture": {"n_components": n_clusters, "covariance_type": "full",
                             "init_params": "kmeans", "max_iter": 100},
        "spectral": {"n_clusters": n_clusters, "affinity": "nearest_neighbors",
                     "n_neighbors": min(15, n_samples - 1), "eigen_solver": "arpack",
                     "assign_labels": "kmeans"},
    }[name]


def _fit(name, X, params, random_state):
    if name == "kmeans":
        return KMeans(random_state=random_state, **params).fit_predict(X)
    if name == "dbscan":
        return DBSCAN(n_jobs=-1, **params).fit_predict(X)
    if name == "optics":
        return OPTICS(n_jobs=-1, **params).fit_predict(X)
    if name == "agglomerative":
        return AgglomerativeClustering(**params).fit_predict(X)
    if name == "gaussian_mixture":
        model = GaussianMixture(random_state=random_state, **params).fit(X)
        return model.predict(X)
    if name == "spectral":
        if len(X) > 3000:
            raise ValueError("Spectral clustering is limited to 3,000 rows by the resource policy.")
        return SpectralClustering(random_state=random_state, **params).fit_predict(X)
    raise ValueError(f"Unknown algorithm: {name}")


def _validate_parameters(name, params):
    if name == "kmeans":
        if params.get("n_clusters", 1) < 2 or params.get("max_iter", 1) < 1:
            raise ValueError("K-Means n_clusters must be >=2 and max_iter must be positive.")
    if name == "dbscan" and (params.get("eps", 0) <= 0 or params.get("min_samples", 0) < 1):
        raise ValueError("DBSCAN eps must be positive and min_samples >= 1.")
    if name == "optics" and params.get("min_samples", 0) < 1:
        raise ValueError("OPTICS min_samples must be >= 1.")
    if name in {"agglomerative", "gaussian_mixture", "spectral"}:
        key = "n_clusters" if name != "gaussian_mixture" else "n_components"
        if params.get(key, 1) < 1:
            raise ValueError(f"{name} {key} must be positive.")


def run_algorithm(name: str, X, parameters: dict | None = None,
                  random_state: int = 42, raise_errors: bool = False) -> ClusterResult:
    """Fit one method and return labels plus measured timing/diagnostics.

    Expensive quadratic methods use a bounded subset above 2,500 points, then
    nearest-centroid assignment. The run is therefore explicitly approximate.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("X must be a finite 2D feature array.")
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {name!r}; choose from {ALGORITHMS}.")
    params = dict(parameters or default_parameters(name, len(X), X.shape[1]))
    _validate_parameters(name, params)
    started = time.perf_counter()
    rss_before = psutil.Process().memory_info().rss
    error = None
    diagnostics = {}
    try:
        if name in {"agglomerative", "spectral", "optics"} and len(X) > 2500:
            if name == "spectral" and len(X) > 3000:
                raise ValueError("Spectral clustering is limited to 3,000 rows by the resource policy.")
            rng = np.random.default_rng(random_state)
            indices = np.sort(rng.choice(len(X), 2500, replace=False))
            subset_labels = _fit(name, X[indices], params, random_state)
            if name == "optics":
                assigned = subset_labels != -1
                if assigned.any() and len(np.unique(subset_labels[assigned])):
                    assigner = NearestCentroid().fit(X[indices][assigned], subset_labels[assigned])
                    labels = assigner.predict(X)
                else:
                    labels = np.full(len(X), -1, dtype=int)
                params["resource_approximation"] = "OPTICS fit on 2,500-row subset; non-noise nearest-centroid expansion"
            else:
                assigner = NearestCentroid().fit(X[indices], subset_labels)
                labels = assigner.predict(X)
                params["resource_approximation"] = "fit on 2,500-row subset; nearest-centroid expansion"
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                labels = _fit(name, X, params, random_state)
        if name == "kmeans":
            model = KMeans(random_state=random_state, **params).fit(X)
            diagnostics["inertia"] = float(model.inertia_)
        elif name == "gaussian_mixture":
            model = GaussianMixture(random_state=random_state, **params).fit(X)
            diagnostics.update(aic=float(model.aic(X)), bic=float(model.bic(X)),
                              converged=bool(model.converged_), n_iter=int(model.n_iter_))
        elif name == "optics":
            model = OPTICS(n_jobs=-1, **params).fit(X)
            diagnostics.update(reachability_available=True,
                               reachability=model.reachability_.tolist())
        elif name == "agglomerative" and len(X) <= 2500:
            scipy_method = params.get("linkage", "ward")
            scipy_metric = params.get("metric", "euclidean")
            if scipy_method == "ward" and scipy_metric != "euclidean":
                scipy_metric = "euclidean"
            hierarchy = linkage(X, method=scipy_method, metric=scipy_metric)
            diagnostics["hierarchical_structure"] = hierarchy.tolist()
        elif name == "spectral":
            diagnostics.update(affinity=params.get("affinity", "nearest_neighbors"),
                               eigen_solver=params.get("eigen_solver", "arpack"))
    except Exception as exc:
        if raise_errors:
            raise
        error = f"{type(exc).__name__}: {exc}"
        labels = np.full(len(X), -1, dtype=int)
    elapsed = time.perf_counter() - started
    rss_after = psutil.Process().memory_info().rss
    labels = np.asarray(labels, dtype=int)
    valid = labels != -1
    clusters = len(np.unique(labels[valid]))
    return ClusterResult(name, labels, params, elapsed, clusters,
                         float(np.mean(~valid)), error, (rss_after - rss_before) / (1024 ** 2),
                         diagnostics)
