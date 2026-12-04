"""Agglomerative hierarchical clustering, with a bounded large-data path."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestCentroid

MAX_TRAINING_SAMPLES = 2_500


def run_hierarchical(X, n_clusters: int, random_state: int = 42):
    """Fit exactly, or fit a random subset and assign remaining points.

    Exact agglomerative clustering can require quadratic memory. Above the limit,
    a representative subset is clustered and nearest-centroid assignment gives
    labels for every row without building a 10,000 by 10,000 distance matrix.
    """
    if len(X) <= MAX_TRAINING_SAMPLES:
        return AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X)
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(len(X), size=MAX_TRAINING_SAMPLES, replace=False))
    subset_labels = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X[indices])
    assigner = NearestCentroid()
    assigner.fit(X[indices], subset_labels)
    return assigner.predict(X)
