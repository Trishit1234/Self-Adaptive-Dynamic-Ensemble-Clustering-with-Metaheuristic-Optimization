"""DBSCAN clustering with explicit per-shape neighborhood settings."""
from sklearn.cluster import DBSCAN


def run_dbscan(X, dataset_name: str):
    # X is standardized. These are starting settings for the known synthetic shapes.
    eps = {"blobs": 0.55, "moons": 0.25, "circles": 0.20}[dataset_name]
    return DBSCAN(eps=eps, min_samples=5, n_jobs=-1).fit_predict(X)
