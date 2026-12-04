"""Clustering metrics with safe handling for noise and degenerate labels."""
import time

import numpy as np
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)


def evaluate(X, labels, random_state: int = 42):
    labels = np.asarray(labels)
    # Noise (-1) is not a cluster for these metrics; exclude it consistently.
    keep = labels != -1
    X_eval, labels_eval = X[keep], labels[keep]
    cluster_count = len(np.unique(labels_eval))
    result = {"silhouette_score": np.nan, "davies_bouldin_index": np.nan,
              "calinski_harabasz_index": np.nan, "clusters_found": cluster_count,
              "noise_points": int(np.sum(~keep))}
    if cluster_count < 2 or cluster_count >= len(labels_eval):
        return result
    try:
        # Silhouette is quadratic; sample at most 2,000 points on large datasets.
        sample_size = min(2_000, len(labels_eval))
        result["silhouette_score"] = silhouette_score(
            X_eval, labels_eval, sample_size=sample_size if sample_size < len(labels_eval) else None,
            random_state=random_state)
        result["davies_bouldin_index"] = davies_bouldin_score(X_eval, labels_eval)
        result["calinski_harabasz_index"] = calinski_harabasz_score(X_eval, labels_eval)
    except (ValueError, FloatingPointError):
        # Keep unavailable metrics as NaN and retain the rest of the results.
        pass
    return result


def timed_run(function, *args, **kwargs):
    start = time.perf_counter()
    labels = function(*args, **kwargs)
    return labels, time.perf_counter() - start
