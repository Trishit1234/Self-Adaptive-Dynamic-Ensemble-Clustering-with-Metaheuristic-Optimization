"""Internal/external measures and stability-aware objective utilities."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)


def clustering_metrics(X, labels, reference_labels=None, random_state=42):
    X, labels = np.asarray(X), np.asarray(labels)
    keep = labels != -1
    usable = labels[keep]
    unique = np.unique(usable)
    out = {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan,
           "ari": np.nan, "nmi": np.nan, "ami": np.nan,
           "cluster_count": int(len(unique)), "noise_ratio": float(1 - keep.mean())}
    if len(unique) >= 2 and len(unique) < len(usable):
        try:
            indices = np.flatnonzero(keep)
            if len(indices) > 2000:
                rng = np.random.default_rng(random_state)
                indices = rng.choice(indices, 2000, replace=False)
            out["silhouette"] = float(silhouette_score(X[indices], labels[indices]))
            out["davies_bouldin"] = float(davies_bouldin_score(X[keep], usable))
            out["calinski_harabasz"] = float(calinski_harabasz_score(X[keep], usable))
        except (ValueError, FloatingPointError):
            pass
    if reference_labels is not None:
        reference_labels = np.asarray(reference_labels)
        out["ari"] = float(adjusted_rand_score(reference_labels, labels))
        out["nmi"] = float(normalized_mutual_info_score(reference_labels, labels))
        out["ami"] = float(adjusted_mutual_info_score(reference_labels, labels))
    return out


def stability_score(X, labels_a, labels_b, random_state=42, sample_size=2000):
    """ARI between repeated fits; labels are permutation invariant."""
    if len(labels_a) > sample_size:
        idx = np.random.default_rng(random_state).choice(len(labels_a), sample_size, replace=False)
        labels_a, labels_b = np.asarray(labels_a)[idx], np.asarray(labels_b)[idx]
    return float(adjusted_rand_score(labels_a, labels_b))
