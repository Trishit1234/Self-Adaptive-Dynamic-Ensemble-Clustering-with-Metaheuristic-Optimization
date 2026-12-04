"""Dataset cleaning and transparent feature profiling for adaptation."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


@dataclass
class DatasetProfile:
    n_samples: int
    n_features: int
    duplicate_rows: int
    missing_values: int
    outlier_fraction: float
    density_estimate: float
    dimensionality_ratio: float
    separation_estimate: float
    recommended_algorithms: list[str]
    estimated_clusters: int = 2

    def to_dict(self):
        return asdict(self)


def clean_and_scale(data: pd.DataFrame | np.ndarray, feature_columns=None,
                    drop_duplicates: bool = True):
    """Return finite numeric features, scaled values, and cleaning metadata.

    Non-numeric columns are ignored unless explicitly selected. Missing numeric
    cells are median-imputed; constant columns are removed before scaling.
    """
    if isinstance(data, pd.DataFrame):
        frame = data.loc[:, feature_columns].select_dtypes(include=[np.number]) if feature_columns else data.select_dtypes(include=[np.number])
        frame = frame.replace([np.inf, -np.inf], np.nan)
        missing = int(frame.isna().sum().sum())
        duplicates = int(frame.duplicated().sum())
        if drop_duplicates:
            frame = frame.drop_duplicates()
        if frame.shape[1] == 0:
            raise ValueError("No numeric feature columns were found.")
        values = SimpleImputer(strategy="median").fit_transform(frame)
        names = list(frame.columns)
    else:
        values = np.asarray(data, dtype=float)
        if values.ndim != 2 or not values.shape[1]:
            raise ValueError("Expected a two-dimensional feature matrix.")
        values[~np.isfinite(values)] = np.nan
        missing = int(np.isnan(values).sum())
        duplicates = int(pd.DataFrame(values).duplicated().sum())
        if drop_duplicates:
            values = pd.DataFrame(values).drop_duplicates().to_numpy()
        values = SimpleImputer(strategy="median").fit_transform(values)
        names = [f"feature_{i + 1}" for i in range(values.shape[1])]
    variances = np.var(values, axis=0)
    keep = variances > 1e-12
    values = values[:, keep]
    names = [name for name, retained in zip(names, keep) if retained]
    if not values.shape[1]:
        raise ValueError("All features are constant after cleaning.")
    scaled = StandardScaler().fit_transform(values)
    metadata = {"feature_names": names, "missing_values": missing,
                "duplicate_rows": duplicates, "input_rows": int(len(data)),
                "clean_rows": int(len(values)), "removed_constant_features": int((~keep).sum())}
    return values, scaled, metadata


def profile_dataset(X: np.ndarray, random_state: int = 42) -> DatasetProfile:
    """Estimate interpretable dataset properties without ground-truth labels."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 3:
        raise ValueError("Profiling needs at least three rows and one feature.")
    n, d = X.shape
    sample = X
    if n > 3000:
        sample = X[np.random.default_rng(random_state).choice(n, 3000, replace=False)]
    k = min(6, len(sample))
    distances, _ = NearestNeighbors(n_neighbors=k).fit(sample).kneighbors(sample)
    local_scale = float(np.median(distances[:, -1]))
    spread = float(np.median(np.std(sample, axis=0)))
    # Variance ratio across first principal component is a simple dimension proxy.
    centered = sample - sample.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    dim_ratio = float((singular[0] ** 2) / max(np.sum(singular ** 2), 1e-12))
    separation = float(spread / max(local_scale, 1e-12))
    outlier_input = sample if len(sample) <= 2000 else sample[:2000]
    outlier_fraction = float(np.mean(IsolationForest(contamination="auto", random_state=random_state,
                                                       n_estimators=100).fit_predict(outlier_input) == -1))
    # A small internal silhouette sweep provides a rough k estimate, not truth.
    cluster_sample = sample[:min(600, len(sample))]
    best_k, best_score = 2, -np.inf
    for candidate in range(2, min(7, len(cluster_sample) - 1)):
        candidate_labels = KMeans(n_clusters=candidate, n_init=3,
                                  random_state=random_state).fit_predict(cluster_sample)
        try:
            score = silhouette_score(cluster_sample, candidate_labels,
                                     sample_size=min(500, len(cluster_sample)),
                                     random_state=random_state)
            if score > best_score:
                best_k, best_score = candidate, score
        except ValueError:
            continue
    recommendations = ["minibatch_kmeans", "birch"] if n >= 5000 else ["kmeans", "agglomerative"]
    if dim_ratio < .75:
        recommendations.append("gaussian_mixture")
    if local_scale / max(spread, 1e-12) < .35:
        recommendations.extend(["dbscan", "optics"])
    if n <= 2000 and d <= 20:
        recommendations.append("spectral")
    return DatasetProfile(n, d, 0, 0, outlier_fraction, local_scale,
                          dim_ratio, separation, list(dict.fromkeys(recommendations)), best_k)


def load_csv(path, feature_columns=None):
    frame = pd.read_csv(path)
    raw, scaled, metadata = clean_and_scale(frame, feature_columns=feature_columns)
    metadata["source"] = str(path)
    metadata["statistics"] = pd.DataFrame(raw, columns=metadata["feature_names"]).describe().to_dict()
    metadata["profile"] = profile_dataset(scaled).to_dict()
    return raw, scaled, metadata
