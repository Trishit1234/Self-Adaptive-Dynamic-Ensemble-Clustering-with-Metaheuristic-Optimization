"""Documented unsupervised multi-objective fitness; no reference labels used."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ensemble import EnsembleConfig, ensemble_cluster
from .metrics import clustering_metrics


@dataclass
class FitnessWeights:
    silhouette: float = 0.30
    davies_bouldin: float = 0.18
    calinski_harabasz: float = 0.10
    stability: float = 0.16
    agreement: float = 0.12
    noise: float = 0.08
    computational_cost: float = 0.06

    def normalized(self):
        values = np.asarray(list(self.__dict__.values()), dtype=float)
        if np.any(values < 0) or values.sum() <= 0:
            raise ValueError("Fitness weights must be non-negative with positive total.")
        return values / values.sum()


def evaluate_ensemble_fitness(X, config: EnsembleConfig, random_state=42,
                              weights: FitnessWeights | None = None,
                              repeated_labels=None, max_samples=2000, parameters=None,
                              measure_stability=True):
    """Return a bounded [0,1]-like utility and a full diagnostic record.

    Silhouette is shifted to [0,1], DB is 1/(1+DB), CH uses a saturating
    log transform, and stability/agreement/noise/cost are similarly bounded.
    Undefined cluster metrics receive zero; degenerate one-cluster outcomes
    receive an explicit utility penalty. Ground-truth labels are never accepted.
    """
    X = np.asarray(X)
    if len(X) > max_samples:
        idx = np.random.default_rng(random_state).choice(len(X), max_samples, replace=False)
        X = X[idx]
    result = ensemble_cluster(X, config, parameters=parameters, random_state=random_state)
    metrics = clustering_metrics(X, result.labels, random_state=random_state)
    sil = (metrics["silhouette"] + 1) / 2 if np.isfinite(metrics["silhouette"]) else 0.0
    db = 1 / (1 + max(0, metrics["davies_bouldin"])) if np.isfinite(metrics["davies_bouldin"]) else 0.0
    ch_raw = metrics["calinski_harabasz"]
    ch = float(np.log1p(max(ch_raw, 0)) / (1 + np.log1p(max(ch_raw, 0)))) if np.isfinite(ch_raw) else 0.0
    if repeated_labels is None and measure_stability:
        repeated = ensemble_cluster(X, config, parameters=parameters,
                                    random_state=random_state + 1)
        repeated_labels = repeated.labels
    stability = 0.5
    if repeated_labels is not None:
        from .metrics import stability_score
        stability = (stability_score(X, result.labels, repeated_labels) + 1) / 2
    # ARI lies in [-1,1]; diversity=1-ARI, so shift agreement to [0,1].
    agreement = float(np.clip((2 - result.diversity) / 2, 0, 1))
    noise = metrics["noise_ratio"]
    cost = float(np.log1p(result.execution_time))
    components = np.array([sil, db, ch, stability, agreement, 1 - noise, 1 / (1 + cost)])
    w = (weights or FitnessWeights()).normalized()
    score = float(np.dot(w, components))
    if metrics["cluster_count"] < 2:
        score *= 0.05
    details = {**metrics, "stability_component": float(stability),
               "agreement_component": float(agreement), "cost_component": float(1 / (1 + cost)),
               "fitness": score, "weights": dict(zip(FitnessWeights().__dict__, w.tolist()))}
    return score, details, result
