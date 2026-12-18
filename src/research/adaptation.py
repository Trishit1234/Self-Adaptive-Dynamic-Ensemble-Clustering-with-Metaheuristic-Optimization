"""Transparent baseline and measured-performance adaptive ensemble policies."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base_algorithms import ALGORITHMS
from .profile import DatasetProfile


@dataclass
class AdaptationDecision:
    strategy: str
    selected_algorithms: list[str]
    weights: dict[str, float]
    parameters: dict
    reasons: list[str] = field(default_factory=list)


def baseline_adapt(profile: DatasetProfile, n_clusters=None):
    """Readable rule-based adaptation, selected entirely from profile signals."""
    selected = []
    reasons = []
    if profile.n_samples >= 5000:
        selected += ["kmeans", "gaussian_mixture"]
        reasons.append("large sample count favors the available scalable probabilistic/centroid methods")
    else:
        selected += ["kmeans", "agglomerative", "gaussian_mixture"]
        reasons.append("moderate sample count permits exact conventional methods")
    if profile.n_features <= 20 and profile.n_samples <= 2500:
        selected.append("spectral")
        reasons.append("small low-dimensional data permits graph spectral clustering")
    if profile.separation_estimate < 2.2 or profile.density_estimate < 0.4:
        selected += ["dbscan", "optics"]
        reasons.append("local density/separation indicators justify density-based candidates")
    selected = list(dict.fromkeys(a for a in selected if a in ALGORITHMS))
    weight = 1 / len(selected)
    n_clusters = int(n_clusters or profile.estimated_clusters)
    eps = float(np.clip(2.0 * profile.density_estimate, 0.12, 0.8))
    parameters = {"n_clusters": n_clusters, "dbscan_eps": eps,
                  "dbscan_min_samples": max(5, min(20, int(np.log2(profile.n_samples)))),
                  "resource_policy": "bounded quadratic methods"}
    return AdaptationDecision("transparent_baseline", selected,
                              {a: weight for a in selected}, parameters, reasons)


def performance_weights(scores: dict[str, dict], temperature=0.15):
    """Softmax weights over normalized quality/stability with cost/noise penalties."""
    names, utilities = [], []
    for name, score in scores.items():
        silhouette = score.get("silhouette", np.nan)
        db = score.get("davies_bouldin", np.nan)
        stability = score.get("stability", 0.5)
        noise = score.get("noise_ratio", 0.0)
        runtime = max(float(score.get("execution_time", 0.0)), 0.0)
        if not np.isfinite(silhouette):
            continue
        utility = (0.45 * ((silhouette + 1) / 2) +
                   0.25 * (1 / (1 + max(db, 0)) if np.isfinite(db) else 0) +
                   0.30 * np.clip(stability, 0, 1) - 0.15 * np.clip(noise, 0, 1) -
                   0.03 * np.log1p(runtime))
        names.append(name)
        utilities.append(float(utility))
    if not names:
        return {}
    values = np.asarray(utilities) / max(temperature, 1e-8)
    values -= values.max()
    probs = np.exp(values)
    probs /= probs.sum()
    return dict(zip(names, probs.tolist()))


def measured_adapt(profile, scores, n_clusters=3):
    weights = performance_weights(scores)
    if not weights:
        decision = baseline_adapt(profile, n_clusters)
        decision.strategy = "measured_fallback_to_baseline"
        decision.reasons.append("no valid measured score; baseline membership/weights retained")
        return decision
    # Prune tiny weights for a dynamic subset, always retain the strongest two.
    ranked = sorted(weights, key=weights.get, reverse=True)
    selected = [name for name in ranked if weights[name] >= 0.05][:5]
    if len(selected) < min(2, len(ranked)):
        selected = ranked[:2]
    retained = np.asarray([weights[a] for a in selected], dtype=float)
    retained /= retained.sum()
    return AdaptationDecision("measured_performance_and_stability", selected,
                              dict(zip(selected, retained.tolist())),
                              {"n_clusters": int(n_clusters or profile.estimated_clusters),
                               "dbscan_eps": float(np.clip(2.0 * profile.density_estimate, 0.12, 0.8)),
                               "dbscan_min_samples": max(5, min(20, int(np.log2(profile.n_samples))))},
                              ["weights combine silhouette, Davies-Bouldin, stability, noise, and runtime",
                               "low-weight candidates pruned; retained weights renormalized"])
