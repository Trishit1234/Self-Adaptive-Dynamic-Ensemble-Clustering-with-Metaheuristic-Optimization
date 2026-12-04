"""Repeatable benchmark runner and JSON/CSV experiment registry."""
from __future__ import annotations

import json
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.preprocessing import StandardScaler

from .adaptation import baseline_adapt, measured_adapt
from .base_algorithms import ALGORITHMS, default_parameters, run_algorithm
from .ensemble import EnsembleConfig, ensemble_cluster
from .metrics import clustering_metrics, stability_score
from .optimizers import optimize
from .profile import profile_dataset
from .visualization import (plot_clusters, plot_coassociation, plot_convergence,
                            plot_stability, plot_weights)

DATASETS = ("blobs", "moons", "circles", "anisotropic", "noisy")


def generate_dataset(name, n_samples, random_state=42, n_features=2):
    if name == "blobs":
        return make_blobs(n_samples=n_samples, centers=3, n_features=n_features, random_state=random_state)
    if name == "moons":
        return make_moons(n_samples=n_samples, noise=0.08, random_state=random_state)
    if name == "circles":
        return make_circles(n_samples=n_samples, noise=0.06, factor=0.5, random_state=random_state)
    if name == "anisotropic":
        X, y = make_blobs(n_samples=n_samples, centers=3, n_features=2, random_state=random_state)
        transform = np.array([[0.6, -0.6], [-0.4, 0.8]])
        return X @ transform, y
    if name == "noisy":
        X, y = make_blobs(n_samples=n_samples, centers=3, cluster_std=1.8,
                          n_features=2, random_state=random_state)
        rng = np.random.default_rng(random_state)
        outliers = rng.uniform(X.min(axis=0) - 4, X.max(axis=0) + 4,
                               size=(max(1, n_samples // 20), 2))
        labels = np.concatenate([y, np.full(len(outliers), -1)])
        return np.vstack([X, outliers]), labels
    raise ValueError(f"Unknown synthetic dataset {name!r}; use {DATASETS}.")


def save_experiment(record, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    history = output_dir / "experiments.jsonl"
    with history.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=True) + "\n")
    results_path = output_dir / "research_results.csv"
    row = pd.DataFrame([record])
    row.to_csv(results_path, mode="a", header=not results_path.exists(), index=False)
    return history, results_path


def run_trial(dataset="blobs", n_samples=500, repeat=0, random_state=42,
              include_optimizers=True, ga_population=4, ga_generations=1,
              pso_swarm=3, pso_iterations=1, optimization_samples=400,
              artifacts_dir: Path | None = None):
    X, truth = generate_dataset(dataset, n_samples, random_state)
    scaled = StandardScaler().fit_transform(X)
    profile = profile_dataset(scaled, random_state)
    # The k used by k-based algorithms is inferred from feature geometry, never
    # read from the synthetic reference labels.
    n_clusters = profile.estimated_clusters
    params = {"dbscan": {"eps": float(np.clip(2 * profile.density_estimate, .12, .8)),
                         "min_samples": max(5, min(20, int(np.log2(len(scaled)))))}}
    individual = {}
    rows = []
    for i, name in enumerate(ALGORITHMS):
        parameter = default_parameters(name, len(scaled), scaled.shape[1], n_clusters)
        parameter.update(params.get(name, {}))
        result = run_algorithm(name, scaled, parameter, random_state=random_state + i)
        repeated = run_algorithm(name, scaled, parameter, random_state=random_state + i + 1)
        stability = (stability_score(scaled, result.labels, repeated.labels,
                                     random_state=random_state) + 1) / 2
        metrics = clustering_metrics(scaled, result.labels, truth, random_state)
        individual[name] = {"labels": result.labels, "result": result,
                            "repeated_result": repeated, "metrics": metrics,
                            "stability": stability}
        rows.append({"method": name, **metrics, "execution_time": result.execution_time,
                     "error": result.error, "parameters": json.dumps(result.parameters),
                     "stability": stability,
                     "rss_change_mb": result.rss_change_mb})
    if artifacts_dir:
        for name, item in individual.items():
            plot_clusters(X, item["labels"], f"{dataset}: {name}", artifacts_dir / "individual" / f"{name}.png")
    usable = [item["result"] for item in individual.values() if item["result"].error is None]
    # Baseline ensemble: uniform weights over all valid base results.
    baseline_names = tuple(result.algorithm for result in usable)
    if len(baseline_names) < 2:
        raise RuntimeError("Fewer than two base algorithms returned valid results.")
    uniform = {name: 1 / len(baseline_names) for name in baseline_names}
    ensemble_cfg = EnsembleConfig(baseline_names, uniform, n_clusters)
    baseline_ens = ensemble_cluster(scaled, ensemble_cfg, parameters=params,
                                    random_state=random_state, base_results=usable)
    repeated_usable = [item["repeated_result"] for item in individual.values()
                       if item["result"].error is None]
    baseline_repeat = ensemble_cluster(scaled, ensemble_cfg, parameters=params,
                                       random_state=random_state + 1, base_results=repeated_usable)
    baseline_stability = (stability_score(scaled, baseline_ens.labels, baseline_repeat.labels) + 1) / 2
    rule_decision = baseline_adapt(profile, n_clusters)
    rule_config = EnsembleConfig(tuple(rule_decision.selected_algorithms),
                                 rule_decision.weights, n_clusters)
    rule_first = [individual[name]["result"] for name in rule_decision.selected_algorithms
                  if name in individual and individual[name]["result"].error is None]
    rule_repeat = [individual[name]["repeated_result"] for name in rule_decision.selected_algorithms
                   if name in individual and individual[name]["result"].error is None]
    rule_ensemble = ensemble_cluster(scaled, rule_config, parameters=params,
                                     random_state=random_state, base_results=rule_first)
    rule_repeat_ensemble = ensemble_cluster(scaled, rule_config, parameters=params,
                                            random_state=random_state + 1, base_results=rule_repeat)
    rule_stability = (stability_score(scaled, rule_ensemble.labels,
                                      rule_repeat_ensemble.labels) + 1) / 2
    base_scores = {name: {**item["metrics"], "execution_time": item["result"].execution_time,
                           "stability": item["stability"]}
                   for name, item in individual.items() if item["result"].error is None}
    decision = measured_adapt(profile, base_scores, n_clusters)
    dynamic_config = EnsembleConfig(tuple(decision.selected_algorithms), decision.weights, n_clusters)
    selected_first = [individual[name]["result"] for name in decision.selected_algorithms
                      if name in individual and individual[name]["result"].error is None]
    selected_repeat = [individual[name]["repeated_result"] for name in decision.selected_algorithms
                       if name in individual and individual[name]["result"].error is None]
    dynamic = ensemble_cluster(scaled, dynamic_config, parameters=params,
                               random_state=random_state, base_results=selected_first)
    dynamic_repeat = ensemble_cluster(scaled, dynamic_config, parameters=params,
                                      random_state=random_state + 1, base_results=selected_repeat)
    dynamic_stability = (stability_score(scaled, dynamic.labels, dynamic_repeat.labels) + 1) / 2
    methods = [("unweighted_ensemble", baseline_ens.labels, baseline_ens.execution_time,
                baseline_ens.diversity, uniform, baseline_ens, baseline_stability),
               ("baseline_adaptive_ensemble", rule_ensemble.labels, rule_ensemble.execution_time,
                rule_ensemble.diversity, rule_decision.weights, rule_ensemble, rule_stability),
               ("dynamic_ensemble", dynamic.labels, dynamic.execution_time,
                dynamic.diversity, decision.weights, dynamic, dynamic_stability)]
    optimization = {}
    if include_optimizers:
        # Optimizers work on a seeded data subsample and their best solution is
        # then evaluated on the whole dataset. This bounds metaheuristic cost.
        opt_idx = np.random.default_rng(random_state).choice(len(scaled), min(optimization_samples, len(scaled)), replace=False)
        for strategy, kwargs in (("ga", {"population_size": ga_population, "generations": ga_generations}),
                                 ("pso", {"swarm_size": pso_swarm, "iterations": pso_iterations})):
            opt = optimize(scaled[opt_idx], strategy=strategy, random_state=random_state,
                           max_samples=optimization_samples, **kwargs)
            final = ensemble_cluster(scaled, opt.best_config, parameters=params,
                                     random_state=random_state + 200)
            search_repeat = [item["repeated_result"] for name, item in individual.items()
                            if name in opt.best_config.algorithms and item["result"].error is None]
            opt_repeat = ensemble_cluster(scaled, opt.best_config, parameters=params,
                                          random_state=random_state + 201, base_results=search_repeat)
            opt_stability = (stability_score(scaled, final.labels, opt_repeat.labels) + 1) / 2
            optimization[strategy] = {"fitness": opt.best_fitness, "details": opt.best_details,
                                      "config": {"algorithms": opt.best_config.algorithms,
                                                 "weights": opt.best_config.weights,
                                                 "n_clusters": opt.best_config.n_clusters,
                                                 "threshold": opt.best_config.threshold,
                                                 "algorithm_parameters": opt.best_config.algorithm_parameters},
                                      "convergence": opt.convergence, "evaluations": opt.evaluations,
                                      "search_parameters": kwargs}
            methods.append((f"{strategy}_optimized_ensemble", final.labels,
                            final.execution_time, final.diversity, final.weights, final, opt_stability))
    ensemble_stabilities = {}
    for method, labels, elapsed, diversity, member_weights, _ensemble, stability in methods:
        rows.append({"method": method,
                     **clustering_metrics(scaled, labels, truth, random_state),
                     "execution_time": elapsed, "ensemble_diversity": diversity,
                     "weights": json.dumps(member_weights), "stability": stability})
        ensemble_stabilities[method] = stability
        if artifacts_dir:
            plot_clusters(X, labels, f"{dataset}: {method}",
                          artifacts_dir / "ensemble" / f"{method}.png")
            plot_coassociation(_ensemble.coassociation,
                               artifacts_dir / "consensus" / f"{method}_coassociation.png")
            plot_weights(member_weights, artifacts_dir / "weights" / f"{method}.png")
    if artifacts_dir:
        plot_stability({**{name: item["stability"] for name, item in individual.items()},
                        **ensemble_stabilities},
                       artifacts_dir / "stability.png")
        for strategy, details in optimization.items():
            plot_convergence(details["convergence"], f"{strategy.upper()} convergence",
                             artifacts_dir / "convergence" / f"{strategy}.png")
    return {"experiment_id": str(uuid.uuid4()), "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset, "n_samples": len(X), "repeat": repeat,
            "random_state": random_state, "profile": profile.to_dict(),
            "adaptation": {
                "baseline": {"strategy": rule_decision.strategy,
                             "selected_algorithms": rule_decision.selected_algorithms,
                             "weights": rule_decision.weights, "parameters": rule_decision.parameters,
                             "reasons": rule_decision.reasons},
                "measured": {"strategy": decision.strategy,
                             "selected_algorithms": decision.selected_algorithms,
                             "weights": decision.weights, "parameters": decision.parameters,
                             "reasons": decision.reasons}},
            "optimization": optimization, "results": rows,
            "environment": {"python": platform.python_version(), "platform": platform.platform()}}


def run_experiments(output_dir: Path, datasets=("blobs", "moons", "circles"),
                    sample_sizes=(500, 1000), repeats=1, random_state=42,
                    include_optimizers=True, progress_callback=None, **optimizer_options):
    all_records = []
    total = len(datasets) * len(sample_sizes) * repeats
    for dataset in datasets:
        for size in sample_sizes:
            for repeat in range(repeats):
                seed = random_state + repeat
                trial_id = str(uuid.uuid4())
                record = run_trial(dataset, size, repeat, seed, include_optimizers,
                                   artifacts_dir=output_dir / "visualizations" / trial_id,
                                   **optimizer_options)
                record["experiment_id"] = trial_id
                save_experiment(record, output_dir)
                all_records.append(record)
                if progress_callback:
                    progress_callback(len(all_records), total, dataset, size, repeat)
    rows = [{"experiment_id": record["experiment_id"], "dataset": record["dataset"],
             "n_samples": record["n_samples"], "repeat": record["repeat"], **result}
            for record in all_records for result in record["results"]]
    flat = pd.DataFrame(rows)
    if not flat.empty:
        flat.to_csv(output_dir / "research_results_long.csv", index=False)
        keys = ["dataset", "n_samples", "method"]
        summary = flat.groupby(keys).agg(
            **{f"{column}_{stat}": (column, stat) for column in
               ("silhouette", "davies_bouldin", "calinski_harabasz", "ari", "nmi",
                "ami", "execution_time", "noise_ratio") for stat in ("mean", "std", "count")})
        summary.to_csv(output_dir / "research_summary.csv")
        paired_rows = []
        ensemble_methods = ["unweighted_ensemble", "baseline_adaptive_ensemble", "dynamic_ensemble",
                            "ga_optimized_ensemble", "pso_optimized_ensemble"]
        for (data_name, n_rows), subset in flat.groupby(["dataset", "n_samples"]):
            for method in ensemble_methods:
                for metric in ("silhouette", "ari", "execution_time"):
                    base = subset[subset.method == "kmeans"].set_index("repeat")[metric]
                    candidate = subset[subset.method == method].set_index("repeat")[metric]
                    pair = pd.concat([base, candidate], axis=1, keys=["base", "candidate"]).dropna()
                    p_value = np.nan
                    if len(pair) >= 2 and np.any(pair.base.to_numpy() != pair.candidate.to_numpy()):
                        try:
                            p_value = float(wilcoxon(pair.candidate, pair.base).pvalue)
                        except ValueError:
                            pass
                    paired_rows.append({"dataset": data_name, "n_samples": n_rows,
                                        "candidate": method, "baseline": "kmeans",
                                        "metric": metric, "paired_trials": len(pair),
                                        "mean_difference": float((pair.candidate - pair.base).mean()) if len(pair) else np.nan,
                                        "wilcoxon_p_value": p_value})
        pd.DataFrame(paired_rows).to_csv(output_dir / "paired_statistical_comparisons.csv", index=False)
    return flat, all_records
