import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from src.research.adaptation import baseline_adapt, performance_weights
from src.research.base_algorithms import ALGORITHMS, default_parameters, run_algorithm
from src.research.ensemble import EnsembleConfig, coassociation_matrix, ensemble_cluster
from src.research.experiments import DATASETS, generate_dataset, run_trial, save_experiment
from src.research.fitness import FitnessWeights, evaluate_ensemble_fitness
from src.research.metrics import clustering_metrics, stability_score
from src.research.optimizers import ConfigCodec, genetic_algorithm, particle_swarm_optimization
from src.research.profile import clean_and_scale, profile_dataset
from src.research.report import generate_report


def test_clean_impute_duplicate_scale_and_profile():
    frame = pd.DataFrame({"x": [1.0, 2.0, 2.0, np.nan], "y": [2.0, 4.0, 4.0, 8.0],
                          "category": ["a", "b", "b", "c"]})
    raw, scaled, meta = clean_and_scale(frame)
    assert len(raw) == 3 and scaled.shape == (3, 2)
    assert meta["missing_values"] == 1 and meta["duplicate_rows"] == 1
    profile = profile_dataset(scaled)
    assert profile.n_samples == 3 and profile.n_features == 2


@pytest.mark.parametrize("name", DATASETS)
def test_synthetic_dataset_families_are_reproducible(name):
    X1, y1 = generate_dataset(name, 60, random_state=2)
    X2, y2 = generate_dataset(name, 60, random_state=2)
    assert X1.shape[1] == 2 and len(X1) == len(y1)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_each_base_algorithm_returns_diagnostics(name):
    X, _ = make_blobs(n_samples=80, centers=3, random_state=4)
    X = StandardScaler().fit_transform(X)
    params = default_parameters(name, len(X), X.shape[1], 3)
    result = run_algorithm(name, X, params, random_state=5)
    assert result.labels.shape == (80,)
    assert result.execution_time >= 0
    assert 0 <= result.noise_ratio <= 1
    assert result.cluster_count >= 0


def test_coassociation_and_consensus_labels():
    labels = [np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])]
    matrix = coassociation_matrix(labels, [0.25, 0.75])
    assert np.allclose(matrix[0, 1], 1) and np.allclose(matrix[0, 2], 0)
    X = np.array([[0.0], [0.1], [4.0], [4.1]])
    out = ensemble_cluster(StandardScaler().fit_transform(X),
                           EnsembleConfig(("kmeans", "agglomerative"),
                                          {"kmeans": .5, "agglomerative": .5}, 2))
    assert len(np.unique(out.labels)) == 2
    assert np.isclose(sum(out.weights.values()), 1)


def test_sparse_coassociation_path_is_bounded_and_normalized():
    rng = np.random.default_rng(8)
    labels = [rng.integers(0, 4, 400), rng.integers(0, 4, 400)]
    matrix = coassociation_matrix(labels, max_dense_samples=100, n_neighbors=12)
    assert matrix.shape == (400, 400) and matrix.nnz < 400 * 400
    assert matrix.data.min() >= 0 and matrix.data.max() <= 1


def test_adaptation_and_fitness_are_bounded():
    X, _ = make_blobs(n_samples=60, centers=3, random_state=10)
    X = StandardScaler().fit_transform(X)
    profile = profile_dataset(X)
    assert baseline_adapt(profile).selected_algorithms
    weights = performance_weights({"a": {"silhouette": .5, "davies_bouldin": .5,
                                           "stability": .8, "noise_ratio": 0,
                                           "execution_time": .1}})
    assert np.isclose(sum(weights.values()), 1)
    config = EnsembleConfig(("kmeans", "agglomerative"),
                            {"kmeans": .5, "agglomerative": .5}, 3)
    score, details, _ = evaluate_ensemble_fitness(X, config, weights=FitnessWeights())
    assert 0 <= score <= 1 and details["cluster_count"] >= 1


@pytest.mark.parametrize("optimizer,kwargs", [
    (genetic_algorithm, {"population_size": 4, "generations": 1}),
    (particle_swarm_optimization, {"swarm_size": 3, "iterations": 1}),
])
def test_metaheuristic_runs_and_tracks_convergence(optimizer, kwargs):
    X, _ = make_blobs(n_samples=50, centers=3, random_state=3)
    X = StandardScaler().fit_transform(X)
    result = optimizer(X, max_samples=50, random_state=7, **kwargs)
    assert result.evaluations >= 1 and result.convergence
    assert result.best_config.algorithms and 0 <= result.best_fitness <= 1


def test_metrics_and_stability_handle_labels():
    X, y = make_blobs(n_samples=50, centers=3, random_state=3)
    metrics = clustering_metrics(X, y, y)
    assert metrics["ari"] == pytest.approx(1)
    assert stability_score(X, y, y) == pytest.approx(1)


def test_experiment_integration_and_persistence(tmp_path):
    record = run_trial("blobs", 80, random_state=12, include_optimizers=False)
    assert len(record["results"]) == len(ALGORITHMS) + 3
    history, results = save_experiment(record, tmp_path)
    loaded = json.loads(history.read_text().splitlines()[0])
    assert loaded["experiment_id"] == record["experiment_id"]
    assert results.exists()
    report = generate_report([record], tmp_path / "report.md")
    assert "Results and analysis" in report.read_text(encoding="utf-8")


def test_genome_decodes_at_least_two_members():
    config = ConfigCodec.decode(np.zeros(ConfigCodec.dimension))
    assert len(config.algorithms) >= 2
    vector = np.zeros(ConfigCodec.dimension)
    vector[-3:] = 1
    tuned = ConfigCodec.decode(vector)
    assert tuned.n_clusters == 10 and tuned.threshold > config.threshold
    assert tuned.algorithm_parameters["dbscan"]["eps"] > config.algorithm_parameters["dbscan"]["eps"]
