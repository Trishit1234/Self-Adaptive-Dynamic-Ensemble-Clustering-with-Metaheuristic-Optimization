"""Real genetic algorithm and mixed discrete/continuous particle swarm search."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base_algorithms import ALGORITHMS
from .ensemble import EnsembleConfig
from .fitness import FitnessWeights, evaluate_ensemble_fitness


@dataclass
class OptimizationResult:
    strategy: str
    best_config: EnsembleConfig
    best_fitness: float
    best_details: dict
    convergence: list[float]
    evaluations: int


class ConfigCodec:
    """Genome: 8 membership logits, 8 weights, cluster count, threshold, DBSCAN eps."""
    dimension = len(ALGORITHMS) * 2 + 3

    @classmethod
    def decode(cls, vector):
        vector = np.clip(np.asarray(vector), 0, 1)
        selection = vector[:len(ALGORITHMS)] >= 0.5
        if selection.sum() < 2:
            selection[np.argsort(vector[:len(ALGORITHMS)])[-2:]] = True
        indices = np.flatnonzero(selection)
        names = tuple(ALGORITHMS[i] for i in indices)
        raw_weights = vector[len(ALGORITHMS):2 * len(ALGORITHMS)][indices] + 1e-3
        raw_weights /= raw_weights.sum()
        n_clusters = int(np.clip(round(2 + vector[-3] * 8), 2, 10))
        threshold = float(np.clip(0.2 + vector[-2] * 0.65, 0.2, 0.85))
        eps = float(np.clip(0.15 + vector[-1] * 0.65, 0.15, 0.80))
        return EnsembleConfig(names, dict(zip(names, raw_weights.tolist())), n_clusters,
                              "spectral", threshold,
                              algorithm_parameters={"dbscan": {"eps": eps, "min_samples": 5}})


class _Evaluator:
    def __init__(self, X, seed, fitness_weights, max_samples):
        self.X, self.seed, self.weights, self.max_samples = X, seed, fitness_weights, max_samples
        self.cache = {}
        self.count = 0

    def __call__(self, vector):
        key = tuple(np.round(np.clip(vector, 0, 1), 3))
        if key not in self.cache:
            config = ConfigCodec.decode(key)
            score, details, _ = evaluate_ensemble_fitness(
                self.X, config, self.seed, self.weights, max_samples=self.max_samples)
            self.cache[key] = (score, details, config)
            self.count += 1
        return self.cache[key]


def _initial_population(rng, count):
    return rng.random((count, ConfigCodec.dimension))


def genetic_algorithm(X, population_size=8, generations=5, mutation_rate=0.12,
                      elite_count=2, random_state=42, fitness_weights=None, max_samples=600,
                      progress_callback=None):
    """Tournament selection, uniform crossover, mutation, and elitism."""
    if population_size < 4 or generations < 1 or not 0 <= mutation_rate <= 1:
        raise ValueError("GA needs population_size>=4, generations>=1, mutation_rate in [0,1].")
    rng = np.random.default_rng(random_state)
    evaluate = _Evaluator(np.asarray(X), random_state, fitness_weights or FitnessWeights(), max_samples)
    population = _initial_population(rng, population_size)
    best, best_score, best_details, best_config = None, -np.inf, {}, None
    convergence = []
    elite_count = min(max(1, elite_count), population_size - 1)
    for generation in range(generations):
        scored = [(evaluate(ind)[0], ind.copy()) for ind in population]
        scored.sort(key=lambda item: item[0], reverse=True)
        if scored[0][0] > best_score:
            best_score, best = scored[0][0], scored[0][1].copy()
            _, best_details, best_config = evaluate(best)
        convergence.append(float(best_score))
        next_population = [ind.copy() for _, ind in scored[:elite_count]]
        while len(next_population) < population_size:
            a, b = rng.integers(0, max(2, population_size // 2), size=2)
            p1, p2 = scored[a][1], scored[b][1]
            mask = rng.random(ConfigCodec.dimension) < 0.5
            child = np.where(mask, p1, p2)
            mutate = rng.random(ConfigCodec.dimension) < mutation_rate
            child[mutate] = rng.random(mutate.sum())
            next_population.append(child)
        population = np.asarray(next_population)
        if progress_callback:
            progress_callback(generation + 1, generations)
    return OptimizationResult("genetic_algorithm", best_config, float(best_score),
                              best_details, convergence, evaluate.count)


def particle_swarm_optimization(X, swarm_size=8, iterations=5, inertia=0.65,
                                cognitive=1.4, social=1.4, random_state=42,
                                fitness_weights=None, max_samples=600,
                                progress_callback=None):
    """Continuous PSO over a bounded mixed representation, decoded discretely."""
    if swarm_size < 3 or iterations < 1:
        raise ValueError("PSO needs swarm_size>=3 and iterations>=1.")
    rng = np.random.default_rng(random_state)
    evaluate = _Evaluator(np.asarray(X), random_state, fitness_weights or FitnessWeights(), max_samples)
    position = rng.random((swarm_size, ConfigCodec.dimension))
    velocity = rng.uniform(-0.1, 0.1, position.shape)
    personal = position.copy()
    personal_scores = np.full(swarm_size, -np.inf)
    global_position, global_score, global_details, global_config = None, -np.inf, {}, None
    convergence = []
    for iteration in range(iterations):
        for i in range(swarm_size):
            score, details, config = evaluate(position[i])
            if score > personal_scores[i]:
                personal_scores[i], personal[i] = score, position[i].copy()
            if score > global_score:
                global_score, global_position = score, position[i].copy()
                global_details, global_config = details, config
        convergence.append(float(global_score))
        r1, r2 = rng.random(position.shape), rng.random(position.shape)
        velocity = (inertia * velocity + cognitive * r1 * (personal - position) +
                    social * r2 * (global_position - position))
        position = np.clip(position + velocity, 0, 1)
        if progress_callback:
            progress_callback(iteration + 1, iterations)
    return OptimizationResult("particle_swarm", global_config, float(global_score),
                              global_details, convergence, evaluate.count)


def optimize(X, strategy="ga", **kwargs):
    if strategy.lower() in {"ga", "genetic", "genetic_algorithm"}:
        return genetic_algorithm(X, **kwargs)
    if strategy.lower() in {"pso", "particle_swarm"}:
        return particle_swarm_optimization(X, **kwargs)
    raise ValueError("strategy must be 'ga' or 'pso'.")
