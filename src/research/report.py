"""Generate a reproducible Markdown research report from stored measurements."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def generate_report(records, output_path: Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(dataset=r["dataset"], samples=r["n_samples"], repeat=r["repeat"], **result)
            for r in records for result in r["results"]]
    frame = pd.DataFrame(rows)
    summary = frame.groupby("method", dropna=False)[["silhouette", "davies_bouldin",
            "calinski_harabasz", "ari", "nmi", "execution_time"]].mean(numeric_only=True)
    table = summary.to_string() if not summary.empty else "No measured results available yet."
    configs = "\n".join(f"- {r['experiment_id']}: {r['dataset']} n={r['n_samples']}, seed={r['random_state']}"
                        for r in records)
    report = f"""# Self-Adaptive Dynamic Ensemble Clustering with Metaheuristic Optimization

## Abstract

This report summarizes measured experiments from this project. Results are computed at run time and are not prefilled claims.

## Introduction and problem statement

Clustering algorithms embody different geometric and density assumptions. The project evaluates whether selecting and weighting multiple clusterings, then optimizing ensemble configuration with genetic and particle-swarm search, produces useful unsupervised consensus solutions.

## Objectives

- Compare eight base clustering algorithms.
- Adapt ensemble membership and weights from dataset profiles and measured internal quality/stability.
- Form weighted co-association consensus labels.
- Compare unweighted, adaptive, GA-optimized, and PSO-optimized ensembles.

## Literature review

**Placeholder:** Add a literature review based on sources actually read and verified by the researcher. No references are fabricated here.

## Proposed methodology

Numeric data are median-imputed, duplicate rows are removed, constant features are dropped, and features are standardized. Base clusterings are converted into pairwise co-membership indicators. The weighted consensus is $C_{{ij}}=\\sum_m w_m I(z_i^m=z_j^m, z_i^m\\ne -1)$, where non-negative weights sum to one. Spectral clustering on the consensus affinity produces final labels.

The baseline policy uses documented profile rules. The measured policy combines normalized silhouette, inverse Davies-Bouldin, repeated-fit adjusted Rand stability, noise fraction, and runtime. GA uses selection, uniform crossover, mutation, and elitism. PSO updates bounded mixed-parameter vectors using personal and global best positions. Both optimize a weighted internal objective; synthetic reference labels are used only for separate ARI/NMI/AMI reporting.

## System architecture

`profile` → `base_algorithms` → `adaptation` → `ensemble` / `optimizers` → `metrics` → `experiments` → `tracking and reports`.

## Mathematical formulation and algorithm pseudocode

Fitness is a normalized weighted sum of silhouette, inverse DB, saturating log CH, stability, ensemble agreement, one-minus-noise ratio, and inverse log runtime. Degenerate solutions are explicitly penalized. The optimizer chromosome contains algorithm inclusion bits, continuous weights, cluster count, and consensus threshold. GA pseudocode: initialize → evaluate → preserve elites → tournament select → crossover → mutate → repeat. PSO pseudocode: initialize particles → evaluate → update personal/global best → update velocity and bounded position → repeat.

## Implementation and experimental setup

Each record stores experiment ID, timestamp, dataset, sample count, repeat, seed, profile, adaptation decisions, optimizer configuration and convergence, metrics, timings, and environment. Quadratic spectral/agglomerative routines follow explicit sample caps. Experiments in this report:

{configs or '- No experiments have been recorded yet.'}

## Results and analysis

Values below are arithmetic means across recorded rows by method. Interpret them alongside dataset shape, run-to-run variability, noise, and runtime; they do not establish universal superiority.

{table if not frame.empty else 'No measured results available yet.'}

## Limitations

Internal metrics favor some shapes over others; parameterization affects results; sampled sparse co-association is approximate for large data; spectral clustering and t-SNE have explicit resource limits; optimization quality depends on search budget. Literature review remains a researcher-authored placeholder.

## Conclusion and future scope

The implementation supports empirical comparison of adaptive ensembles and two metaheuristics. Conclusions must be drawn from repeated measurements and uncertainty analyses. Future work includes Pareto search, broader parameter tuning, larger benchmark suites, statistical tests, and optional UMAP.
"""
    output_path.write_text(report, encoding="utf-8")
    return output_path


def load_records(path: Path):
    records = []
    if not Path(path).exists():
        return records
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records
