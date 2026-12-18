# Self-Adaptive Dynamic Ensemble Clustering with Metaheuristic Optimization

This workspace preserves the original comparative clustering pipeline and adds a research implementation centered on adaptive clustering ensembles and genuine Genetic Algorithm (GA) and Particle Swarm Optimization (PSO) search.

## Research question

Can a dataset-aware system select, weight, and combine multiple clustering solutions into a consensus, and can GA/PSO find configurations with stronger unsupervised fitness than fixed or rule-based alternatives? The software records measurements; it makes no claim of universal superiority.

## What is implemented

- **Data:** blobs, moons, circles, anisotropic blobs, noisy blobs/outliers, and numeric CSV upload in the dashboard. Synthetic sizes are configurable (500, 1,000, 5,000, 10,000 and any practical positive size).
- **Profiling/preprocessing:** numeric feature selection, infinity-to-missing conversion, median imputation, duplicate detection/removal, constant-feature removal, scaling, descriptive statistics, Isolation Forest outlier-rate estimate, nearest-neighbor density proxy, dimensionality ratio, and an internal silhouette sweep for a rough cluster-count estimate. Outliers are measured, not silently deleted.
- **Base methods:** the six mandatory methods are K-Means, DBSCAN, OPTICS, agglomerative clustering, Gaussian mixture models, and spectral clustering. Mini-Batch K-Means and BIRCH are not implemented as project algorithms. Each returns labels, parameters, runtime, clusters, noise fraction, RSS change estimate, diagnostics, and errors.

## Algorithm verification

| Algorithm | Implementation | Independent execution | Automated tests | Ensemble | Dashboard |
|---|---|---|---|---|---|
| K-Means | Shared sklearn adapter | Yes | Yes | Yes | Yes |
| DBSCAN | Shared sklearn adapter | Yes | Yes | Yes | Yes |
| OPTICS | Shared sklearn adapter with extraction/reachability | Yes | Yes | Yes | Yes |
| Hierarchical (Agglomerative) | Shared sklearn/scipy adapter | Yes | Yes | Yes | Yes |
| Gaussian Mixture Model | Shared sklearn adapter with AIC/BIC | Yes | Yes | Yes | Yes |
| Spectral Clustering | Shared sklearn adapter | Yes | Yes | Yes | Yes |
- **Ensemble:** base label collection, normalized configurable weights, weighted co-association, and spectral consensus labels. Experiments compare unweighted, transparent rule-adaptive, measured dynamically weighted, GA-optimized, and PSO-optimized ensembles. Label alignment is unnecessary for pairwise co-association because equality is invariant to numeric label permutations. Noise labels are not treated as a cluster.
- **Adaptive engine:** an inspectable baseline policy uses sample size, dimensionality, density, and separation signals. A measured policy uses silhouette, Davies-Bouldin, repeated-fit ARI stability, noise, and runtime to select/weight methods. Decisions and reasons are recorded.
- **Metaheuristics:** GA has population initialization, tournament selection, uniform crossover, mutation, elitism, generations, best-so-far retention, and convergence history. PSO uses bounded positions/velocities, personal best, global best, and a mixed discrete/continuous decoder. Both encode membership, relative weights, requested cluster count, consensus threshold, and a DBSCAN neighborhood parameter.
- **Evaluation:** internal silhouette, Davies-Bouldin, Calinski-Harabasz, repeated-fit stability, noise ratio, ensemble diversity/agreement, runtime, and RSS change. Synthetic ARI/NMI/AMI are reported separately and never enter optimizer fitness.
- **Artifacts:** JSONL and CSV experiment records, summary tables, paired Wilcoxon comparisons where repeated pairs permit them, plots, and a Markdown research report.
- **Interface:** a 13-section Streamlit research workbench, with CSV upload, controls, progress, execution results, visualizations, experiment history, and report download.

## Migration and preserved behavior

The original modules under `src/` remain available, and running `python main.py` still executes the original nine-dataset K-Means/DBSCAN/agglomerative comparison. The research components live in `src/research/`; run them with `--research`. This keeps the old outputs and entry point intact while introducing the research architecture separately.

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project was exercised with Python 3.14 and current package versions. If PowerShell blocks activation, use `.venv\Scripts\python.exe` directly for the commands below.

## Execute

Run the preserved baseline:

```powershell
python main.py
```

Run the research implementation on default datasets and 500 samples, including GA and PSO:

```powershell
python main.py --research
```

Select datasets, sizes, repeated seeds, and search effort:

```powershell
python main.py --research --datasets blobs moons circles anisotropic noisy --sizes 500 1000 5000 10000 --repeats 3 --seed 42 --ga-population 8 --ga-generations 5 --pso-swarm 8 --pso-iterations 5
```

Use `--skip-optimization` for a faster base/adaptive comparison. Quadratic spectral and agglomerative estimators have explicit sample/resource limits. Metaheuristic fitness evaluates a seeded subsample (default maximum 600 rows); the winning configuration is evaluated on the full configured dataset.

Start the dashboard:

```powershell
streamlit run app.py
```

The dashboard has these sections: Project Overview, Dataset Explorer, Data Preprocessing, Individual Clustering Laboratory, Ensemble Clustering, Self-Adaptive Engine, Genetic Algorithm Optimizer, Particle Swarm Optimizer, Consensus Analysis, Performance Comparison, Visualization Studio, Experiment History, and Research Report Generator.

Run verification:

```powershell
pytest -q
```

## Outputs

Research runs write to `datasets/research/` and `results/`:

- `experiments.jsonl`: full configurations, seeds, adaptation decisions, optimizer histories, environment, and results per experiment.
- `research_results.csv`: append-only run rows.
- `research_results_long.csv`: current invocation's long-form method table.
- `research_summary.csv`: mean, standard deviation, and count by dataset, size, and method.
- `paired_statistical_comparisons.csv`: paired Wilcoxon tests against K-Means when at least two non-identical paired observations exist; p-values are exploratory and not multiple-comparison adjusted.
- `research_report.md`: methodology, actual records, and aggregate results without invented literature.
- `visualizations/<experiment-id>/`: individual and ensemble cluster views, co-association heatmaps, weights, stability, and GA/PSO convergence figures.

## How to interpret results

No one metric captures clustering quality. Silhouette and Calinski-Harabasz are larger-is-better; Davies-Bouldin is smaller-is-better. Noise-heavy DBSCAN/OPTICS results report the noise proportion and calculate internal cluster metrics on assigned rows. Degenerate clusterings yield undefined (`NaN`) measures. ARI/NMI/AMI compare to synthetic reference labels only after fitting and do not influence adaptive selection or optimization. Stability is pairwise adjusted Rand across two controlled seeds, transformed to `[0,1]` for scoring. RSS change is a process memory snapshot difference, not peak memory.

GA/PSO optimize a normalized weighted sum: silhouette 0.30, inverse Davies-Bouldin 0.18, saturated log Calinski-Harabasz 0.10, stability 0.16, normalized agreement 0.12, one-minus-noise 0.08, and inverse log runtime 0.06 by default. The weights are configurable in code. Invalid/degenerate solutions are penalized. Statistical tests should be interpreted with the trial count, data shape, and unadjusted multiple comparisons in mind.

## Limitations

1. Large-data co-association is a sparse Monte Carlo pair sample; it is not the exact all-pairs matrix. Heatmaps display at most 500 sampled rows.
2. Agglomerative clustering and OPTICS above 2,500 rows are fit on a seeded subset and expanded with nearest-centroid assignment (sampled OPTICS noise rows are assigned to the nearest non-noise centroid). Spectral clustering is limited to 3,000 rows and may be omitted on larger inputs.
3. The profile's cluster-count estimate is a small K-Means silhouette sweep; it is a heuristic, not a reliable universal estimator.
4. Metaheuristic search is stochastic and budget-dependent. Default population/iteration settings are intentionally small to keep a beginner's run practical; larger experiments take longer.
5. Noise handling in co-association treats DBSCAN/OPTICS noise as unassigned. Sparse approximate consensus can be disconnected; spectral warnings indicate that graph structure should be inspected.
6. The uploaded-CSV path currently expects numeric features; categorical encoding and domain-specific cleaning remain research choices.
7. The literature review in generated reports is deliberately a placeholder. Add verified references and a researcher-authored review.
8. UMAP is an optional future extension; PCA and t-SNE are implemented. Resource-sensitive methods have caps.

## Source layout

```text
src/                         Preserved comparative baseline
src/research/                Profiling, algorithms, ensemble, adaptation, GA/PSO,
                             metrics, experiments, plots, and reports
app.py                       Streamlit interface
main.py                      Baseline and research CLI entry point
tests/                       Pytest unit and integration tests
RESEARCH_METHODOLOGY.md      Actual formulations and experimental methodology
UPGRADE_LOG.md               Migration and implementation status
```
