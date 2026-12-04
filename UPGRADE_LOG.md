# Upgrade Log

## Migration inspection

- Inspected the existing root, `src/` modules, dependency list, and generated baseline. No local `AGENTS.md` instructions were present.
- Preserved the existing baseline generator, three algorithm modules, evaluation, plots, `main.py` behavior, and prior output structure.
- Added a separate `src/research/` architecture and `--research` CLI mode to avoid disrupting the working baseline.

## Implemented phases

1. **Dataset intelligence:** synthetic dataset families, numeric CSV loading, missing/duplicate/constant handling, scaling, profiling, outlier-rate estimate, density/separation/dimensionality proxies, and a heuristic cluster-count estimate.
2. **Base methods:** eight requested estimators behind a common result/error interface, with settings, timings, cluster/noise diagnostics, and RSS-change snapshots.
3. **Ensemble:** result collection, normalized configurable weights, exact dense and sampled sparse co-association, and final spectral consensus labels.
4. **Self-adaptation:** transparent profile-driven membership/parameter rules and measured performance/stability softmax weights with recorded rationale.
5. **Metaheuristics:** GA selection/crossover/mutation/elitism and mixed-parameter PSO with convergence records and preserved best solution.
6. **Fitness/consensus:** normalized multi-objective unsupervised fitness, degenerate penalties, configurable weights, and consensus threshold in the search encoding.
7. **Experiments/visuals:** individual/ensemble/GA/PSO comparisons, repeat-seed stability, synthetic-only external metrics, summaries, paired tests, cluster/co-association/weight/convergence/stability plots.
8. **Dashboard:** 13 research sections with CSV upload and executable clustering, consensus, adaptation, optimization, benchmark, visualization, history, and report workflows.
9. **Tracking/reports:** experiment UUIDs, timestamps, seeds, parameters, decisions, optimizer settings/convergence, JSONL/CSV exports, and generated methodology/results report.
10. **Verification:** pytest unit/integration coverage for preprocessing, each base method, co-association/consensus, adaptation, GA, PSO, fitness, metrics, persistence, and one end-to-end trial.

## Verification status

- Current workspace virtual environment has the declared research and dashboard dependencies installed.
- `pytest -q`: 22 tests cover dataset families, preprocessing, all eight base methods, both consensus paths, adaptation, GA/PSO, fitness, metrics, persistence/reporting, and an end-to-end trial. Latest run is repeated after the final optimizer-encoding update.
- A small integration trial generated eight individual results plus unweighted and dynamic ensembles.
- A small optimizer-enabled trial executed both GA and PSO, saved real fitness/convergence values, and returned optimized ensemble result rows.

## Remaining research limitations

- Large-data co-association is a sparse random-pair estimate; it is not all-pairs exact consensus.
- Agglomerative clustering above 2,500 observations uses a sampled fit with centroid expansion; spectral clustering is capped at 3,000.
- Cluster count and profile-derived density settings are heuristics and need sensitivity analysis.
- Default optimizer budgets are demonstration-sized, and the Wilcoxon comparisons are not corrected for multiple tests.
- RSS change is a process snapshot delta rather than peak memory.
- Uploaded CSV preprocessing currently targets numeric features; categorical encoding is not inferred.
- Literature review remains an intentionally marked placeholder; no citations or results are fabricated.
