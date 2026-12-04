# Self-Adaptive Dynamic Ensemble Clustering with Metaheuristic Optimization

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

Numeric data are median-imputed, duplicate rows are removed, constant features are dropped, and features are standardized. Base clusterings are converted into pairwise co-membership indicators. The weighted consensus is $C_{ij}=\sum_m w_m I(z_i^m=z_j^m, z_i^m\ne -1)$, where non-negative weights sum to one. Spectral clustering on the consensus affinity produces final labels.

The baseline policy uses documented profile rules. The measured policy combines normalized silhouette, inverse Davies-Bouldin, repeated-fit adjusted Rand stability, noise fraction, and runtime. GA uses selection, uniform crossover, mutation, and elitism. PSO updates bounded mixed-parameter vectors using personal and global best positions. Both optimize a weighted internal objective; synthetic reference labels are used only for separate ARI/NMI/AMI reporting.

## System architecture

`profile` → `base_algorithms` → `adaptation` → `ensemble` / `optimizers` → `metrics` → `experiments` → `tracking and reports`.

## Mathematical formulation and algorithm pseudocode

Fitness is a normalized weighted sum of silhouette, inverse DB, saturating log CH, stability, ensemble agreement, one-minus-noise ratio, and inverse log runtime. Degenerate solutions are explicitly penalized. The optimizer chromosome contains algorithm inclusion bits, continuous weights, cluster count, and consensus threshold. GA pseudocode: initialize → evaluate → preserve elites → tournament select → crossover → mutate → repeat. PSO pseudocode: initialize particles → evaluate → update personal/global best → update velocity and bounded position → repeat.

## Implementation and experimental setup

Each record stores experiment ID, timestamp, dataset, sample count, repeat, seed, profile, adaptation decisions, optimizer configuration and convergence, metrics, timings, and environment. Quadratic spectral/agglomerative routines follow explicit sample caps. Experiments in this report:

- d39acc59-078b-4306-8164-23c5045d3494: blobs n=500, seed=42
- cfd78c78-800b-48cf-a972-a971c6b1282e: moons n=500, seed=42
- d5d88886-0448-4e00-8d2d-3244b65920ed: circles n=500, seed=42
- 04a27885-147f-4d80-921b-e42f4e9f3a6a: anisotropic n=500, seed=42
- 746f5ebb-c3c4-442d-96f7-ff2da20c89e9: noisy n=525, seed=42

## Results and analysis

Values below are arithmetic means across recorded rows by method. Interpret them alongside dataset shape, run-to-run variability, noise, and runtime; they do not establish universal superiority.

                            silhouette  davies_bouldin  calinski_harabasz       ari       nmi  execution_time
method                                                                                                       
agglomerative                 0.619718        0.542204        2551.278779  0.622231  0.645167        0.003224
baseline_adaptive_ensemble    0.629787        0.530666        2597.736759  0.593544  0.598543        0.210263
birch                         0.614136        0.550374        2525.804450  0.615933  0.637905        0.007427
dbscan                        0.546363       37.127350        3167.727951  0.936715  0.910235        0.022851
dynamic_ensemble              0.629217        0.530682        2597.001024  0.588388  0.594068        0.186380
ga_optimized_ensemble         0.557517        0.629495        2466.187836  0.589409  0.641178        8.854657
gaussian_mixture              0.634859        0.525314        2603.425192  0.588039  0.594086        0.006477
kmeans                        0.635327        0.524792        2607.532922  0.584737  0.590802        0.026458
minibatch_kmeans              0.634586        0.524775        2607.132418  0.585821  0.591753        0.039055
optics                        0.619254        0.471167        5319.600335  0.054422  0.280644        8.802438
pso_optimized_ensemble        0.563028        0.630687        2484.915732  0.603489  0.654461        8.777683
spectral                      0.634393        0.524928        2605.643879  0.599208  0.603700        0.100080
unweighted_ensemble           0.631637        0.528412        2601.377611  0.588391  0.594040        0.218942

## Limitations

Internal metrics favor some shapes over others; parameterization affects results; sampled sparse co-association is approximate for large data; spectral clustering and t-SNE have explicit resource limits; optimization quality depends on search budget. Literature review remains a researcher-authored placeholder.

## Conclusion and future scope

The implementation supports empirical comparison of adaptive ensembles and two metaheuristics. Conclusions must be drawn from repeated measurements and uncertainty analyses. Future work includes Pareto search, broader parameter tuning, larger benchmark suites, statistical tests, and optional UMAP.
