# Research Methodology

## Scope and research design

This project studies **self-adaptive dynamic ensemble clustering with metaheuristic optimization**. It compares individual base methods, an unweighted consensus, a transparent adaptive consensus, and consensus configurations searched by a Genetic Algorithm (GA) and Particle Swarm Optimization (PSO). Each run stores its seed, dataset profile, algorithm settings, decisions, objective diagnostics, labels-derived metrics, and environment. Ground-truth labels for synthetic datasets are excluded from profile decisions, algorithm fitting, and fitness.

## Data and preparation

Synthetic families are blobs, two-moons, nested circles, linearly anisotropic blobs, and blobs augmented with uniformly sampled outliers. Requested sample size controls inlier count; the noisy family adds a five-percent outlier sample. Synthetic data have repeatable seeds. Real CSV use is supported by the Streamlit upload path for numeric columns.

Numeric columns are converted from infinite values to missing values. Duplicate rows can be removed; missing cells are median-imputed; zero-variance features are removed; numeric features are standardized. Isolation Forest estimates an outlier fraction but does not silently discard observations. Profiling records sample/feature counts, nearest-neighbor distance as a density proxy, first-principal-component variance ratio, a spread-to-local-scale separation proxy, anomaly fraction, and an internal silhouette sweep over K-Means candidate counts 2–6. This estimated count is heuristic and can be wrong.

## Base clustering layer

The mandatory modular interface supports exactly K-Means, DBSCAN, OPTICS, agglomerative clustering, Gaussian mixtures, and spectral clustering. Mini-Batch K-Means and BIRCH are excluded. Each run returns labels, effective parameters, elapsed wall time, number of non-noise clusters, noise fraction, RSS change estimate, and an error string if fitting fails. Invalid output is represented as all-noise labels and is excluded from ensemble membership.

Agglomerative clustering and OPTICS above 2,500 observations use a seeded 2,500-observation subset, then nearest-centroid expansion (OPTICS only fits centroids to non-noise subset points). Spectral clustering is capped at 3,000. These are explicit resource accommodations and are recorded in the effective settings when applicable.

## Co-association ensemble

For algorithm $m$, let $z_i^{(m)}$ be its label for observation $i$ and $w_m\geq0$ its ensemble weight. We normalize weights so $\sum_m w_m=1$. For two non-noise labels, the pair similarity is

$$C_{ij}=\sum_{m=1}^{M}w_m\,\mathbf{1}[z_i^{(m)}=z_j^{(m)}\land z_i^{(m)}\neq -1].$$

The dense implementation computes this exactly for at most 2,500 rows and sets the diagonal to one. For larger samples it draws a reproducible bounded set of point pairs, estimates their weighted agreement, and creates a sparse symmetric matrix. Storage then grows as $O(nq)$ for $q$ sampled partners per observation instead of $O(n^2)$. This is a Monte Carlo approximation; unsampled pairs are unobserved/zero in the sparse graph. Weighted spectral clustering produces final consensus labels. Consensus threshold and requested cluster count are configurable. Numeric cluster labels do not need alignment because pairwise equality is invariant to label permutation.

Ensemble diversity is mean pairwise $1-\mathrm{ARI}$ among members. Agreement used for fitness is one minus this diversity. Noise observations are treated as unassigned in pairwise co-association, not as a single shared group.

## Self-adaptation

The transparent baseline selects incremental/streaming-oriented candidates at large sample sizes, conventional candidates at smaller sizes, adds density-based algorithms when local-scale/separation signals support them, and adds spectral clustering only under a small-data/low-dimensional budget. It sets a rough DBSCAN radius from twice the median sixth-neighbor distance, clipped to a safe search interval, and a logarithmic minimum-neighbor count. All rules and reasons are observable in experiment records.

The measured policy computes weights from normalized internal quality, stability, noise, and cost:

$$u_m=0.45\frac{s_m+1}{2}+0.25\frac{1}{1+DB_m}+0.30\,Stab_m-0.15Noise_m-0.03\log(1+t_m).$$

Weights are a temperature-scaled softmax over valid utilities. Very small weights are pruned (at least the top two remain where possible), then retained weights are renormalized. Stability is adjusted Rand agreement between two controlled random seeds and is permutation-invariant. The policy does not consult synthetic labels.

## Fitness and optimization

The default configurable fitness uses a normalized weighted sum with weights $[0.30,0.18,0.10,0.16,0.12,0.08,0.06]$ for silhouette, inverse Davies-Bouldin, saturated log Calinski-Harabasz, stability, ensemble agreement, one-minus-noise, and inverse log runtime, respectively. Silhouette is shifted from $[-1,1]$ into $[0,1]$; inverse DB is $1/(1+DB)$; CH is mapped by $\log(1+CH)/(1+\log(1+CH))$; stability uses $(ARI+1)/2$; agreement shifts mean ARI as $(2-diversity)/2$; cost uses $1/(1+\log(1+t))$. Undefined internal scores map to zero. Solutions with fewer than two detected clusters receive an additional severe penalty. No external ground-truth score enters this objective.

The genome / particle has eight algorithm-inclusion genes, eight non-negative weight genes normalized across selected algorithms, a decoded requested cluster count from 2–10, and a consensus threshold. A continuous gene also controls DBSCAN `eps`; all decoded values are clipped to declared bounds.

**GA:** random population initialization; fitness evaluation; tournament selection among high-ranked candidates; uniform crossover; per-gene random mutation; elitism; replacement; and best-so-far convergence logging. The best genome is retained across generations.

**PSO:** initialize bounded positions and velocities; evaluate particles; update each personal best and the global best; update velocity using inertia, cognitive, and social terms; clip positions to `[0,1]`; decode discrete membership and integer settings; and log global-best convergence. GA and PSO are run independently with controlled seeds.

Search runs are capped to a seeded subset (default 600 points) to bound fitness cost; the winning configuration can then be rerun on the complete experiment dataset. The subset size and optimizer iteration counts must be reported with conclusions.

## Evaluation

Internal metrics are silhouette (higher preferred), Davies-Bouldin (lower preferred), and Calinski-Harabasz (higher preferred). Noise ratio and cluster count accompany them. External ARI, NMI, and AMI are computed only after clustering on synthetic datasets to assess correspondence with generated labels. Two independently seeded fits provide stability. Execution time is measured around each method call. RSS change is the difference between process RSS snapshots before and after fit, not peak memory and not an isolated allocation measurement.

Experiments support repeated random seeds, output mean/standard deviation/count tables, and paired Wilcoxon comparisons of ensemble methods against K-Means when at least two non-identical paired measurements exist. Tests are exploratory and currently do not apply multiple-comparison correction.

## Architecture and run pseudocode

```text
load/generate X
clean, impute, remove duplicates/constants, scale
profile X and estimate candidate cluster count
for each base algorithm:
    fit with controlled seed; record labels, parameters, resources, metrics
    refit with another seed; record stability
choose members and normalized weights from profile or measured scores
compute exact dense or sampled sparse weighted co-association
cluster consensus affinity and score final labels
if requested: search configuration using GA or PSO on bounded subset
evaluate winning configuration on full configured data
persist JSONL/CSV, plots, summaries, report, and seed/environment metadata
```

## Reproducibility and interpretation

Synthetic generation, subset selection, estimators, and search all accept explicit seeds. Software versions and platform are logged. Compare methods within the same dataset, size, and seed. Report variability and runtime alongside internal/external quality. Do not interpret a single winning score as proof of superiority; repeat with a larger budget and relevant real datasets. The generated report leaves a clearly marked literature-review placeholder for actual verified research.
