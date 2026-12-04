"""Run algorithms, write comparison tables, and draw summary charts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .dbscan import run_dbscan
from .evaluation import evaluate, timed_run
from .hierarchical import run_hierarchical
from .kmeans import run_kmeans
from .preprocessing import scale_features
from .visualize_data import save_scatter

ALGORITHMS = ("K-Means", "DBSCAN", "Agglomerative")


def _algorithm_call(name, X, dataset_name, n_clusters):
    if name == "K-Means":
        return run_kmeans(X, n_clusters)
    if name == "DBSCAN":
        return run_dbscan(X, dataset_name)
    return run_hierarchical(X, n_clusters)


def run_comparison(generated: dict, results_dir: Path, graphs_dir: Path):
    rows = []
    for (dataset_name, size), (raw_X, _reference_labels, _) in generated.items():
        X = scale_features(raw_X)
        # Shape-specific expected counts are used only by algorithms that need k.
        n_clusters = 3 if dataset_name == "blobs" else 2
        for algorithm in ALGORITHMS:
            labels, elapsed = timed_run(_algorithm_call, algorithm, X, dataset_name, n_clusters)
            metrics = evaluate(X, labels)
            rows.append({"dataset": dataset_name, "samples": size, "algorithm": algorithm,
                         **metrics, "execution_time_seconds": elapsed})
            save_scatter(raw_X, labels, f"{algorithm} on {dataset_name.title()} ({size:,})",
                         graphs_dir / "clusters" / f"{dataset_name}_{size}_{algorithm.lower().replace('-', '').replace(' ', '_')}.png",
                         "Cluster (noise = -1)")

    results_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(results_dir / "comparison_results.csv", index=False)
    # A useful wide-form table for quickly comparing algorithms by dataset.
    frame.pivot_table(index=["dataset", "samples"], columns="algorithm",
                      values=["silhouette_score", "davies_bouldin_index",
                              "calinski_harabasz_index", "execution_time_seconds"]).to_csv(
                          results_dir / "performance_table.csv")
    _plot_comparisons(frame, graphs_dir / "comparison")
    return frame


def _plot_comparisons(frame: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = [("silhouette_score", "Silhouette score (higher is better)"),
               ("davies_bouldin_index", "Davies-Bouldin index (lower is better)"),
               ("calinski_harabasz_index", "Calinski-Harabasz index (higher is better)"),
               ("execution_time_seconds", "Execution time in seconds (lower is faster)")]
    for column, title in metrics:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
        for ax, (dataset, subset) in zip(axes, frame.groupby("dataset", sort=False)):
            for algorithm, group in subset.groupby("algorithm", sort=False):
                ax.plot(group["samples"], group[column], marker="o", label=algorithm)
            ax.set(title=dataset.title(), xlabel="Number of samples", ylabel=title)
            ax.set_xscale("log")
            ax.grid(True, alpha=0.25)
        axes[-1].legend(fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output_dir / f"{column}.png", dpi=140)
        plt.close(fig)
