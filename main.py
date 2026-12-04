"""Legacy baseline by default; use --research for the advanced research pipeline."""
import argparse
from pathlib import Path

from src.comparison import run_comparison
from src.generate_data import generate_all
from src.visualize_data import plot_original_datasets
from src.research.experiments import DATASETS, generate_dataset, run_experiments
from src.research.report import generate_report

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", action="store_true", help="Run adaptive ensemble + GA/PSO benchmark")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["blobs", "moons", "circles"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[500], help="e.g. 500 1000 5000 10000")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-optimization", action="store_true", help="Compare base/adaptive methods without GA and PSO")
    parser.add_argument("--ga-population", type=int, default=4)
    parser.add_argument("--ga-generations", type=int, default=1)
    parser.add_argument("--pso-swarm", type=int, default=3)
    parser.add_argument("--pso-iterations", type=int, default=1)
    args = parser.parse_args()
    if args.research:
        run_research(args)
        return
    datasets_dir = ROOT / "datasets"
    graphs_dir = ROOT / "graphs"
    results_dir = ROOT / "results"
    print("Generating nine synthetic datasets...")
    generated = generate_all(datasets_dir)
    print("Saving original dataset plots...")
    plot_original_datasets(generated, graphs_dir)
    print("Running clustering algorithms and evaluating results...")
    results = run_comparison(generated, results_dir, graphs_dir)
    print("\nRun summary")
    print(f"  Dataset configurations: {len(generated)}")
    print(f"  Algorithm runs: {len(results)}")
    print(f"  CSV datasets: {datasets_dir}")
    print(f"  Graphs: {graphs_dir}")
    print(f"  Results: {results_dir}")
    print("\nMetrics (NaN means not defined for the produced labels):")
    print(results[["dataset", "samples", "algorithm", "clusters_found", "noise_points",
                   "silhouette_score", "davies_bouldin_index", "calinski_harabasz_index",
                   "execution_time_seconds"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def run_research(args):
    """Run controlled repetitions and save complete measured research artifacts."""
    datasets_dir = ROOT / "datasets" / "research"
    results_dir = ROOT / "results"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        for size in args.sizes:
            X, y = generate_dataset(name, size, args.seed)
            import pandas as pd
            pd.DataFrame({**{f"feature_{i + 1}": X[:, i] for i in range(X.shape[1])},
                          "reference_label": y}).to_csv(datasets_dir / f"{name}_{size}.csv", index=False)
    print("Running repeated self-adaptive ensemble experiments...")
    frame, records = run_experiments(
        results_dir, tuple(args.datasets), tuple(args.sizes), args.repeats, args.seed,
        include_optimizers=not args.skip_optimization,
        ga_population=args.ga_population, ga_generations=args.ga_generations,
        pso_swarm=args.pso_swarm, pso_iterations=args.pso_iterations)
    report = generate_report(records, results_dir / "research_report.md")
    print(f"Completed {len(records)} experiment configurations and {len(frame)} method rows.")
    print(f"Research results: {results_dir / 'research_results_long.csv'}")
    print(f"Summary: {results_dir / 'research_summary.csv'}")
    print(f"Paired statistics: {results_dir / 'paired_statistical_comparisons.csv'}")
    print(f"Research report: {report}")
    if not frame.empty:
        print(frame.groupby("method")[["silhouette", "ari", "execution_time"]]
              .mean(numeric_only=True).to_string(float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
