"""Streamlit research workbench; run with `streamlit run app.py`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

from src.research.adaptation import baseline_adapt, measured_adapt
from src.research.base_algorithms import ALGORITHMS, default_parameters, run_algorithm
from src.research.ensemble import EnsembleConfig, ensemble_cluster
from src.research.experiments import DATASETS, generate_dataset, run_experiments, save_experiment, run_trial
from src.research.metrics import clustering_metrics, stability_score
from src.research.optimizers import optimize
from src.research.profile import clean_and_scale, profile_dataset
from src.research.report import generate_report, load_records
from src.research.visualization import plot_clusters, plot_coassociation, plot_convergence, plot_weights
from src.research.visualization import project_embedding

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PAGE_NAMES = ["Project Overview", "Dataset Explorer", "Data Preprocessing",
              "Individual Clustering Laboratory", "Ensemble Clustering",
              "Self-Adaptive Engine", "Genetic Algorithm Optimizer",
              "Particle Swarm Optimizer", "Consensus Analysis",
              "Performance Comparison", "Visualization Studio",
              "Experiment History", "Research Report Generator"]


def get_data(uploaded, dataset, size, seed, target_column=None, feature_columns=None):
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        truth = frame[target_column].to_numpy() if target_column and target_column != "None" else None
        features = (feature_columns if feature_columns is not None else
                    [column for column in frame.columns if column != target_column])
        raw, scaled, metadata = clean_and_scale(frame, feature_columns=features)
        if target_column and target_column != "None":
            metadata["evaluation_only_target"] = target_column
        return raw, scaled, truth, metadata
    X, y = generate_dataset(dataset, size, seed)
    return X, StandardScaler().fit_transform(X), y, {"source": f"synthetic:{dataset}", "n_samples": len(X)}


def main():
    st.set_page_config(page_title="Dynamic Ensemble Clustering Research", layout="wide")
    st.title("Self-Adaptive Dynamic Ensemble Clustering")
    st.caption("Research workbench • measured outputs only • synthetic labels are evaluation-only")
    with st.sidebar:
        page = st.selectbox("Research page", PAGE_NAMES)
        uploaded = st.file_uploader("Optional numeric CSV", type=["csv"])
        target_column = "None"
        feature_columns = None
        if uploaded is not None:
            preview = pd.read_csv(uploaded, nrows=100)
            columns = list(preview.columns)
            target_column = st.selectbox("Optional reference label (evaluation only)",
                                         ["None", *columns])
            candidates = list(preview.select_dtypes(include=[np.number]).columns)
            candidates = [column for column in candidates if column != target_column]
            feature_columns = st.multiselect("Numeric features to use", candidates, default=candidates)
            uploaded.seek(0)
        dataset = st.selectbox("Synthetic dataset", DATASETS)
        size = st.selectbox("Sample size", [500, 1000, 5000, 10000], index=0)
        seed = st.number_input("Random seed", min_value=0, value=42, step=1)
    try:
        raw, X, truth, metadata = get_data(uploaded, dataset, size, int(seed), target_column,
                                           feature_columns)
    except Exception as exc:
        st.error(f"Could not load data: {exc}"); return
    st.sidebar.caption(f"Loaded {len(X):,} rows × {X.shape[1]} numeric features")
    if page == "Project Overview":
        st.markdown("### Research focus")
        st.write("Compare individual algorithms with unweighted, self-adaptive, GA-optimized, and PSO-optimized co-association consensus.")
        st.info("Quadratic methods use documented sample limits. Optimization fitness never uses ground-truth labels.")
        st.write("**Available algorithms:** " + ", ".join(ALGORITHMS))
        st.write("**Previous baseline:** existing `python main.py` comparison remains available.")
    elif page == "Dataset Explorer":
        profile = profile_dataset(X, int(seed))
        st.json(profile.to_dict())
        st.dataframe(pd.DataFrame(raw).describe().T)
        view = np.column_stack([X[:, 0], X[:, 1] if X.shape[1] > 1 else np.zeros(len(X))])
        st.scatter_chart(pd.DataFrame(view, columns=["feature_1", "feature_2"]))
    elif page == "Data Preprocessing":
        st.json(metadata)
        st.write("Median imputation, duplicate removal, constant-feature removal, and standard scaling are applied by the CSV loader.")
        st.dataframe(pd.DataFrame(X).head(100))
    elif page == "Individual Clustering Laboratory":
        method = st.selectbox("Algorithm", ALGORITHMS)
        k = st.slider("Requested clusters (where applicable)", 2, 10, 3)
        if st.button("Run selected algorithm"):
            params = default_parameters(method, len(X), X.shape[1], k)
            result = run_algorithm(method, X, params, int(seed))
            st.session_state["last_labels"] = result.labels
            st.session_state["last_method"] = method
            st.json({"parameters": result.parameters, "execution_time_seconds": result.execution_time,
                     "cluster_count": result.cluster_count, "noise_ratio": result.noise_ratio, "error": result.error,
                     "rss_change_mb": result.rss_change_mb,
                     "metrics": clustering_metrics(X, result.labels, truth, int(seed))})
        if "last_labels" in st.session_state:
            st.image(str(plot_clusters(raw, st.session_state["last_labels"], st.session_state["last_method"], RESULTS / "dashboard_last.png")))
    elif page == "Ensemble Clustering":
        members = st.multiselect("Base algorithms", ALGORITHMS, default=["kmeans", "dbscan", "birch"])
        k = st.slider("Consensus clusters", 2, 10, 3, key="ensemble_k")
        if st.button("Build weighted consensus"):
            if len(members) < 2: st.warning("Select at least two algorithms.")
            else:
                weights = {a: 1 / len(members) for a in members}
                out = ensemble_cluster(X, EnsembleConfig(tuple(members), weights, k), random_state=int(seed))
                st.session_state["ensemble"] = out
                st.json({"weights": out.weights, "diversity": out.diversity,
                         "elapsed": out.execution_time, "metrics": clustering_metrics(X, out.labels, truth, int(seed))})
                st.image(str(plot_clusters(raw, out.labels, "Unweighted consensus", RESULTS / "dashboard_ensemble.png")))
    elif page == "Self-Adaptive Engine":
        profile = profile_dataset(X, int(seed))
        k = st.slider("Expected cluster count for k-based methods", 2, 10, 3, key="adaptive_k")
        baseline = baseline_adapt(profile, k)
        st.subheader("Transparent baseline decision")
        st.json(baseline.__dict__)
        if st.button("Measure candidates and adapt weights"):
            scores = {}
            for i, name in enumerate(ALGORITHMS):
                progress = st.progress((i + 1) / len(ALGORITHMS), text=f"Measuring {name}")
                result = run_algorithm(name, X, default_parameters(name, len(X), X.shape[1], k), int(seed) + i)
                again = run_algorithm(name, X, default_parameters(name, len(X), X.shape[1], k), int(seed) + i + 30)
                m = clustering_metrics(X, result.labels, random_state=int(seed))
                scores[name] = {**m, "execution_time": result.execution_time,
                                "stability": (stability_score(X, result.labels, again.labels) + 1) / 2}
            decision = measured_adapt(profile, scores, k)
            st.session_state["adaptation"] = decision
            st.json(decision.__dict__)
            st.image(str(plot_weights(decision.weights, RESULTS / "dashboard_weights.png")))
    elif page in ("Genetic Algorithm Optimizer", "Particle Swarm Optimizer"):
        ga = page.startswith("Genetic")
        iterations = st.slider("Generations" if ga else "Iterations", 1, 20, 2)
        population = st.slider("Population" if ga else "Swarm size", 4 if ga else 3, 16, 4)
        budget = min(600, len(X))
        if st.button("Start real optimizer"):
            search_progress = st.progress(0.0, text="Preparing candidate configurations...")
            def update_search(done, total):
                search_progress.progress(done / total,
                                         text=f"Optimizer generation/iteration {done} of {total}")
            result = optimize(X, "ga" if ga else "pso", random_state=int(seed),
                              max_samples=budget, progress_callback=update_search,
                              **({"population_size": population, "generations": iterations} if ga else
                                 {"swarm_size": population, "iterations": iterations}))
            st.session_state["optimizer"] = result
            st.json({"best_fitness": result.best_fitness, "best_configuration": result.best_config.__dict__,
                     "evaluations": result.evaluations, "diagnostics": result.best_details})
            st.image(str(plot_convergence(result.convergence, result.strategy, RESULTS / "dashboard_convergence.png")))
            final = ensemble_cluster(X, result.best_config, random_state=int(seed))
            st.write("Full data solution metrics", clustering_metrics(X, final.labels, truth, int(seed)))
    elif page == "Consensus Analysis":
        if "ensemble" not in st.session_state:
            st.info("Run Ensemble Clustering first, or build a default consensus below.")
        if st.button("Compute default consensus"):
            out = ensemble_cluster(X, EnsembleConfig(), random_state=int(seed))
            st.session_state["ensemble"] = out
        if "ensemble" in st.session_state:
            out = st.session_state["ensemble"]
            st.write("Member weights", out.weights, "Diversity", out.diversity)
            st.image(str(plot_coassociation(out.coassociation, RESULTS / "dashboard_coassociation.png")))
    elif page == "Performance Comparison":
        runs = st.slider("Repeated trials", 1, 5, 1)
        include_opt = st.checkbox("Include GA and PSO optimization", value=False)
        if st.button("Run controlled benchmark"):
            bar = st.progress(0.0)
            status = st.empty()
            def update_benchmark(done, total, name, count, repeat):
                bar.progress(done / total)
                status.write(f"Completed {done}/{total}: {name}, n={count}, repeat={repeat + 1}")
            frame, records = run_experiments(RESULTS, (dataset,), (size,), runs, int(seed), include_opt,
                                             progress_callback=update_benchmark,
                                             ga_population=4, ga_generations=1, pso_swarm=3,
                                             pso_iterations=1, optimization_samples=300)
            bar.progress(1.0)
            st.dataframe(frame)
            st.session_state["benchmark_records"] = records
    elif page == "Visualization Studio":
        method = st.selectbox("Projection", ["PCA", "t-SNE"])
        st.write("Choose an algorithm and run it from the Individual Clustering Laboratory to inspect labels here.")
        if "last_labels" in st.session_state:
            try:
                projected = project_embedding(X, method.lower(), int(seed))
                st.scatter_chart(pd.DataFrame({"component_1": projected[:, 0],
                                              "component_2": projected[:, 1],
                                              "cluster": st.session_state["last_labels"]}),
                                 x="component_1", y="component_2", color="cluster")
            except Exception as exc:
                st.error(str(exc))
        else:
            view = np.column_stack([X[:, 0], X[:, 1] if X.shape[1] > 1 else np.zeros(len(X))])
            st.scatter_chart(pd.DataFrame(view, columns=["component_1", "component_2"]))
    elif page == "Experiment History":
        records = load_records(RESULTS / "experiments.jsonl")
        st.write(f"Stored experiment records: {len(records)}")
        if records:
            st.dataframe(pd.DataFrame([{"experiment_id": r["experiment_id"], "dataset": r["dataset"],
                                       "n_samples": r["n_samples"], "seed": r["random_state"],
                                       "created_at": r["created_at"]} for r in records]))
            ids = [r["experiment_id"] for r in records]
            selected = st.multiselect("Compare recorded experiments", ids)
            if selected:
                comparison = [{"experiment_id": r["experiment_id"], "dataset": r["dataset"],
                               "n_samples": r["n_samples"], "method": result["method"],
                               "silhouette": result.get("silhouette"), "ari": result.get("ari"),
                               "runtime": result.get("execution_time"),
                               "stability": result.get("stability")}
                              for r in records if r["experiment_id"] in selected
                              for result in r["results"]]
                st.dataframe(pd.DataFrame(comparison))
                st.download_button("Download selected comparison CSV",
                                   pd.DataFrame(comparison).to_csv(index=False),
                                   "experiment_comparison.csv")
            st.download_button("Download history JSONL", (RESULTS / "experiments.jsonl").read_bytes(),
                               "experiments.jsonl")
        else: st.info("Run a benchmark to add tracked experiments.")
    elif page == "Research Report Generator":
        records = load_records(RESULTS / "experiments.jsonl")
        if st.button("Generate report"):
            path = generate_report(records, RESULTS / "research_report.md")
            st.success(f"Report written: {path}")
        report = RESULTS / "research_report.md"
        if report.exists():
            st.download_button("Download Markdown report", report.read_bytes(), report.name)


if __name__ == "__main__":
    main()
