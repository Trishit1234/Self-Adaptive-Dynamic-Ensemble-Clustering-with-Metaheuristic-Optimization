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


def inject_styles():
    """Apply the visual system for the research workbench."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {
            --ink: #172033;
            --muted: #6d7890;
            --line: #e5e9f1;
            --panel: #ffffff;
            --wash: #f5f7fb;
            --violet: #6657e8;
            --violet-dark: #4d3dcc;
            --mint: #dff7ed;
            --orange: #ffb86b;
        }

        html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
        .stApp { background: #f6f7fb; color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(246,247,251,.84); }
        [data-testid="stSidebar"] { background: #11182b; border-right: 0; }
        [data-testid="stSidebar"] > div:first-child { padding: 2rem 1.15rem; }
        [data-testid="stSidebar"] * { color: #d8deef; }
        [data-testid="stSidebar"] .stCaption { color: #8792ad !important; }
        [data-testid="stSidebar"] [data-baseweb="select"] > div { background: #202a43; border: 1px solid #33405f; }
        [data-testid="stSidebar"] [data-baseweb="select"] span { color: #f3f5fb; }
        [data-testid="stSidebar"] hr { border-color: #2a3551; margin: 1.25rem 0; }
        [data-testid="stSidebar"] .stFileUploader { background: #1a233a; border: 1px dashed #465473; border-radius: 14px; padding: .35rem; }
        [data-testid="stSidebar"] .stNumberInput input { color: #f3f5fb; }
        .block-container { max-width: 1480px; padding: 2.6rem 4rem 4rem; }
        h1, h2, h3 { letter-spacing: -.04em; color: var(--ink); }
        h1 { font-weight: 800; font-size: 2.65rem; line-height: 1.08; }
        h2 { font-weight: 750; }
        h3 { font-weight: 700; }
        p, label, .stMarkdown { color: #4d5870; }
        [data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.15rem; box-shadow: 0 8px 24px rgba(39,47,75,.04); }
        [data-testid="stMetricLabel"] { color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; }
        [data-testid="stMetricValue"] { color: var(--ink); font-weight: 800; }
        [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
        [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 14px; background: var(--panel); }
        .stButton > button, .stDownloadButton > button { border-radius: 10px; border: 1px solid #d8ddeb; font-weight: 700; color: var(--ink); background: #fff; transition: all .18s ease; }
        .stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--violet); color: var(--violet-dark); transform: translateY(-1px); }
        .stButton > button[kind="primary"] { background: var(--violet); color: #fff; border: 0; box-shadow: 0 8px 18px rgba(102,87,232,.22); }
        [data-baseweb="input"], [data-baseweb="select"] > div { border-radius: 10px; border-color: #d8ddeb; }
        .workbench-brand { margin: 0 0 2.5rem .25rem; }
        .brand-mark { width: 38px; height: 38px; border-radius: 12px; background: linear-gradient(135deg,#8e83ff,#5444d8); display: grid; place-items: center; color: white; font-weight: 800; font-size: 1.1rem; box-shadow: 0 8px 20px rgba(102,87,232,.28); }
        .brand-name { color: #fff; font-weight: 800; font-size: 1rem; margin-top: .7rem; letter-spacing: -.02em; }
        .brand-sub { color: #8792ad; font-size: .7rem; margin-top: .2rem; text-transform: uppercase; letter-spacing: .13em; }
        .side-label { color: #74809c; font-size: .65rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; margin: 1.1rem 0 .45rem; }
        .hero { padding: .1rem 0 1.45rem; }
        .eyebrow { color: var(--violet); font-family: 'DM Mono', monospace; font-size: .72rem; font-weight: 500; letter-spacing: .1em; text-transform: uppercase; margin-bottom: .8rem; }
        .hero-title { color: var(--ink); font-size: 2.7rem; font-weight: 800; letter-spacing: -.055em; line-height: 1.05; margin: 0; }
        .hero-copy { color: var(--muted); font-size: 1rem; max-width: 700px; margin-top: .75rem; line-height: 1.7; }
        .pill-row { display: flex; gap: .5rem; flex-wrap: wrap; margin-top: 1.2rem; }
        .pill { display: inline-flex; align-items: center; gap: .4rem; padding: .36rem .65rem; border-radius: 999px; background: #ebe9ff; color: #5444c9; font-size: .72rem; font-weight: 700; }
        .pill.green { background: var(--mint); color: #147b57; }
        .pill.dark { background: #e9edf5; color: #5b667d; }
        .page-rail { display:flex; justify-content:space-between; align-items:center; border-top:1px solid var(--line); border-bottom:1px solid var(--line); padding:.72rem 0; margin: .4rem 0 1.65rem; }
        .page-name { font-weight: 800; color: var(--ink); }
        .page-meta { font-family: 'DM Mono', monospace; color: var(--muted); font-size: .7rem; }
        .section-card { background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 1.35rem 1.45rem; box-shadow: 0 10px 30px rgba(39,47,75,.045); height: 100%; }
        .section-card h3 { margin: 0 0 .4rem; font-size: 1rem; }
        .section-card p { margin: 0; font-size: .86rem; line-height: 1.6; }
        .step-number { display:inline-grid; place-items:center; width:28px; height:28px; border-radius:9px; background:#ebe9ff; color:var(--violet-dark); font-family:'DM Mono',monospace; font-size:.75rem; font-weight:600; margin-bottom:.8rem; }
        .sidebar-foot { color:#73809f; font-family:'DM Mono',monospace; font-size:.65rem; line-height:1.6; padding-top:1rem; }

        #cinematic-bg {
            position: fixed; inset: 0; width: 100%; height: 100%; object-fit: cover;
            z-index: -3; opacity: .38; filter: saturate(.72) contrast(1.12) brightness(.58);
            pointer-events: none;
        }
        #cinematic-shade {
            position: fixed; inset: 0; z-index: -2; pointer-events: none;
            background:
                radial-gradient(circle at 78% 18%, rgba(126,92,255,.22), transparent 32%),
                linear-gradient(115deg, rgba(4,8,22,.91) 0%, rgba(8,12,31,.69) 48%, rgba(5,8,24,.82) 100%);
        }
        [data-testid="stAppViewContainer"] {
            background: rgba(3,7,20,.45);
            position: relative;
            z-index: auto;
        }
        [data-testid="stHeader"] { background: rgba(5,8,24,.28); backdrop-filter: blur(14px); z-index: 8; }
        [data-testid="stSidebar"] {
            background: rgba(8,13,31,.92) !important;
            backdrop-filter: blur(22px);
            border-right: 1px solid rgba(255,255,255,.08) !important;
            z-index: 10;
        }
        .stApp { background: transparent !important; color: #f7f8ff; }
        .block-container { background: rgba(8,12,30,.24); border-radius: 28px; backdrop-filter: blur(7px); }
        h1, h2, h3, .page-name, .hero-title { color: #fff !important; }
        p, label, .stMarkdown { color: #bbc4d9; }
        .hero { padding-top: 1.2rem; animation: rise-in .85s cubic-bezier(.2,.75,.25,1) both; }
        .hero-title {
            color: #ffffff !important;
            text-shadow: 0 8px 38px rgba(120,231,209,.28), 0 2px 12px rgba(0,0,0,.7);
        }
        .hero-copy { color: #c3cbe0 !important; }
        .eyebrow { color: #92f1dc; }
        .pill-row .pill { animation: float-pill 3.4s ease-in-out infinite; border: 1px solid rgba(255,255,255,.12); }
        .pill-row .pill:nth-child(2) { animation-delay: -.8s; }
        .pill-row .pill:nth-child(3) { animation-delay: -1.6s; }
        .page-rail { border-color: rgba(255,255,255,.12); animation: fade-in .55s ease both; }
        .page-meta { color: #91a0bd; }
        .section-card {
            background: rgba(18,25,51,.72); border-color: rgba(255,255,255,.12);
            box-shadow: 0 24px 70px rgba(0,0,0,.22); backdrop-filter: blur(18px);
            transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
        }
        .section-card:hover { transform: translateY(-8px); border-color: rgba(146,241,220,.48); box-shadow: 0 28px 80px rgba(79,67,220,.22); }
        .section-card p { color: #bcc6dc; }
        [data-testid="stMetric"], [data-testid="stExpander"], [data-testid="stDataFrame"] {
            background: rgba(18,25,51,.76) !important;
            border: 1px solid rgba(255,255,255,.12) !important;
            box-shadow: 0 22px 60px rgba(0,0,0,.18);
            backdrop-filter: blur(18px);
        }
        [data-testid="stMetricLabel"] { color: #99a6c2; }
        [data-testid="stMetricValue"] { color: #fff; }
        .stButton > button, .stDownloadButton > button {
            color: #fff; background: rgba(255,255,255,.07); border-color: rgba(255,255,255,.18);
            backdrop-filter: blur(12px); overflow: hidden; position: relative;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            color: #fff; border-color: #92f1dc; box-shadow: 0 0 26px rgba(146,241,220,.22);
            transform: translateY(-2px);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(100deg,#6758eb,#9a67df 55%,#54d6c2);
            background-size: 200% 100%; animation: gradient-slide 4s ease infinite;
        }
        [data-baseweb="input"], [data-baseweb="select"] > div {
            background: rgba(255,255,255,.06) !important;
            border-color: rgba(255,255,255,.16) !important;
        }
        @keyframes rise-in { from { opacity:0; transform: translateY(22px); } to { opacity:1; transform: translateY(0); } }
        @keyframes fade-in { from { opacity:0; } to { opacity:1; } }
        @keyframes float-pill { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-5px); } }
        @keyframes gradient-slide { 0%,100% { background-position: 0 50%; } 50% { background-position: 100% 50%; } }
        @media (prefers-reduced-motion: reduce) {
            #cinematic-bg { display:none; }
            *, *::before, *::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <video id="cinematic-bg" autoplay muted loop playsinline>
            <source src="/app/static/background.mp4" type="video/mp4">
        </video>
        <div id="cinematic-shade"></div>
        """,
        unsafe_allow_html=True,
    )


def page_header(page, row_count, feature_count):
    st.markdown(
        f"""<div class="page-rail"><span class="page-name">{page}</span>
        <span class="page-meta">LIVE WORKSPACE&nbsp;&nbsp; / &nbsp;&nbsp;{row_count:,} ROWS&nbsp;&nbsp; / &nbsp;&nbsp;{feature_count} FEATURES</span></div>""",
        unsafe_allow_html=True,
    )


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
    st.set_page_config(page_title="ClusterLab - Research Workbench", page_icon="◈", layout="wide",
                       initial_sidebar_state="expanded")
    inject_styles()
    with st.sidebar:
        st.markdown(
            """<div class="workbench-brand"><div class="brand-mark">◈</div>
            <div class="brand-name">ClusterLab</div><div class="brand-sub">Research workbench</div></div>
            <div class="side-label">Workspace</div>""",
            unsafe_allow_html=True,
        )
        page = st.selectbox("Research page", PAGE_NAMES)
        st.markdown('<div class="side-label">Data source</div>', unsafe_allow_html=True)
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
        st.markdown('<div class="sidebar-foot">Measured outputs only<br>Ground-truth labels stay evaluation-only</div>', unsafe_allow_html=True)
    try:
        raw, X, truth, metadata = get_data(uploaded, dataset, size, int(seed), target_column,
                                           feature_columns)
    except Exception as exc:
        st.error(f"Could not load data: {exc}"); return
    st.sidebar.caption(f"Loaded {len(X):,} rows × {X.shape[1]} numeric features")
    page_header(page, len(X), X.shape[1])
    if page == "Project Overview":
        st.markdown(
            """<div class="hero"><div class="eyebrow">/ adaptive clustering studio</div>
            <div class="hero-title">Find structure.<br>Measure confidence.</div>
            <div class="hero-copy">A practical research environment for comparing clustering algorithms, tuning consensus ensembles, and making adaptation decisions from measured evidence.</div>
            <div class="pill-row"><span class="pill">evaluation-ready</span><span class="pill green">labels isolated</span><span class="pill dark">reproducible runs</span></div></div>""",
            unsafe_allow_html=True,
        )
        metric_1, metric_2, metric_3, metric_4 = st.columns(4)
        metric_1.metric("Active samples", f"{len(X):,}")
        metric_2.metric("Numeric features", X.shape[1])
        metric_3.metric("Algorithms", len(ALGORITHMS))
        metric_4.metric("Random seed", int(seed))
        st.markdown("### How the workbench flows")
        flow = st.columns(3)
        cards = [
            ("01", "Explore the data", "Profile distributions, clean inputs, and project high-dimensional data into a readable view."),
            ("02", "Compare candidates", "Run individual algorithms with transparent parameters, diagnostics, and quality metrics."),
            ("03", "Build consensus", "Combine diverse clusterings, adapt weights, and validate stability without label leakage."),
        ]
        for column, (number, title, copy) in zip(flow, cards):
            with column:
                st.markdown(f'<div class="section-card"><div class="step-number">{number}</div><h3>{title}</h3><p>{copy}</p></div>', unsafe_allow_html=True)
        st.markdown("### Available methods")
        st.markdown(f'<div class="section-card"><p>{" &nbsp;·&nbsp; ".join(ALGORITHMS)}</p></div>', unsafe_allow_html=True)
        st.info("Quadratic methods use documented sample limits. Optimization fitness never uses ground-truth labels.")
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
        params = default_parameters(method, len(X), X.shape[1], k)
        with st.expander("Algorithm hyperparameters"):
            if method == "kmeans":
                params["init"] = st.selectbox("Initialization", ["k-means++", "random"])
                params["max_iter"] = st.number_input("Maximum iterations", 1, 1000, int(params["max_iter"]))
            elif method == "dbscan":
                params["eps"] = st.slider("Epsilon", 0.05, 3.0, float(params["eps"]))
                params["min_samples"] = st.number_input("Minimum samples", 1, 100, int(params["min_samples"]))
                params["metric"] = st.selectbox("Distance metric", ["euclidean", "manhattan", "cosine"])
            elif method == "optics":
                params["min_samples"] = st.number_input("Minimum samples", 1, 100, int(params["min_samples"]))
                params["max_eps"] = st.slider("Maximum epsilon", 0.1, 5.0, float(params["max_eps"]))
                params["cluster_method"] = st.selectbox("Cluster extraction", ["xi", "dbscan"])
            elif method == "agglomerative":
                params["linkage"] = st.selectbox("Linkage", ["ward", "complete", "average", "single"])
                params["metric"] = st.selectbox("Distance metric", ["euclidean", "manhattan", "cosine"])
                params["n_clusters"] = k
            elif method == "gaussian_mixture":
                params["n_components"] = k
                params["covariance_type"] = st.selectbox("Covariance type", ["full", "tied", "diag", "spherical"])
                params["max_iter"] = st.number_input("Maximum iterations", 1, 1000, int(params["max_iter"]))
            elif method == "spectral":
                params["n_clusters"] = k
                params["affinity"] = st.selectbox("Affinity", ["nearest_neighbors", "rbf"])
                params["n_neighbors"] = st.number_input("Number of neighbors", 1, min(50, len(X) - 1),
                                                         int(params["n_neighbors"]))
                params["eigen_solver"] = st.selectbox("Eigen solver", ["arpack", "lobpcg", "amg"])
        if st.button("Run selected algorithm"):
            result = run_algorithm(method, X, params, int(seed))
            st.session_state["last_labels"] = result.labels
            st.session_state["last_method"] = method
            st.json({"parameters": result.parameters, "execution_time_seconds": result.execution_time,
                     "cluster_count": result.cluster_count, "noise_ratio": result.noise_ratio, "error": result.error,
                     "rss_change_mb": result.rss_change_mb,
                     "metrics": clustering_metrics(X, result.labels, truth, int(seed))})
            st.json(result.diagnostics)
        if "last_labels" in st.session_state:
            st.image(str(plot_clusters(raw, st.session_state["last_labels"], st.session_state["last_method"], RESULTS / "dashboard_last.png")))
    elif page == "Ensemble Clustering":
        members = st.multiselect("Base algorithms", ALGORITHMS,
                                 default=["kmeans", "dbscan", "agglomerative"])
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
