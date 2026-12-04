"""Static research plots for labels, consensus, weights, convergence, and projections."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def plot_clusters(X, labels, title, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    X = np.asarray(X)
    original_dimensions = X.shape[1]
    if X.shape[1] > 2:
        X = PCA(n_components=2, random_state=42).fit_transform(X)
    elif X.shape[1] == 1:
        X = np.column_stack([X[:, 0], np.zeros(len(X))])
    fig, ax = plt.subplots(figsize=(7, 5))
    points = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", s=12, alpha=.8)
    ax.set(title=title, xlabel="Component 1" if original_dimensions > 2 else "Feature 1",
           ylabel="Component 2" if original_dimensions > 2 else
           ("Zero baseline (1D data)" if original_dimensions == 1 else "Feature 2"))
    fig.colorbar(points, ax=ax, label="Cluster label (noise = -1)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_coassociation(matrix, path, max_points=500):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(matrix, "toarray"):
        n = matrix.shape[0]
        ids = np.linspace(0, n - 1, min(max_points, n), dtype=int)
        matrix = matrix[ids][:, ids].toarray()
    else:
        matrix = np.asarray(matrix)
        if len(matrix) > max_points:
            ids = np.linspace(0, len(matrix) - 1, max_points, dtype=int)
            matrix = matrix[np.ix_(ids, ids)]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(matrix, cmap="viridis", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Co-association"})
    ax.set(title="Co-association matrix (display sample)", xlabel="Sample index", ylabel="Sample index")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_weights(weights, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(weights), list(weights.values()), color="steelblue")
    ax.set(title="Adaptive ensemble weights", ylabel="Normalized weight")
    ax.tick_params(axis="x", rotation=30); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_convergence(history, title, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(history) + 1), history, marker="o")
    ax.set(title=title, xlabel="Generation / iteration", ylabel="Best fitness so far")
    ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_stability(scores, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    names, values = list(scores), list(scores.values())
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(names, values, color="darkcyan")
    ax.set(title="Repeated-fit clustering stability (ARI shifted to [0,1])",
           ylabel="(ARI + 1) / 2", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=30); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def project_embedding(X, method="pca", random_state=42):
    X = np.asarray(X)
    if method == "pca":
        if X.shape[1] == 1:
            return np.column_stack([X[:, 0], np.zeros(len(X))])
        return PCA(n_components=2, random_state=random_state).fit_transform(X)
    if method == "tsne":
        if len(X) > 5000:
            raise ValueError("t-SNE is limited to 5,000 rows; sample first to bound runtime.")
        return TSNE(n_components=2, init="pca", learning_rate="auto",
                    random_state=random_state).fit_transform(X)
    raise ValueError("method must be pca or tsne; UMAP is an optional future extension.")
