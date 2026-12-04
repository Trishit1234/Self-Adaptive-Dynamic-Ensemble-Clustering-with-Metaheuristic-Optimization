"""Create scatter plots for original data and clustering predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_scatter(X, labels, title: str, path: Path, label_name: str = "Cluster"):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    points = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=10,
                        alpha=0.75, linewidths=0)
    ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2")
    if label_name:
        fig.colorbar(points, ax=ax, label=label_name)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_original_datasets(generated: dict, graphs_dir: Path):
    for (name, size), (X, y, _) in generated.items():
        save_scatter(X, y, f"Original {name.title()} ({size:,} samples)",
                     graphs_dir / "original" / f"{name}_{size}.png", "Reference label")
