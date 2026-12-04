"""Generate reproducible two-dimensional datasets and save them as CSV."""
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_blobs, make_circles, make_moons

SAMPLE_SIZES = (500, 1_000, 10_000)
DATASET_NAMES = ("blobs", "moons", "circles")


def create_dataset(name: str, n_samples: int, random_state: int = 42):
    """Return coordinates and reference labels for one synthetic dataset."""
    if name == "blobs":
        return make_blobs(n_samples=n_samples, centers=3, cluster_std=1.0,
                          n_features=2, random_state=random_state)
    if name == "moons":
        return make_moons(n_samples=n_samples, noise=0.08, random_state=random_state)
    if name == "circles":
        return make_circles(n_samples=n_samples, noise=0.06, factor=0.5,
                            random_state=random_state)
    raise ValueError(f"Unknown dataset: {name}")


def generate_all(output_dir: Path) -> dict:
    """Write all nine CSVs; reference_label is for illustration only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = {}
    for name in DATASET_NAMES:
        for size in SAMPLE_SIZES:
            X, y = create_dataset(name, size)
            key = (name, size)
            path = output_dir / f"{name}_{size}.csv"
            pd.DataFrame({"feature_1": X[:, 0], "feature_2": X[:, 1],
                          "reference_label": y}).to_csv(path, index=False)
            generated[key] = (X, y, path)
    return generated
