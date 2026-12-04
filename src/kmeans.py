"""K-Means clustering."""
from sklearn.cluster import KMeans


def run_kmeans(X, n_clusters: int, random_state: int = 42):
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    return model.fit_predict(X)
