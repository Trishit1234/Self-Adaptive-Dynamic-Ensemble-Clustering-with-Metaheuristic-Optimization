"""Small preprocessing helpers shared by the algorithms."""
from sklearn.preprocessing import StandardScaler


def scale_features(X):
    """Standardize features so distance-based algorithms use comparable scales."""
    return StandardScaler().fit_transform(X)
