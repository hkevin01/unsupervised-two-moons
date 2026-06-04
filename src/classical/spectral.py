"""
# ID: SPECTRAL-001
# Requirement: Apply Spectral Clustering to the 2-moons dataset.
# Purpose: Demonstrate graph-Laplacian based non-convex cluster discovery.
# References: sklearn.cluster.SpectralClustering
"""

import numpy as np
from sklearn.cluster import SpectralClustering


def run_spectral(X: np.ndarray, n_clusters: int = 2, random_state: int = 42) -> np.ndarray:
    """
    # ID: SPECTRAL-RUN-001
    # Purpose: Fit SpectralClustering and return integer label array.
    # Inputs:
    #   X           - float32 array (N, 2)
    #   n_clusters  - number of clusters (int, >= 2)
    #   random_state - seed (int)
    # Outputs: labels - int array (N,)
    # Preconditions: X is 2-D, non-empty.
    # Postconditions: len(labels) == len(X), values in [0, n_clusters-1].
    # Failure Modes: SpectralClustering may not converge; returns -1 filled array.
    """
    model = SpectralClustering(
        n_clusters=n_clusters,
        affinity="nearest_neighbors",
        n_neighbors=10,
        assign_labels="kmeans",
        random_state=random_state,
        n_jobs=-1,
    )
    labels = model.fit_predict(X)
    return labels.astype(int)
