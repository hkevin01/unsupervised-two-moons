"""
# ID: DBSCAN-001
# Requirement: Apply DBSCAN to the 2-moons dataset.
# Purpose: Density-based clustering that handles non-convex shapes naturally.
# References: sklearn.cluster.DBSCAN
"""

import numpy as np
from sklearn.cluster import DBSCAN


def run_dbscan(X: np.ndarray, eps: float = 0.3, min_samples: int = 5) -> np.ndarray:
    """
    # ID: DBSCAN-RUN-001
    # Purpose: Fit DBSCAN and return integer label array (-1 = noise).
    # Inputs:
    #   X          - float32 array (N, 2)
    #   eps        - neighbourhood radius (float, > 0)
    #   min_samples - core point threshold (int, >= 1)
    # Outputs: labels - int array (N,), -1 indicates noise points.
    # Preconditions: X is 2-D, non-empty; eps > 0.
    # Postconditions: labels.shape == (N,).
    # Failure Modes: All points noise if eps too small; single cluster if too large.
    """
    model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = model.fit_predict(X)
    return labels.astype(int)
