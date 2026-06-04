"""
# ID: GMM-001
# Requirement: Apply Gaussian Mixture Model clustering to the 2-moons dataset.
# Purpose: Probabilistic soft-assignment clustering baseline.
# References: sklearn.mixture.GaussianMixture
"""

import numpy as np
from sklearn.mixture import GaussianMixture


def run_gmm(
    X: np.ndarray,
    n_components: int = 2,
    covariance_type: str = "full",
    random_state: int = 42,
    n_init: int = 5,
) -> np.ndarray:
    """
    # ID: GMM-RUN-001
    # Purpose: Fit GMM and return hard cluster label array.
    # Inputs:
    #   X               - float32 array (N, 2)
    #   n_components    - number of mixture components (int, >= 1)
    #   covariance_type - one of 'full','tied','diag','spherical'
    #   random_state    - seed (int)
    #   n_init          - number of initialisations (int, >= 1)
    # Outputs: labels - int array (N,) hard assignments.
    # Preconditions: X is 2-D, non-empty.
    # Postconditions: labels.shape == (N,), values in [0, n_components-1].
    # Failure Modes: ConvergenceWarning if max_iter insufficient; still returns labels.
    """
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
        n_init=n_init,
        max_iter=200,
    )
    model.fit(X)
    labels = model.predict(X)
    return labels.astype(int)
