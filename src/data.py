"""
# ID: DATA-001
# Requirement: Generate and preprocess the 2-moons dataset for all experiments.
# Purpose: Centralised data generation so every module uses identical data.
# Inputs: n_samples (int), noise (float), random_state (int)
# Outputs: torch.Tensor (N,2) normalised, numpy ndarray (N,2), numpy labels (N,)
# Preconditions: scikit-learn installed.
# Postconditions: Data is zero-mean unit-variance normalised.
# Failure Modes: ValueError on invalid n_samples; returns raw array on scaler failure.
# References: sklearn.datasets.make_moons
"""

import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler


def generate_two_moons(
    n_samples: int = 500,
    noise: float = 0.1,
    random_state: int = 42,
):
    """
    # ID: DATA-GEN-001
    # Purpose: Generate 2-moons dataset and return normalised numpy + torch tensors.
    # Inputs:
    #   n_samples - number of data points (int, > 0)
    #   noise     - gaussian noise std (float, >= 0)
    #   random_state - reproducibility seed (int)
    # Outputs:
    #   X_np  - numpy float32 array (N, 2)
    #   y_np  - numpy int array (N,) ground-truth labels (0 or 1)
    #   X_tensor - torch.FloatTensor (N, 2)
    # Preconditions: n_samples > 0
    # Postconditions: X_np is zero-mean unit-variance; X_tensor mirrors X_np.
    # Failure Modes: make_moons raises ValueError for n_samples <= 0.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be > 0, got {n_samples}")

    X_raw, y_np = make_moons(
        n_samples=n_samples, noise=noise, random_state=random_state
    )

    scaler = StandardScaler()
    X_np = scaler.fit_transform(X_raw).astype(np.float32)

    X_tensor = torch.from_numpy(X_np)

    return X_np, y_np, X_tensor
