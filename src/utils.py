"""
# ID: UTILS-001
# Requirement: Shared utility functions for seeding, metrics, and I/O.
# Purpose: Avoid code duplication across training and evaluation scripts.
"""

import os
import random
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def set_seed(seed: int = 42) -> None:
    """
    # ID: UTILS-SEED-001
    # Purpose: Set all random seeds for reproducibility.
    # Inputs: seed - int
    # Side Effects: Modifies global RNG state for Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cluster_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    # ID: UTILS-METRICS-001
    # Purpose: Compute ARI and NMI between ground-truth and predicted labels.
    # Inputs:
    #   y_true - int array (N,) ground-truth cluster labels
    #   y_pred - int array (N,) predicted cluster labels
    # Outputs: dict with keys 'ARI' and 'NMI', float values in [-1,1] and [0,1].
    # Failure Modes: Returns NaN values if y_pred is all the same label.
    """
    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    return {"ARI": round(float(ari), 4), "NMI": round(float(nmi), 4)}


def ensure_dir(path: str) -> None:
    """
    # ID: UTILS-DIR-001
    # Purpose: Create directory if it does not exist.
    # Inputs: path - str directory path
    # Side Effects: Creates directory on filesystem.
    """
    os.makedirs(path, exist_ok=True)
