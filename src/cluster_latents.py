"""
# ID: CLUSTER-001
# Requirement: Extract latent representations from a trained autoencoder and cluster them.
# Purpose: Compare K-Means and GMM in the learned latent space.
# Inputs: Trained model checkpoint, 2-moons data.
# Outputs: dict mapping method name -> label array.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from src.model.autoencoder import TransformerAutoencoder
from src.data import generate_two_moons
from src.utils import set_seed


def extract_latents(
    model: TransformerAutoencoder,
    X_tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    # ID: CLUSTER-EXTRACT-001
    # Purpose: Run the full dataset through the encoder and return flattened latent codes.
    # Inputs:
    #   model    - trained TransformerAutoencoder
    #   X_tensor - FloatTensor (N, 2)
    #   device   - torch.device
    # Outputs: latents - float32 numpy array (N, latent_dim)
    # Side Effects: Disables model dropout via model.eval().
    """
    model.eval()
    with torch.no_grad():
        x = X_tensor.unsqueeze(1).to(device)  # (N, 1, 2)
        latent = model.encode(x)              # (N, 1, latent_dim)
        latent = latent.squeeze(1).cpu().numpy()  # (N, latent_dim)
    return latent.astype(np.float32)


def cluster_latents(
    latents: np.ndarray,
    n_clusters: int = 2,
    random_state: int = 42,
) -> dict:
    """
    # ID: CLUSTER-RUN-001
    # Purpose: Apply K-Means and GMM to latent codes and return label arrays.
    # Inputs:
    #   latents      - float32 array (N, latent_dim)
    #   n_clusters   - int
    #   random_state - int
    # Outputs: dict {'kmeans': ndarray(N,), 'gmm': ndarray(N,)}
    # Failure Modes: KMeans may warn if n_init low; GMM may not converge.
    """
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    km_labels = km.fit_predict(latents).astype(int)

    gmm = GaussianMixture(
        n_components=n_clusters, random_state=random_state, n_init=5, max_iter=200
    )
    gmm.fit(latents)
    gmm_labels = gmm.predict(latents).astype(int)

    return {"kmeans": km_labels, "gmm": gmm_labels}


def load_model_and_cluster(
    checkpoint_path: str,
    n_samples: int = 500,
    noise: float = 0.1,
    seed: int = 42,
):
    """
    # ID: CLUSTER-LOAD-001
    # Purpose: Load checkpoint, generate data, extract latents, cluster.
    # Inputs:
    #   checkpoint_path - path to .pt file saved by train_autoencoder.py
    #   n_samples, noise, seed - data generation parameters
    # Outputs:
    #   X_np     - numpy (N, 2) normalised input data
    #   y_np     - numpy (N,) ground-truth labels
    #   latents  - numpy (N, latent_dim)
    #   results  - dict of label arrays
    # Failure Modes: FileNotFoundError if checkpoint missing.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_np, y_np, X_tensor = generate_two_moons(n_samples=n_samples, noise=noise, random_state=seed)

    ckpt = torch.load(checkpoint_path, map_location=device)
    saved_args = ckpt["args"]

    model = TransformerAutoencoder(
        input_dim=2,
        d_model=saved_args["d_model"],
        num_heads=saved_args["num_heads"],
        d_ff=saved_args["d_ff"],
        num_layers=saved_args["num_layers"],
        latent_dim=saved_args["latent_dim"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    latents = extract_latents(model, X_tensor, device)
    results = cluster_latents(latents, n_clusters=2, random_state=seed)
    return X_np, y_np, latents, results, model, X_tensor, device


if __name__ == "__main__":
    X_np, y_np, latents, results, *_ = load_model_and_cluster("outputs/autoencoder.pt")
    from src.utils import cluster_metrics
    for name, labels in results.items():
        m = cluster_metrics(y_np, labels)
        print(f"Latent {name:10s} | ARI={m['ARI']:.4f}  NMI={m['NMI']:.4f}")
