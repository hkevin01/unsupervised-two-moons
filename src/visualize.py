"""
# ID: VIZ-001
# Requirement: Generate all project visualisations and save to outputs/plots/.
# Purpose: Provide interpretable figures comparing all clustering methods and
#          attention heatmaps.
# Outputs: PNG files in outputs/plots/
# Preconditions: matplotlib and seaborn installed; outputs/ directory accessible.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from src.utils import ensure_dir

PLOT_DIR = os.path.join("outputs", "plots")


def _save(fig: plt.Figure, name: str) -> None:
    """
    # ID: VIZ-SAVE-001
    # Purpose: Save figure to PLOT_DIR and close it.
    # Side Effects: Writes PNG to disk; closes figure to free memory.
    """
    ensure_dir(PLOT_DIR)
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] Saved {path}")


def plot_original(X: np.ndarray, y: np.ndarray) -> None:
    """
    # ID: VIZ-ORIG-001
    # Purpose: Scatter plot of raw 2-moons data coloured by ground-truth label.
    # Inputs: X - (N,2) array, y - (N,) int array
    # Outputs: PNG saved to plots/01_original.png
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap="tab10", s=15, alpha=0.8)
    ax.set_title("2-Moons Dataset (Ground Truth)")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    fig.colorbar(scatter, ax=ax, label="Label")
    _save(fig, "01_original.png")


def plot_clustering_results(
    X: np.ndarray,
    results: dict,
    prefix: str = "02",
    title_prefix: str = "Classical",
) -> None:
    """
    # ID: VIZ-CLUSTER-001
    # Purpose: Grid plot for multiple clustering method results side by side.
    # Inputs:
    #   X       - (N,2) array
    #   results - dict {method_name: label_array}
    #   prefix  - filename prefix string
    #   title_prefix - figure title prefix string
    # Outputs: PNG saved to plots/{prefix}_clustering.png
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    axes = axes[0]
    for ax, (name, labels) in zip(axes, results.items()):
        unique = np.unique(labels)
        cmap = plt.cm.get_cmap("tab10", len(unique))
        for i, uid in enumerate(unique):
            mask = labels == uid
            label_str = f"noise" if uid == -1 else f"cluster {uid}"
            ax.scatter(X[mask, 0], X[mask, 1], c=[cmap(i)], s=15, alpha=0.8, label=label_str)
        ax.set_title(f"{title_prefix}: {name}")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    _save(fig, f"{prefix}_clustering.png")


def plot_latent_space(
    latents: np.ndarray,
    results: dict,
) -> None:
    """
    # ID: VIZ-LATENT-001
    # Purpose: 2D PCA projection of latent space coloured by latent cluster labels.
    # Inputs:
    #   latents - (N, latent_dim) float32 array
    #   results - dict {method_name: label_array}
    # Outputs: PNG saved to plots/03_latent_clusters.png
    # Side Effects: Imports sklearn.decomposition.PCA.
    """
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2)
    Z = pca.fit_transform(latents)

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    axes = axes[0]
    for ax, (name, labels) in zip(axes, results.items()):
        scatter = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=15, alpha=0.8)
        ax.set_title(f"Latent Space: {name}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    _save(fig, "03_latent_clusters.png")


def plot_attention_heatmap(
    model,
    X_tensor: torch.Tensor,
    device: torch.device,
    n_points: int = 50,
) -> None:
    """
    # ID: VIZ-ATTN-001
    # Purpose: Visualise per-layer attention weight matrices for a subset of points.
    # Inputs:
    #   model    - trained TransformerAutoencoder (eval mode)
    #   X_tensor - FloatTensor (N, 2)
    #   device   - torch.device
    #   n_points - number of points to include in the heatmap (int, <= N)
    # Outputs: PNG saved to plots/04_attention_heatmaps.png
    # Side Effects: Calls model in eval/no-grad mode.
    """
    model.eval()
    subset = X_tensor[:n_points].unsqueeze(1).to(device)  # (n_points, 1, 2)

    # Feed as a single sequence so attention is computed over the set of points.
    # Reshape to (1, n_points, 2) - batch of 1 with N tokens.
    seq = X_tensor[:n_points].unsqueeze(0).to(device)  # (1, n_points, 2)

    with torch.no_grad():
        _, all_weights = model.encode(seq, return_weights=True)

    n_layers = len(all_weights)
    fig, axes = plt.subplots(1, n_layers, figsize=(6 * n_layers, 5), squeeze=False)
    axes = axes[0]

    for layer_idx, (ax, w) in enumerate(zip(axes, all_weights)):
        # w shape: (1, num_heads, n_points, n_points) - average over heads
        avg_w = w[0].mean(dim=0).cpu().numpy()  # (n_points, n_points)
        sns.heatmap(
            avg_w,
            ax=ax,
            cmap="viridis",
            xticklabels=False,
            yticklabels=False,
            cbar=True,
        )
        ax.set_title(f"Attention Layer {layer_idx + 1}\n(avg over heads)")
        ax.set_xlabel("Key index")
        ax.set_ylabel("Query index")
    fig.suptitle(f"Self-Attention Heatmaps ({n_points} points)", y=1.01)
    fig.tight_layout()
    _save(fig, "04_attention_heatmaps.png")


def plot_reconstruction(
    X_np: np.ndarray,
    model,
    X_tensor: torch.Tensor,
    device: torch.device,
) -> None:
    """
    # ID: VIZ-RECON-001
    # Purpose: Overlay original and reconstructed points to assess autoencoder quality.
    # Inputs:
    #   X_np     - (N,2) numpy original data
    #   model    - trained TransformerAutoencoder
    #   X_tensor - FloatTensor (N,2)
    #   device   - torch.device
    # Outputs: PNG saved to plots/05_reconstruction.png
    """
    model.eval()
    with torch.no_grad():
        x_in = X_tensor.unsqueeze(1).to(device)  # (N,1,2)
        recon, _ = model(x_in)
        recon_np = recon.squeeze(1).cpu().numpy()  # (N,2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(X_np[:, 0], X_np[:, 1], s=10, alpha=0.6, c="steelblue")
    axes[0].set_title("Original")
    axes[1].scatter(recon_np[:, 0], recon_np[:, 1], s=10, alpha=0.6, c="tomato")
    axes[1].set_title("Reconstructed")
    for ax in axes:
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
    fig.suptitle("Autoencoder Reconstruction Quality")
    fig.tight_layout()
    _save(fig, "05_reconstruction.png")
