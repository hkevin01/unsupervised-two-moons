"""
# ID: MAIN-001
# Requirement: End-to-end pipeline - train autoencoder, run all clustering methods,
#              generate all visualisations, print metrics table.
# Purpose: Single entry point so the entire project runs with `python src/main.py`.
# Inputs: None (hardcoded defaults; edit CONFIG dict to customise).
# Outputs: outputs/autoencoder.pt, outputs/plots/*.png, console metrics table.
# Preconditions: All dependencies installed; run from project root.
# Failure Modes: Missing dependency - informative ImportError. CUDA OOM - auto CPU fallback.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch

from src.data import generate_two_moons
from src.utils import set_seed, cluster_metrics, ensure_dir
from src.classical.spectral import run_spectral
from src.classical.dbscan import run_dbscan
from src.classical.gmm import run_gmm
from src.train_autoencoder import train as train_autoencoder
from src.cluster_latents import extract_latents, cluster_latents
from src.visualize import (
    plot_original,
    plot_clustering_results,
    plot_latent_space,
    plot_attention_heatmap,
    plot_reconstruction,
)

# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "n_samples": 500,
    "noise": 0.1,
    "seed": 42,
    "epochs": 300,
    "lr": 1e-3,
    "batch_size": 64,
    "d_model": 32,
    "num_heads": 4,
    "d_ff": 64,
    "num_layers": 2,
    "latent_dim": 8,
    "dropout": 0.0,
    "output_dir": "outputs",
}


def make_args(cfg: dict):
    """
    # ID: MAIN-ARGS-001
    # Purpose: Convert CONFIG dict to argparse.Namespace for train().
    # Inputs: cfg - dict
    # Outputs: argparse.Namespace
    """
    ns = argparse.Namespace(**cfg)
    return ns


def print_metrics_table(metrics: dict) -> None:
    """
    # ID: MAIN-TABLE-001
    # Purpose: Pretty-print all clustering metrics in a fixed-width table.
    # Inputs: metrics - dict {method_name: {'ARI': float, 'NMI': float}}
    # Side Effects: Writes to stdout.
    """
    header = f"{'Method':<25} {'ARI':>8} {'NMI':>8}"
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for name, m in metrics.items():
        print(f"{name:<25} {m['ARI']:>8.4f} {m['NMI']:>8.4f}")
    print(sep)


def main():
    """
    # ID: MAIN-RUN-001
    # Purpose: Orchestrate full pipeline.
    # Steps:
    #   1. Generate 2-moons data.
    #   2. Run classical clustering (Spectral, DBSCAN, GMM).
    #   3. Train Transformer autoencoder.
    #   4. Extract latents and cluster (K-Means, GMM).
    #   5. Produce all visualisations.
    #   6. Print metrics comparison table.
    # Outputs: Files in outputs/; console metrics table.
    """
    set_seed(CONFIG["seed"])
    ensure_dir(CONFIG["output_dir"])

    print("=" * 60)
    print("  Unsupervised 2-Moons - Full Pipeline")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    print("\n[1/5] Generating 2-moons dataset ...")
    X_np, y_np, X_tensor = generate_two_moons(
        n_samples=CONFIG["n_samples"],
        noise=CONFIG["noise"],
        random_state=CONFIG["seed"],
    )
    print(f"      X shape: {X_np.shape}, classes: {set(y_np)}")

    # ------------------------------------------------------------------
    # 2. Classical clustering
    # ------------------------------------------------------------------
    print("\n[2/5] Running classical clustering methods ...")
    classical_labels = {
        "Spectral": run_spectral(X_np),
        "DBSCAN":   run_dbscan(X_np, eps=0.3, min_samples=5),
        "GMM":      run_gmm(X_np),
    }

    # ------------------------------------------------------------------
    # 3. Train autoencoder
    # ------------------------------------------------------------------
    print("\n[3/5] Training Transformer autoencoder ...")
    args = make_args(CONFIG)
    model, _, _, _ = train_autoencoder(args)

    # ------------------------------------------------------------------
    # 4. Cluster latent space
    # ------------------------------------------------------------------
    print("\n[4/5] Extracting latents and clustering ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    latents = extract_latents(model, X_tensor, device)
    latent_results = cluster_latents(latents, n_clusters=2, random_state=CONFIG["seed"])

    # ------------------------------------------------------------------
    # 5. Visualisations
    # ------------------------------------------------------------------
    print("\n[5/5] Generating visualisations ...")
    plot_original(X_np, y_np)
    plot_clustering_results(X_np, classical_labels, prefix="02", title_prefix="Classical")
    plot_latent_space(latents, latent_results)
    plot_attention_heatmap(model, X_tensor, device, n_points=50)
    plot_reconstruction(X_np, model, X_tensor, device)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    all_metrics = {}
    for name, labels in classical_labels.items():
        all_metrics[name] = cluster_metrics(y_np, labels)
    for name, labels in latent_results.items():
        all_metrics[f"Latent-{name}"] = cluster_metrics(y_np, labels)

    print_metrics_table(all_metrics)
    print(f"\nAll plots saved to {os.path.join(CONFIG['output_dir'], 'plots')}/")
    print("Done.")


if __name__ == "__main__":
    main()
