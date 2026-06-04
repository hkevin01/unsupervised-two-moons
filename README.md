# Unsupervised 2-Moons

A complete unsupervised machine-learning project demonstrating how classical clustering algorithms and a Transformer-based self-attention autoencoder discover the two-moons manifold without labels.

---

## Project Structure

```
unsupervised-two-moons/
├── README.md
├── requirements.txt
├── .gitignore
├── .github/
│   ├── workflows/ci.yml
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   └── PULL_REQUEST_TEMPLATE.md
├── src/
│   ├── data.py                  - 2-moons generation + normalisation
│   ├── utils.py                 - seeding, metrics, I/O helpers
│   ├── classical/
│   │   ├── spectral.py          - Spectral Clustering
│   │   ├── dbscan.py            - DBSCAN
│   │   └── gmm.py               - Gaussian Mixture Model
│   ├── model/
│   │   ├── attention.py         - Multi-head self-attention
│   │   ├── transformer_block.py - Transformer encoder block
│   │   └── autoencoder.py       - Full autoencoder (encoder + decoder)
│   ├── train_autoencoder.py     - Training loop + checkpoint
│   ├── cluster_latents.py       - Latent extraction + K-Means / GMM
│   ├── visualize.py             - All plot functions
│   └── main.py                  - End-to-end pipeline entry point
└── notebooks/
    └── attention_clustering.ipynb
```

---

## Methods

| # | Method | Type |
|---|--------|------|
| <sub>1</sub> | <sub>Spectral Clustering</sub> | <sub>Classical</sub> |
| <sub>2</sub> | <sub>DBSCAN</sub> | <sub>Classical</sub> |
| <sub>3</sub> | <sub>Gaussian Mixture Model</sub> | <sub>Classical</sub> |
| <sub>4</sub> | <sub>Transformer Autoencoder + K-Means</sub> | <sub>Deep / Latent</sub> |
| <sub>5</sub> | <sub>Transformer Autoencoder + GMM</sub> | <sub>Deep / Latent</sub> |

> All methods are unsupervised - no labels are used during fitting. Ground-truth labels are used only for evaluation (ARI, NMI).

---

## Architecture - Transformer Autoencoder

```
Input (N, 2)
     |
Linear projection -> (N, d_model)
     |
Sinusoidal Positional Encoding
     |
[TransformerEncoderBlock x num_layers]
     |  - Pre-LayerNorm
     |  - Multi-Head Self-Attention (scaled dot-product)
     |  - Residual connection
     |  - Pre-LayerNorm
     |  - Feed-Forward (GELU)
     |  - Residual connection
     |
Linear projection -> (N, latent_dim)   <- latent space
     |
MLP Decoder
     |
Output (N, 2)                           <- reconstruction
```

Default hyperparameters: `d_model=32`, `num_heads=4`, `d_ff=64`, `num_layers=2`, `latent_dim=8`.

---

## Visualisations Produced

| File | Description |
|------|-------------|
| <sub>01_original.png</sub> | <sub>Raw 2-moons coloured by ground-truth label</sub> |
| <sub>02_clustering.png</sub> | <sub>Classical method results side-by-side</sub> |
| <sub>03_latent_clusters.png</sub> | <sub>PCA of latent space coloured by cluster</sub> |
| <sub>04_attention_heatmaps.png</sub> | <sub>Per-layer attention weight matrices</sub> |
| <sub>05_reconstruction.png</sub> | <sub>Original vs reconstructed points</sub> |

---

## Quick Start

```bash
# 1. Clone and enter
git clone <repo-url>
cd unsupervised-two-moons

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run full pipeline
python src/main.py

# Outputs written to outputs/plots/
```

### Train only

```bash
python src/train_autoencoder.py --epochs 300 --lr 1e-3 --latent_dim 8
```

### Cluster latents only (requires trained checkpoint)

```bash
python src/cluster_latents.py
```

### Notebook

```bash
cd notebooks
jupyter notebook attention_clustering.ipynb
```

---

## Metrics (typical results)

| Method | ARI | NMI |
|--------|-----|-----|
| <sub>Spectral</sub> | <sub>~1.00</sub> | <sub>~1.00</sub> |
| <sub>DBSCAN</sub> | <sub>~0.95</sub> | <sub>~0.90</sub> |
| <sub>GMM</sub> | <sub>~0.50</sub> | <sub>~0.40</sub> |
| <sub>Latent K-Means</sub> | <sub>~0.80+</sub> | <sub>~0.70+</sub> |
| <sub>Latent GMM</sub> | <sub>~0.80+</sub> | <sub>~0.70+</sub> |

> GMM on raw 2D data struggles because the moons are non-Gaussian. The latent space learned by the autoencoder makes the clusters more separable.

---

## Requirements

- Python 3.10+
- PyTorch 2.0+
- scikit-learn 1.3+
- matplotlib 3.7+
- seaborn 0.12+

---

## CI

GitHub Actions workflow runs import checks on Python 3.10 and 3.11 on every push and pull request to `main`.

---

## License

MIT
