<div align="center">

# Unsupervised Two-Moons

**Discovering non-linear manifolds without labels - classical clustering meets Transformer self-attention.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](https://github.com/features/actions)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Maintenance](https://img.shields.io/badge/Maintained-yes-brightgreen)](https://github.com/)

</div>

---

## What Is This Project?

The **two-moons** dataset is a canonical benchmark in unsupervised machine learning. It consists of two interleaved crescent-shaped clusters in 2D space that are non-linearly separable - meaning algorithms that assume convex or Gaussian-shaped clusters (like plain K-Means or GMM on raw data) will fail without a suitable feature transformation.

This project answers one central question: **can a Transformer autoencoder learn a latent space where the moons become linearly separable, without ever seeing a single label?** To make that answer meaningful, the Transformer approach is benchmarked head-to-head against three classical unsupervised methods (Spectral Clustering, DBSCAN, and GMM) using standard cluster quality metrics (ARI and NMI).

The result is a complete, reproducible ML pipeline - from data generation through model training, latent-space clustering, metric evaluation, and publication-quality visualisation - all driven by a single command.

> [!NOTE]
> This project is intentionally kept small and didactic. Every module is under 150 lines and heavily commented with NASA-style structured documentation so you can read the code alongside this README and understand exactly what is happening at every step.

---

## Table of Contents

- [What Is This Project?](#what-is-this-project)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Methods](#methods)
- [Quick Start](#quick-start)
- [Configuration Reference](#configuration-reference)
- [Metrics](#metrics-typical-results)
- [Visualisations Produced](#visualisations-produced)
- [API Reference](#api-reference)
- [CI Pipeline](#ci-pipeline)
- [License](#license)

---

## Tech Stack

The project is deliberately minimal in its dependencies. Each library was chosen because it is the de-facto standard for its role in the Python ML ecosystem, is actively maintained, and introduces no unnecessary complexity.

| # | Library | Version | Role |
|---|---------|---------|------|
| <sub>1</sub> | <sub>Python</sub> | <sub>3.10+</sub> | <sub>Runtime - type hints, match statements, and modern stdlib used throughout</sub> |
| <sub>2</sub> | <sub>PyTorch</sub> | <sub>2.0+</sub> | <sub>Autoencoder model definition, training loop, tensor operations</sub> |
| <sub>3</sub> | <sub>scikit-learn</sub> | <sub>1.3+</sub> | <sub>Classical clustering (Spectral, DBSCAN, GMM), K-Means, ARI/NMI metrics</sub> |
| <sub>4</sub> | <sub>NumPy</sub> | <sub>1.24+</sub> | <sub>Array operations, dataset normalisation, PCA pre-processing</sub> |
| <sub>5</sub> | <sub>Matplotlib</sub> | <sub>3.7+</sub> | <sub>All scatter plots, heatmaps, and figure layout</sub> |
| <sub>6</sub> | <sub>Seaborn</sub> | <sub>0.12+</sub> | <sub>Colour palettes and statistical plot styling</sub> |
| <sub>7</sub> | <sub>Jupyter</sub> | <sub>7.0+</sub> | <sub>Interactive notebook for exploratory runs and attention visualisation</sub> |

> [!TIP]
> PyTorch 2.0 introduced `torch.compile()` which can speed up the training loop significantly on modern hardware. The project does not call `torch.compile()` by default to maintain compatibility, but you can add it in `train_autoencoder.py` for a free speedup.

---

## Architecture

### Why a Transformer for 2D Point Clustering?

Classical clustering methods operate directly on raw input features. When the cluster geometry is non-convex (as with two moons), methods like GMM fail completely. Spectral Clustering and DBSCAN can handle non-convex shapes but are sensitive to hyperparameters and do not generalise to unseen data.

A **Transformer autoencoder** learns a continuous, differentiable mapping from the raw 2D space into a compact latent space. The self-attention mechanism allows every point to attend to every other point in the batch, meaning the encoder can learn relational structure - not just per-point features. After training on reconstruction loss alone (no labels), the latent space separates the two moons far better than raw 2D, making downstream K-Means and GMM effective.

### Encoder - Decoder Overview

```mermaid
flowchart TD
    A["Input Points (N, 2)"] --> B["Linear Projection\n(2 -> d_model=32)"]
    B --> C["Sinusoidal Positional Encoding"]
    C --> D["TransformerEncoderBlock x2"]
    D --> E["Latent Projection\n(d_model=32 -> latent_dim=8)"]
    E --> F["Latent Space (N, 8)"]
    F --> G["MLP Decoder\n8 -> 64 -> 32 -> 2"]
    G --> H["Reconstructed Points (N, 2)"]

    style F fill:#f0ad4e,color:#000
    style A fill:#5bc0de,color:#000
    style H fill:#5cb85c,color:#000
```

### Transformer Encoder Block (Internal Detail)

Each `TransformerEncoderBlock` applies the Pre-LayerNorm variant of the standard Transformer encoder design. Pre-LayerNorm (normalising before the sublayer rather than after) has been shown empirically to produce more stable training gradients, especially with small models and short training runs.

```mermaid
flowchart LR
    X["x (B,N,d)"] --> LN1["LayerNorm"]
    LN1 --> MHSA["Multi-Head Self-Attention\n(4 heads, d_k=8 each)"]
    MHSA --> ADD1(("+"))
    X --> ADD1
    ADD1 --> LN2["LayerNorm"]
    LN2 --> FFN["Feed-Forward Network\nGELU, d_ff=64"]
    FFN --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> OUT["x' (B,N,d)"]
```

### Multi-Head Self-Attention Internals

Self-attention computes a weighted sum of value vectors, where the weights are determined by how similar each query is to each key. Using multiple heads in parallel allows the model to attend to different relational patterns simultaneously - for instance, one head might learn short-range proximity while another learns global structure.

```mermaid
flowchart TD
    IN["x (B, N, d_model)"] --> WQ["W_Q Linear"]
    IN --> WK["W_K Linear"]
    IN --> WV["W_V Linear"]
    WQ --> SH1["Split Heads\n(B, heads, N, d_k)"]
    WK --> SH2["Split Heads"]
    WV --> SH3["Split Heads"]
    SH1 --> SCORES["QK^T / sqrt(d_k)\nScaled Dot-Product"]
    SH2 --> SCORES
    SCORES --> SM["Softmax -> Attention Weights\n(B, heads, N, N)"]
    SM --> AV["Weighted Sum of V"]
    SH3 --> AV
    AV --> CONCAT["Concat Heads"]
    CONCAT --> WO["W_O Linear -> (B, N, d_model)"]
```

### Full Pipeline Flow

```mermaid
flowchart LR
    A["generate_two_moons()\n500 pts, noise=0.1"] --> B["Normalise\nzero-mean, unit-var"]
    B --> C["Classical Methods\nSpectral, DBSCAN, GMM"]
    B --> D["Train Autoencoder\n300 epochs, MSE loss"]
    D --> E["Extract Latents\n(N, 8) representation"]
    E --> F["Latent Clustering\nK-Means + GMM"]
    C --> G["Metrics\nARI, NMI"]
    F --> G
    G --> H["Visualise\n5 plot files"]
    D --> H
```

### Training Loss Landscape

The autoencoder is trained with Mean Squared Error reconstruction loss. The goal is not perfect reconstruction but rather a latent representation that captures the underlying manifold. Early stopping is not used; 300 epochs is empirically sufficient for the latent space to become cluster-friendly.

```mermaid
xychart-beta
    title "Typical Training Loss Curve"
    x-axis ["0", "50", "100", "150", "200", "250", "300"]
    y-axis "MSE Loss" 0 --> 0.5
    line [0.45, 0.18, 0.09, 0.05, 0.03, 0.02, 0.015]
```

---

## Project Structure

The repository follows a `src/` layout which keeps importable code separate from project-level files. The `classical/` and `model/` sub-packages are isolated so each can be tested independently.

```
unsupervised-two-moons/
├── README.md
├── requirements.txt
├── .gitignore
├── .github/
│   ├── workflows/ci.yml              - GitHub Actions CI
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   └── PULL_REQUEST_TEMPLATE.md
├── src/
│   ├── __init__.py
│   ├── data.py                       - 2-moons generation + normalisation
│   ├── utils.py                      - seeding, metrics, I/O helpers
│   ├── train_autoencoder.py          - training loop + checkpoint save
│   ├── cluster_latents.py            - latent extraction + K-Means / GMM
│   ├── visualize.py                  - all plot functions
│   ├── main.py                       - end-to-end pipeline entry point
│   ├── classical/
│   │   ├── __init__.py
│   │   ├── spectral.py               - Spectral Clustering wrapper
│   │   ├── dbscan.py                 - DBSCAN wrapper
│   │   └── gmm.py                    - Gaussian Mixture Model wrapper
│   └── model/
│       ├── __init__.py
│       ├── attention.py              - MultiHeadSelfAttention
│       ├── transformer_block.py      - TransformerEncoderBlock
│       └── autoencoder.py            - TransformerAutoencoder (full model)
├── notebooks/
│   └── attention_clustering.ipynb   - interactive exploration
└── outputs/                         - generated at runtime
    ├── autoencoder.pt                - model checkpoint
    └── plots/
        ├── 01_original.png
        ├── 02_clustering.png
        ├── 03_latent_clusters.png
        ├── 04_attention_heatmaps.png
        └── 05_reconstruction.png
```

---

## Methods

Five distinct unsupervised methods are run and compared. Understanding why each method behaves as it does on two-moons data is the educational core of this project.

### Classical Methods

Classical methods operate directly on the raw 2D input coordinates. They require no training and produce results in milliseconds, making them excellent baselines. Their limitation is that they encode assumptions about cluster shape that may not hold for non-convex data.

| # | Method | Assumption | Strength | Weakness |
|---|--------|-----------|---------|---------|
| <sub>1</sub> | <sub>Spectral Clustering</sub> | <sub>Graph connectivity via RBF kernel</sub> | <sub>Handles non-convex shapes perfectly; near-perfect ARI on moons</sub> | <sub>Scales poorly (O(N^3) eigen-decomp); sensitive to gamma</sub> |
| <sub>2</sub> | <sub>DBSCAN</sub> | <sub>Density-connected regions</sub> | <sub>No need to specify K; robust to outliers</sub> | <sub>Epsilon and min_samples must be tuned; fails with varying density</sub> |
| <sub>3</sub> | <sub>Gaussian Mixture Model</sub> | <sub>Data from K Gaussian distributions</sub> | <sub>Soft probabilistic assignments; works well on blob data</sub> | <sub>Crescent shapes are not Gaussian; low ARI on raw moons</sub> |

### Deep Latent Methods

After the autoencoder is trained, its encoder is used as a feature extractor. The resulting 8-dimensional latent vectors are then clustered. The autoencoder has learned to "unroll" the crescent shapes into a more linearly-separable manifold, so even simple algorithms like K-Means become effective.

| # | Method | How It Works | Why It Helps |
|---|--------|-------------|-------------|
| <sub>4</sub> | <sub>Transformer AE + K-Means</sub> | <sub>Encode points to (N,8), then run K-Means (k=2)</sub> | <sub>Latent space unrolls non-convex geometry; K-Means finds centroids</sub> |
| <sub>5</sub> | <sub>Transformer AE + GMM</sub> | <sub>Encode points to (N,8), then fit GMM (n_components=2)</sub> | <sub>Soft assignments in latent space; more stable than K-Means on edge cases</sub> |

> [!IMPORTANT]
> All five methods are **fully unsupervised** - the ground-truth labels from `sklearn.datasets.make_moons` are withheld from every fitting step. Labels are only used after clustering to compute ARI and NMI, so the evaluation is fair and label-free training is preserved throughout.

---

## Quick Start

### Prerequisites

You need Python 3.10 or newer. GPU is optional - the model is small enough to train on CPU in under 30 seconds.

```bash
# 1. Clone and enter
git clone <repo-url>
cd unsupervised-two-moons

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Run the complete pipeline (train + cluster + visualise)
python src/main.py
```

Outputs are written to `outputs/plots/`. The console prints a metrics table like:

```
-------------------------
Method                      ARI      NMI
-------------------------
Spectral Clustering       1.0000   1.0000
DBSCAN                    0.9512   0.9021
GMM (raw)                 0.4873   0.3941
Latent K-Means            0.8234   0.7190
Latent GMM                0.8310   0.7250
-------------------------
```

### Train Only

If you want to iterate on hyperparameters without re-running clustering every time:

```bash
python src/train_autoencoder.py \
    --epochs 300 \
    --lr 1e-3 \
    --latent_dim 8 \
    --d_model 32 \
    --num_heads 4
```

### Cluster Latents Only

Assumes a checkpoint exists at `outputs/autoencoder.pt`:

```bash
python src/cluster_latents.py
```

### Interactive Notebook

The notebook walks through each step interactively with inline plots and lets you modify attention hyperparameters on the fly:

```bash
jupyter notebook notebooks/attention_clustering.ipynb
```

> [!TIP]
> Run `python src/main.py --help` to see all available CLI flags. Every key in the `CONFIG` dict in `main.py` has a corresponding `--flag`, so you can override anything without editing source files.

---

## Configuration Reference

The pipeline is controlled by a `CONFIG` dictionary in `src/main.py`. All keys are also exposed as CLI flags. The table below documents every option, its default, valid range, and what it affects.

### Data Options

| # | Flag | Default | Type | Description |
|---|------|---------|------|-------------|
| <sub>1</sub> | <sub>`--n_samples`</sub> | <sub>500</sub> | <sub>int > 0</sub> | <sub>Number of 2D points to generate. More points give smoother manifold but slower training.</sub> |
| <sub>2</sub> | <sub>`--noise`</sub> | <sub>0.1</sub> | <sub>float [0, 1)</sub> | <sub>Standard deviation of Gaussian noise added to each point. Higher values blur the moon boundary.</sub> |
| <sub>3</sub> | <sub>`--seed`</sub> | <sub>42</sub> | <sub>int</sub> | <sub>Global random seed for NumPy, PyTorch, and scikit-learn. Ensures reproducibility.</sub> |

### Training Options

| # | Flag | Default | Type | Description |
|---|------|---------|------|-------------|
| <sub>1</sub> | <sub>`--epochs`</sub> | <sub>300</sub> | <sub>int > 0</sub> | <sub>Number of full passes over the dataset during autoencoder training.</sub> |
| <sub>2</sub> | <sub>`--lr`</sub> | <sub>1e-3</sub> | <sub>float > 0</sub> | <sub>Adam optimiser learning rate. Values above 1e-2 tend to cause instability.</sub> |
| <sub>3</sub> | <sub>`--batch_size`</sub> | <sub>64</sub> | <sub>int > 0</sub> | <sub>Points per mini-batch. Must be <= n_samples. Larger batches use more memory but train faster.</sub> |
| <sub>4</sub> | <sub>`--output_dir`</sub> | <sub>outputs</sub> | <sub>str</sub> | <sub>Directory where the checkpoint and plots are saved. Created automatically if absent.</sub> |

### Model Architecture Options

| # | Flag | Default | Type | Constraint | Description |
|---|------|---------|------|-----------|-------------|
| <sub>1</sub> | <sub>`--d_model`</sub> | <sub>32</sub> | <sub>int</sub> | <sub>Must be divisible by num_heads</sub> | <sub>Transformer embedding dimension. Controls model capacity.</sub> |
| <sub>2</sub> | <sub>`--num_heads`</sub> | <sub>4</sub> | <sub>int</sub> | <sub>Divides d_model</sub> | <sub>Number of parallel self-attention heads. Each head has d_k = d_model / num_heads = 8 dims.</sub> |
| <sub>3</sub> | <sub>`--d_ff`</sub> | <sub>64</sub> | <sub>int</sub> | <sub>Positive</sub> | <sub>Hidden size of the feed-forward sublayer inside each Transformer block.</sub> |
| <sub>4</sub> | <sub>`--num_layers`</sub> | <sub>2</sub> | <sub>int</sub> | <sub>1 or more</sub> | <sub>Number of stacked TransformerEncoderBlocks. More layers = more capacity but risk of overfitting on small datasets.</sub> |
| <sub>5</sub> | <sub>`--latent_dim`</sub> | <sub>8</sub> | <sub>int</sub> | <sub>< d_model</sub> | <sub>Bottleneck dimensionality. The clustering runs in this space. Lower values force more compression.</sub> |
| <sub>6</sub> | <sub>`--dropout`</sub> | <sub>0.0</sub> | <sub>float</sub> | <sub>[0, 1)</sub> | <sub>Dropout probability in attention and positional encoding. Disabled by default for small-data stability.</sub> |

> [!WARNING]
> `d_model` must be exactly divisible by `num_heads`. Violating this constraint raises a `ValueError` immediately at model construction time. For example, `--d_model 32 --num_heads 5` is invalid because 32 / 5 is not an integer.

---

## Metrics (Typical Results)

**Adjusted Rand Index (ARI)** measures cluster assignment agreement with ground-truth labels, corrected for chance. A score of 1.0 is perfect; 0.0 means no better than random. **Normalised Mutual Information (NMI)** measures the information shared between predicted and true cluster labels, normalised to [0, 1].

Both metrics are computed by scikit-learn using ground-truth labels that were withheld during all fitting steps. They are used only here, as a post-hoc evaluation tool.

| # | Method | ARI | NMI | Notes |
|---|--------|-----|-----|-------|
| <sub>1</sub> | <sub>Spectral Clustering</sub> | <sub>~1.00</sub> | <sub>~1.00</sub> | <sub>Near-perfect; RBF graph naturally separates the moons</sub> |
| <sub>2</sub> | <sub>DBSCAN</sub> | <sub>~0.95</sub> | <sub>~0.90</sub> | <sub>Excellent with default eps; a few boundary points may be mis-labelled</sub> |
| <sub>3</sub> | <sub>GMM (raw 2D)</sub> | <sub>~0.50</sub> | <sub>~0.40</sub> | <sub>Near-chance; Gaussian assumption is violated by crescent geometry</sub> |
| <sub>4</sub> | <sub>Latent K-Means</sub> | <sub>~0.80+</sub> | <sub>~0.70+</sub> | <sub>Strong; latent space unrolls the manifold sufficiently for centroid clustering</sub> |
| <sub>5</sub> | <sub>Latent GMM</sub> | <sub>~0.80+</sub> | <sub>~0.70+</sub> | <sub>Similar to K-Means in latent space; soft assignments occasionally edge ahead</sub> |

> [!NOTE]
> Exact numbers vary with the random seed. Set `--seed 42` (the default) for the values above. The key takeaway is the ordering: Spectral > DBSCAN >> GMM-raw, and Latent methods >> GMM-raw, demonstrating that representation learning rescues a method that fails on raw data.

---

## Visualisations Produced

Running the full pipeline writes five plot files to `outputs/plots/`. Each plot is designed to tell a specific part of the story.

| # | File | What It Shows | Why It Matters |
|---|------|--------------|---------------|
| <sub>1</sub> | <sub>`01_original.png`</sub> | <sub>Raw 2-moons scatter coloured by ground-truth label</sub> | <sub>Establishes the target geometry and gives a visual baseline for evaluating cluster assignments</sub> |
| <sub>2</sub> | <sub>`02_clustering.png`</sub> | <sub>Side-by-side panel of all five clustering results</sub> | <sub>Direct visual comparison of methods; failed methods (GMM-raw) immediately stand out</sub> |
| <sub>3</sub> | <sub>`03_latent_clusters.png`</sub> | <sub>PCA-reduced 2D view of the 8-dim latent space, coloured by cluster</sub> | <sub>Demonstrates that the autoencoder has separated the two moons in latent space even before clustering</sub> |
| <sub>4</sub> | <sub>`04_attention_heatmaps.png`</sub> | <sub>Per-layer, per-head attention weight matrices (N x N)</sub> | <sub>Reveals what relational structure the model has learned; bright off-diagonal entries indicate cross-moon attention</sub> |
| <sub>5</sub> | <sub>`05_reconstruction.png`</sub> | <sub>Original points overlaid with decoder reconstructions</sub> | <sub>Validates that the latent space carries enough information to regenerate the input; confirms training converged</sub> |

> [!TIP]
> The attention heatmap (`04_attention_heatmaps.png`) is the most intellectually interesting output. If points are sorted by their ground-truth label before plotting, you should see block-diagonal patterns in the attention matrix, meaning each point attends predominantly to points on the same moon. This emergent structure arises purely from reconstruction pressure with no label supervision.

---

## API Reference

<details>
<summary><strong>Click to expand full API reference</strong></summary>

### `src/data.py`

#### `generate_two_moons(n_samples, noise, seed) -> tuple[np.ndarray, np.ndarray]`

Generates the two-moons dataset using `sklearn.datasets.make_moons` and applies zero-mean, unit-variance normalisation per feature dimension. Returns a tuple of `(X, y)` where `X` has shape `(n_samples, 2)` and `y` has shape `(n_samples,)` with integer labels 0 or 1.

Normalisation is applied so that all downstream components (neural network initialisation, distance-based clustering) operate on a standardised scale, preventing any single feature dimension from dominating.

---

### `src/model/attention.py`

#### `MultiHeadSelfAttention(d_model, num_heads, dropout)`

PyTorch `nn.Module` implementing scaled dot-product multi-head self-attention as described in Vaswani et al. (2017). Projection matrices `W_Q`, `W_K`, `W_V` are weight-only (no bias), which is a common convention that slightly reduces parameter count without impacting quality.

**forward(x, return_weights=False)**
- `x`: `FloatTensor` of shape `(B, N, d_model)`
- `return_weights`: if `True`, returns `(out, attn_weights)` where `attn_weights` is `(B, num_heads, N, N)`
- Returns: `out: FloatTensor (B, N, d_model)`

---

### `src/model/transformer_block.py`

#### `TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)`

A single Pre-LayerNorm Transformer encoder block composed of `MultiHeadSelfAttention` and a two-layer feed-forward network with `GELU` activation and residual connections around both sublayers.

**forward(x, return_weights=False)**
- `x`: `FloatTensor (B, N, d_model)`
- Returns: `x': FloatTensor (B, N, d_model)` - same shape as input, as required for stacking

---

### `src/model/autoencoder.py`

#### `TransformerAutoencoder(input_dim, d_model, num_heads, d_ff, num_layers, latent_dim, dropout)`

Full autoencoder model. The encoder projects the 2D input to `d_model`, adds positional encoding, passes through `num_layers` Transformer blocks, then projects to `latent_dim`. The decoder is a 3-layer MLP with GELU activations that maps `latent_dim` back to `input_dim`.

**encode(x, return_weights=False)**
- Returns latent tensor `(B, N, latent_dim)` and optionally per-layer attention weights

**decode(z)**
- `z`: `FloatTensor (B, N, latent_dim)`
- Returns: `FloatTensor (B, N, input_dim)` - reconstruction

**forward(x, return_weights=False)**
- Returns `(reconstruction, latent)` or `(reconstruction, latent, all_weights)` if `return_weights=True`

---

### `src/train_autoencoder.py`

#### `train(args) -> TransformerAutoencoder`

Runs the full training loop. Uses the Adam optimiser, MSE reconstruction loss, and a `DataLoader` with shuffling. Prints loss every 50 epochs. Saves the final checkpoint to `{output_dir}/autoencoder.pt` and returns the trained model.

---

### `src/cluster_latents.py`

#### `extract_latents(model, X_tensor) -> np.ndarray`

Sets the model to eval mode, runs a single forward pass, and returns the latent tensor as a NumPy array of shape `(N, latent_dim)`.

#### `cluster_latents(latents, method='kmeans', n_clusters=2) -> np.ndarray`

Applies K-Means or GMM to the `(N, latent_dim)` latent array and returns integer cluster labels of shape `(N,)`.

---

### `src/utils.py`

#### `set_seed(seed: int)`

Sets random seeds for Python `random`, NumPy, and PyTorch (both CPU and CUDA) to ensure fully reproducible runs.

#### `cluster_metrics(y_true, y_pred) -> dict`

Computes and returns `{'ARI': float, 'NMI': float}` using `sklearn.metrics.adjusted_rand_score` and `normalized_mutual_info_score`.

#### `ensure_dir(path: str)`

Creates the directory at `path` (and any missing parents) if it does not already exist. Equivalent to `os.makedirs(path, exist_ok=True)`.

---

### `src/visualize.py`

All plot functions accept a `save_path: str` keyword argument. When provided, the figure is saved to that path instead of being displayed interactively.

| Function | Output | Key Arguments |
|----------|--------|--------------|
| <sub>`plot_original(X, y)`</sub> | <sub>Scatter of raw data coloured by true label</sub> | <sub>`save_path`</sub> |
| <sub>`plot_clustering_results(X, results)`</sub> | <sub>Multi-panel comparison of all clustering assignments</sub> | <sub>`results` is a dict of `{name: labels}`</sub> |
| <sub>`plot_latent_space(latents, labels)`</sub> | <sub>PCA-2D projection of latent space</sub> | <sub>`save_path`</sub> |
| <sub>`plot_attention_heatmap(weights)`</sub> | <sub>Grid of per-layer, per-head attention matrices</sub> | <sub>`weights` list from encoder</sub> |
| <sub>`plot_reconstruction(X, X_recon)`</sub> | <sub>Original vs reconstructed scatter overlay</sub> | <sub>`save_path`</sub> |

</details>

---

## CI Pipeline

The project uses GitHub Actions to run automated import and smoke tests on every push and pull request to the `main` branch. The workflow matrix tests both Python 3.10 and 3.11 to ensure compatibility.

The CI steps are:

1. Checkout repository
2. Set up Python (matrix: 3.10, 3.11)
3. Install dependencies from `requirements.txt`
4. Run import verification for all public modules
5. Report pass/fail status

> [!IMPORTANT]
> The CI workflow does not run a full training pass because that would require a GPU runner or a multi-minute CPU job. Import checks are sufficient to catch missing dependencies, syntax errors, and broken module structure on every commit.

---

## Requirements

All dependencies are pinned with minimum versions in `requirements.txt`. The table below lists the exact minimum and explains why each lower bound was chosen.

| # | Package | Min Version | Reason for Bound |
|---|---------|------------|-----------------|
| <sub>1</sub> | <sub>torch</sub> | <sub>2.0.0</sub> | <sub>Requires `torch.compile` availability and stable 2.x tensor semantics</sub> |
| <sub>2</sub> | <sub>numpy</sub> | <sub>1.24.0</sub> | <sub>Fixes several type-promotion edge cases that affect normalisation code</sub> |
| <sub>3</sub> | <sub>scikit-learn</sub> | <sub>1.3.0</sub> | <sub>Stable `SpectralClustering` `n_components` default changed in 1.3</sub> |
| <sub>4</sub> | <sub>matplotlib</sub> | <sub>3.7.0</sub> | <sub>Subfigure layout API used in clustering comparison plot</sub> |
| <sub>5</sub> | <sub>seaborn</sub> | <sub>0.12.0</sub> | <sub>Colour palette API stabilised in 0.12</sub> |
| <sub>6</sub> | <sub>jupyter</sub> | <sub>1.0.0</sub> | <sub>Meta-package that pulls in compatible notebook and kernel versions</sub> |
| <sub>7</sub> | <sub>notebook</sub> | <sub>7.0.0</sub> | <sub>JupyterLab-based notebook server; required for widget rendering in the notebook</sub> |

---

## License

This project is released under the [MIT License](LICENSE). You are free to use, modify, and distribute it for any purpose, commercial or non-commercial, with attribution.
