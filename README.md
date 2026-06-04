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
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557c)](https://matplotlib.org/)
[![Maintenance](https://img.shields.io/badge/Maintained-yes-brightgreen)](https://github.com/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://makeapullrequest.com)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

</div>

---

## What Is This Project?

The **two-moons** dataset is one of the most widely studied benchmarks in unsupervised machine learning. It consists of 500 two-dimensional points arranged into two interlocking crescent shapes - a geometry that is deliberately designed to defeat algorithms that assume clusters are convex blobs or come from Gaussian distributions. Standard K-Means will always split each moon in half rather than separate the two crescents from each other, because it partitions space with straight-line (Voronoi) boundaries. GMM applied to the raw coordinates fails for the same reason: no mixture of elliptical Gaussians can describe a crescent. This is what makes the problem interesting and non-trivial.

This project answers one central research question: **can a Transformer autoencoder - trained exclusively on reconstruction loss, with no labels ever provided - learn an internal latent space where the two moons become linearly separable?** The hypothesis is that the self-attention mechanism, by allowing every point to directly compare itself to every other point in the batch, can discover the global relational structure of the dataset and encode it into a compressed 8-dimensional representation that linearises the manifold. To test this hypothesis rigorously, the Transformer approach is benchmarked head-to-head against three classical unsupervised baselines (Spectral Clustering, DBSCAN, and raw GMM) using the Adjusted Rand Index (ARI) and Normalised Mutual Information (NMI) - both industry-standard cluster quality metrics that operate on withheld ground-truth labels.

The end result is a fully reproducible, single-command ML pipeline that takes you from raw data generation all the way through model training, latent-space visualisation, metric evaluation, and publication-quality plots. Every module is under 150 lines, every function carries structured NASA-style documentation comments, and every hyperparameter is exposed as a CLI flag so you can experiment without touching source code.

> [!NOTE]
> This project is intentionally kept small and didactic. The goal is not to push state-of-the-art clustering benchmarks - it is to build a complete, readable, well-documented pipeline that teaches you how each component works and why design decisions were made the way they were. Read the code alongside this README for the full picture.

---

## Table of Contents

- [What Is This Project?](#what-is-this-project)
- [The Dataset - What We Are Working With](#the-dataset---what-we-are-working-with)
- [Core Concepts Explained](#core-concepts-explained)
  - [What Are Features?](#what-are-features)
  - [What Is an Autoencoder?](#what-is-an-autoencoder)
  - [MSE Reconstruction Loss](#mse-reconstruction-loss)
  - [Short-Range vs Global Attention Heads](#short-range-vs-global-attention-heads)
  - [What Are Attention Heads in Machine Learning?](#what-are-attention-heads-in-machine-learning)
  - [Do GPUs Execute Heads Differently?](#do-gpus-execute-heads-differently)
- [Tech Stack](#tech-stack)
- [Algorithms and Formula Choices](#algorithms-and-formula-choices)
- [Architecture](#architecture)
  - [Why a Transformer for 2D Clustering?](#why-a-transformer-for-2d-clustering)
  - [Encoder-Decoder Overview](#encoder-decoder-overview)
  - [Transformer Encoder Block](#transformer-encoder-block)
  - [Multi-Head Self-Attention Internals](#multi-head-self-attention-internals)
  - [Full Pipeline Flow](#full-pipeline-flow)
  - [Training Loss Curve](#training-loss-curve)
- [Project Structure](#project-structure)
- [Methods](#methods)
- [Quick Start](#quick-start)
- [Configuration Reference](#configuration-reference)
  - [GPU Acceleration Reference](#gpu-acceleration-reference)
- [Metrics and Typical Results](#metrics-and-typical-results)
- [Visualisations Produced](#visualisations-produced)
- [API Reference](#api-reference)
- [CI Pipeline](#ci-pipeline)
- [Requirements](#requirements)
- [License](#license)

---

## The Dataset - What We Are Working With

Before writing a single line of model code, it is worth understanding exactly what the two-moons dataset is and why it is a meaningful benchmark. The dataset is generated by `sklearn.datasets.make_moons`, which places `n_samples / 2` points along the upper arc of a circle and another `n_samples / 2` points along a shifted lower arc. A configurable Gaussian noise term is then added to each coordinate. The resulting scatter looks like two interlocking crescent moons, with points from the two classes interleaved in the middle region.

The critical geometric property is **non-linear separability**. No hyperplane - no straight line in 2D - can correctly separate all red points from all green points. Any algorithm that partitions space using linear decision boundaries (K-Means, linear SVM, Naive Bayes) will be structurally unable to solve this problem on the raw coordinates. The only ways to succeed are: (1) use a kernel or graph trick that implicitly maps to a higher-dimensional space where the moons are linearly separable (Spectral Clustering, kernel SVM), (2) use a density-based approach that follows the arc shape directly (DBSCAN), or (3) learn a non-linear feature transformation that unrolls the crescents into a more separable form (the Transformer autoencoder approach this project takes).

![Two-Moons Dataset](docs/assets/two_moons_data.png)

> **Left panel** - the raw data as the model sees it during training: 500 unlabelled two-dimensional points. There are no class labels, no colour coding, no hints about which moon any point belongs to. The model receives only the `(x, y)` coordinate pairs.
>
> **Right panel** - the ground-truth labels that are withheld during every fitting step. These are only revealed after clustering to compute evaluation metrics. The red and green crescents that no straight line can separate represent the target structure we want all five methods to rediscover autonomously.

After `StandardScaler` normalisation, Feature 1 (x) spans approximately `[-2.0, +2.0]` and Feature 2 (y) spans approximately `[-1.5, +1.5]`, both centred at zero with unit variance. This normalisation is important because neural network weight initialisers and distance-based algorithms like K-Means and DBSCAN are sensitive to feature scale. Without it, a coordinate with a larger raw range would dominate distance calculations unfairly.

> [!IMPORTANT]
> Normalisation is applied using `StandardScaler.fit_transform` on the full dataset before it is passed to any model or clustering algorithm. Every method - classical and deep - receives the same normalised input, ensuring the comparison is fair and controlled.

---

## Core Concepts Explained

This section explains the fundamental ideas behind the project in plain language. Skip ahead to [Tech Stack](#tech-stack) if you are already comfortable with autoencoders and self-attention.

### What Are Features?

A **feature** is a single measurable property of a data point that you feed to a machine learning algorithm. In this project the raw features are simply the two-dimensional Cartesian coordinates of each point. A point at position (-0.8, 0.6) in the scatter plot has feature vector `[-0.8, 0.6]`. The full dataset is a matrix of shape `(500, 2)` - 500 rows, one per point, and 2 columns, one per feature.

The reason "features" matter so much in machine learning is that the choice of representation determines what patterns an algorithm can discover. K-Means on raw `(x, y)` coordinates can only find blob-shaped clusters because Euclidean distance in 2D does not capture arc membership. The whole point of the Transformer encoder is to **learn a better feature representation** - a transformation of the raw 2D input into an 8-dimensional latent space where the crescent geometry is unrolled and the two classes become more separable.

| # | Feature | Meaning | Raw Range | After Normalisation |
|---|---------|---------|-----------|-------------------|
| <sub>1</sub> | <sub>Feature 1 (x)</sub> | <sub>Horizontal position of the 2D point</sub> | <sub>approx. -1.5 to +2.5</sub> | <sub>approx. -2.0 to +2.0, mean=0, std=1</sub> |
| <sub>2</sub> | <sub>Feature 2 (y)</sub> | <sub>Vertical position of the 2D point</sub> | <sub>approx. -0.8 to +1.2</sub> | <sub>approx. -1.5 to +1.5, mean=0, std=1</sub> |

After the Transformer encoder runs, each data point is represented by 8 **latent features** - abstract, learned quantities with no direct geometric interpretation. These 8 numbers are what all downstream clustering algorithms operate on. They encode relational structure that the raw (x, y) coordinates could not express.

> [!NOTE]
> The 8-dimensional latent space is the bottleneck between encoder and decoder. Making this dimension smaller (e.g. `latent_dim=2`) forces more aggressive compression and may destroy cluster separability. Making it too large (e.g. `latent_dim=32`) reduces compression pressure and the latent space may not learn a compact, cluster-friendly representation. 8 was chosen empirically as a sweet spot for this dataset size and noise level.

### What Is an Autoencoder?

An **autoencoder** is a neural network architecture that learns to compress data into a smaller representation and then reconstruct the original data from that compressed form. It has two components:

- The **encoder** takes the high-dimensional input and maps it to a compact **latent vector** (also called a code or embedding). In this project the encoder maps from 2D to 8D using a Transformer.
- The **decoder** takes the latent vector and maps it back to the original input space. Here the decoder is a 3-layer MLP that maps from 8D back to 2D.

The key idea is that by forcing all information through a bottleneck (the 8-dimensional latent space), the model cannot simply memorise the input. It must discover and encode the most important structural patterns - the patterns that let it reconstruct the output faithfully. For the two-moons dataset, the most important structural pattern turns out to be which moon a point belongs to, because that governs where in the crescent arc the point sits. The latent space therefore becomes a representation where moon membership is encoded, even though the model was never told what a "moon" is.

Autoencoders are useful for unsupervised learning precisely because they are **self-supervised**: the reconstruction target is derived from the input itself. No human annotation is required. The supervision signal (minimise reconstruction error) is freely available for any dataset, no matter how large or unlabelled.

### MSE Reconstruction Loss

The autoencoder is trained by minimising **Mean Squared Error (MSE) reconstruction loss**. During each forward pass, the model takes a batch of points, compresses them through the encoder into latent vectors, and expands them back through the decoder into reconstructed 2D points. The loss is the average squared Euclidean distance between each original point and its reconstruction:

$$\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} \| \mathbf{x}_i - \hat{\mathbf{x}}_i \|^2 = \frac{1}{N} \sum_{i=1}^{N} \left[ (x_i - \hat{x}_i)^2 + (y_i - \hat{y}_i)^2 \right]$$

where $\mathbf{x}_i$ is the original point, $\hat{\mathbf{x}}_i$ is the decoder output, and $N$ is the batch size. The squared term penalises large deviations more aggressively than small ones, which encourages the model to get every point roughly right rather than tolerating a few large errors.

![MSE Reconstruction Loss](docs/assets/mse_reconstruction.png)

> **Blue circles** are original input points. **Red crosses** are decoder reconstructions. **Orange arrows** are the per-point reconstruction error. Gradient descent updates the encoder and decoder weights to shorten every orange arrow simultaneously - without any knowledge of which moon each point belongs to.

MSE was chosen over alternatives like Binary Cross-Entropy (BCE) because the data is continuous-valued and unbounded after normalisation. BCE is appropriate for binary or probability-valued outputs. L1 loss (Mean Absolute Error) was also considered but MSE is more standard for continuous reconstruction tasks and its gradient has better numerical properties near zero. Cosine similarity loss was rejected because it ignores magnitude, which matters for reconstructing position accurately.

> [!TIP]
> To observe the effect of the loss directly, run the pipeline and inspect `outputs/plots/05_reconstruction.png`. Plots generated early in training will show large orange arrow fields; plots generated after 300 epochs should show arrows so small they are nearly invisible.

### Short-Range vs Global Attention Heads

When `num_heads=4` is set, the Multi-Head Self-Attention module runs four independent attention computations in parallel. Each head first projects the input `(B, N, d_model=32)` down to a smaller `(B, N, d_k=8)` subspace using its own learned weight matrices `W_Q`, `W_K`, `W_V`. Because each head operates in a different 8-dimensional projection of the original space, different heads can specialise in discovering different types of relational patterns.

In practice, on the two-moons dataset, the learned heads tend to divide labour roughly as follows:

| # | Head Role | What It Attends To | Attention Matrix Pattern | Why It Helps |
|---|-----------|-------------------|------------------------|-------------|
| <sub>1</sub> | <sub>Short-range / local</sub> | <sub>Geometrically nearby points along the same crescent arc</sub> | <sub>High weights concentrated near the main diagonal of the N x N matrix</sub> | <sub>Encodes arc curvature and local neighbourhood membership</sub> |
| <sub>2</sub> | <sub>Global / cross-cluster</sub> | <sub>Points spread across the entire batch, potentially from both moons</sub> | <sub>Diffuse attention weights spread across many entries in each row</sub> | <sub>Encodes global dataset topology and which broad region a point lives in</sub> |
| <sub>3</sub> | <sub>Mid-range / arc-following</sub> | <sub>Points 5-20 steps away along the same arc</sub> | <sub>Off-diagonal bands parallel to the main diagonal</sub> | <sub>Captures medium-scale arc geometry beyond immediate neighbours</sub> |
| <sub>4</sub> | <sub>Class-boundary / contrast</sub> | <sub>Points near the overlap zone between the two moons</sub> | <sub>Sparse, high-magnitude weights targeting boundary-region points</sub> | <sub>Helps encoder distinguish ambiguous points near the inter-moon gap</sub> |

No head is manually assigned a role. These specialisations emerge autonomously through gradient descent. The only training signal is "reconstruct your input accurately through the 8D bottleneck". The attention heatmap plot (`outputs/plots/04_attention_heatmaps.png`) visualises these patterns directly after training. If you sort points by ground-truth label before plotting the attention matrix, block-diagonal structure appears - confirming that the model has learned moon membership purely from geometry.

> [!NOTE]
> The head role labels (short-range, global, etc.) are interpretive descriptions based on the attention weight patterns, not hard-coded behaviours. Run the full pipeline and inspect `04_attention_heatmaps.png` to verify these patterns in your specific trained model. Results may vary slightly with different random seeds.

### What Are Attention Heads in Machine Learning?

The word **head** in "multi-head attention" simply means one independent copy of the attention computation running in parallel. Think of it like having multiple reviewers each reading the same document simultaneously but highlighting different things - one marks dates, another marks names, another marks causal relationships. No reviewer is told what to highlight; they each develop their own focus because they work in their own private subspace of the embedding.

In the formula $\text{Attention}(Q, K, V)$, the matrices $Q$, $K$, $V$ are each derived by projecting the input through a learned weight matrix. With a single head, there is one set of projection weights and one attention pattern. With $H$ heads, there are $H$ independent sets of weights, so $H$ different attention patterns are computed simultaneously, each in a reduced dimension of $d_k = d\_model / H$. The results are concatenated back together and passed through one more linear layer to mix them. The total parameter count stays the same as a single-head attention with the same `d_model` - more heads does not mean more parameters, it means the same parameters are organised into more specialised groups.

The table below shows the most common head count configurations used across the ML industry and how this project compares:

| # | Model / Context | d_model | num_heads | d_k per head | Why That Config | GPU Benefit |
|---|----------------|---------|-----------|-------------|----------------|------------|
| <sub>1</sub> | <sub>**This project** (tiny, didactic)</sub> | <sub>32</sub> | <sub>4</sub> | <sub>8</sub> | <sub>Smallest stable config; 4 heads allows meaningful specialisation without overwhelming a 500-point dataset. Trains in seconds on CPU.</sub> | <sub>Negligible - model too small; GPU overhead dominates at this scale</sub> |
| <sub>2</sub> | <sub>BERT-base (NLP)</sub> | <sub>768</sub> | <sub>12</sub> | <sub>64</sub> | <sub>12 is the standard BERT config; 64-dim heads are large enough to capture complex linguistic relationships across a 512-token sequence</sub> | <sub>Strong - 12 heads run as 12 parallel batched matmuls; GPU tensor cores saturate quickly at this size</sub> |
| <sub>3</sub> | <sub>BERT-large / GPT-2 medium</sub> | <sub>1024</sub> | <sub>16</sub> | <sub>64</sub> | <sub>Maintains the 64 d_k convention while scaling capacity by widening d_model</sub> | <sub>Very strong - 16 concurrent heads fill GPU warps efficiently</sub> |
| <sub>4</sub> | <sub>GPT-3 / large LLMs</sub> | <sub>12288</sub> | <sub>96</sub> | <sub>128</sub> | <sub>Massive parallelism; each head still has a meaningful 128-dim subspace despite the huge model size</sub> | <sub>Critical - impossible to run without multi-GPU tensor parallelism; each head may live on a different device</sub> |
| <sub>5</sub> | <sub>ViT-Base (vision)</sub> | <sub>768</sub> | <sub>12</sub> | <sub>64</sub> | <sub>Directly mirrors BERT-base; vision patches treated as tokens</sub> | <sub>Strong - image patches (196 for 224x224) produce large N x N attention matrices that benefit greatly from GPU GEMM</sub> |
| <sub>6</sub> | <sub>1-head (ablation)</sub> | <sub>any</sub> | <sub>1</sub> | <sub>d_model</sub> | <sub>Baseline for ablation studies; forces the model to express all relational patterns through a single attention distribution. Typically underperforms multi-head for complex tasks.</sub> | <sub>GPU benefit is reduced since there is only one matmul chain per layer</sub> |

> [!NOTE]
> The "best" number of heads is not fixed - it depends on the task complexity, sequence length, and d_model. The practical rule of thumb is to keep $d_k = d\_model / H$ in the range 32-128. Below 8, each head has too few dimensions to learn meaningful projections. Above 256, you are better off using fewer, larger heads. For this project, `d_k=8` is at the lower boundary but works because the input dimensionality is itself only 2 and the sequences are short.

### Do GPUs Execute Heads Differently?

Yes - and this is one of the most important GPU-specific behaviours in the entire Transformer architecture. On a **CPU**, the four attention heads could be computed sequentially or in parallel using OS threads. On a **GPU**, all four heads are computed simultaneously as a single batched matrix multiplication. PyTorch internally reshapes the `(B, N, d_model)` tensor into `(B * H, N, d_k)` and calls one BLAS-level `torch.bmm` (batch matrix multiply) that the GPU executes across all CUDA cores in parallel. The GPU sees "one big matmul" rather than "four separate matmuls", which is far more efficient because it maximises occupancy of the GPU's tensor cores and avoids the kernel-launch overhead of four separate calls.

This means increasing `num_heads` from 1 to 4 adds almost no wall-clock time on a GPU (the same total compute is just reorganised into a better-shaped tensor), while on CPU it adds real sequential overhead. It also means that the `d_k` dimension matters for GPU efficiency: GPU tensor cores (introduced in Volta/A100 architecture) achieve peak throughput on matrix dimensions that are multiples of 8 or 16. A `d_k=8` is the minimum multiple-of-8 and will work, but `d_k=16` or `d_k=32` would be more efficient on modern hardware.

> [!TIP]
> **GPU check one-liner:** Before running the pipeline, verify PyTorch sees your GPU with `python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU - using CPU')"`.
> To move the model to GPU, add `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')` and `model = model.to(device)` at the top of `train_autoencoder.py`. The training loop then runs 5-15x faster depending on your hardware, which matters most when scaling up `n_samples` or `num_layers`.

---

## Tech Stack

The project is deliberately minimal in its dependencies. Each library was selected because it is the de-facto standard for its role in the Python scientific computing ecosystem, is actively maintained with stable APIs, and introduces no unnecessary complexity for the scale of this project.

| # | Library | Version | Role in This Project | Why This Over Alternatives |
|---|---------|---------|---------------------|---------------------------|
| <sub>1</sub> | <sub>Python</sub> | <sub>3.10+</sub> | <sub>Runtime; type hints, structural pattern matching, and modern `pathlib`/`dataclasses` stdlib used throughout</sub> | <sub>3.10 match statements improve CLI argument handling readability; older versions lack required type hint syntax</sub> |
| <sub>2</sub> | <sub>PyTorch</sub> | <sub>2.0+</sub> | <sub>All neural network components: model definition, forward passes, gradient computation, Adam optimiser, DataLoader</sub> | <sub>PyTorch chosen over TensorFlow/JAX for its Pythonic eager-mode debugging, vastly better research ecosystem, and cleaner `nn.Module` composition API</sub> |
| <sub>3</sub> | <sub>scikit-learn</sub> | <sub>1.3+</sub> | <sub>Classical clustering algorithms (Spectral, DBSCAN, GMM), K-Means on latents, StandardScaler normalisation, ARI/NMI evaluation metrics</sub> | <sub>The gold standard for classical ML in Python; consistent API across all estimators makes swapping algorithms trivial</sub> |
| <sub>4</sub> | <sub>NumPy</sub> | <sub>1.24+</sub> | <sub>Array operations bridging PyTorch tensors and scikit-learn estimators, PCA pre-processing for latent space visualisation</sub> | <sub>Universal intermediate format between PyTorch and scikit-learn; `.numpy()` and `torch.from_numpy()` calls are zero-copy for CPU tensors</sub> |
| <sub>5</sub> | <sub>Matplotlib</sub> | <sub>3.7+</sub> | <sub>All scatter plots, attention heatmaps, reconstruction overlays, and multi-panel figure layouts</sub> | <sub>Maximum control over plot appearance; seaborn is layered on top for colour palettes but Matplotlib handles all axes and layout</sub> |
| <sub>6</sub> | <sub>Seaborn</sub> | <sub>0.12+</sub> | <sub>Colour palette generation and statistical plot styling applied to all figures</sub> | <sub>Provides perceptually uniform colour maps (e.g. `colorblind`-safe palettes) with one line; not worth building custom palettes from scratch</sub> |
| <sub>7</sub> | <sub>Jupyter</sub> | <sub>7.0+</sub> | <sub>Interactive notebook (`notebooks/attention_clustering.ipynb`) for exploratory runs, inline visualisation, and hyperparameter iteration without CLI</sub> | <sub>Standard interactive environment for ML research; allows inline plot rendering next to code cells, which is critical for visualising attention heatmaps</sub> |

> [!TIP]
> **`torch.compile()` and GPU interaction:** PyTorch 2.0 introduced `torch.compile()`, which compiles the computation graph using TorchDynamo and TorchInductor into optimised machine code. On CPU it provides a 20-40% speedup by eliminating Python interpreter overhead and fusing operations. On a CUDA GPU the speedup is larger - typically 1.5x-3x on top of the already large GPU baseline - because the compiler can fuse multiple kernels into one launch, reducing the GPU round-trip latency that dominates for small models. To enable it, add `model = torch.compile(model)` immediately after construction in `train_autoencoder.py`. The project does not call it by default to keep the training loop debuggable in eager mode and to maintain compatibility with Python 3.10 on systems where the compiled backend may not be available.

---

## Algorithms and Formula Choices

Every algorithm in this pipeline was chosen deliberately. This section explains what each one does, what formula it uses, why it was selected, and what we considered and rejected as alternatives. Understanding these trade-offs is central to understanding the project.

### Scaled Dot-Product Self-Attention

The core operation of the Transformer encoder is scaled dot-product attention, defined as:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

where $Q$, $K$, $V$ are the query, key, and value matrices (each of shape `(B, heads, N, d_k)`), and $d_k = d\_model / num\_heads = 8$ is the per-head dimension. The $\sqrt{d_k}$ scaling factor is critical: without it, the dot products grow in magnitude proportionally to $d_k$, which pushes the softmax into a near-one-hot regime where gradients vanish and the model stops learning. Dividing by $\sqrt{d_k}$ keeps the pre-softmax logits in a regime where the gradient is usefully non-zero.

**Why self-attention over convolution or recurrence?** Convolutions (CNN encoders) impose a spatial locality bias - each output only sees a fixed kernel neighbourhood. For a 2D point cloud there is no natural grid structure and no reason to assume local neighbourhoods are most informative. Recurrence (LSTM/GRU encoders) processes points sequentially and has difficulty capturing long-range dependencies efficiently. Self-attention computes a direct relationship between every pair of points in O(N^2) time, which is affordable at N=500 and is exactly what we need: a mechanism that can attend globally or locally as the data requires.

**Why not additive (Bahdanau) attention?** Additive attention uses an MLP to compute compatibility scores: $e_{ij} = v^\top \tanh(W_1 q_i + W_2 k_j)$. It is more computationally expensive and its scaling behaviour is less well-understood than dot-product attention, which benefits from hardware-accelerated matrix multiplications and has stronger empirical backing at scale.

> [!TIP]
> **GPU note - attention is the most GPU-friendly operation in this model.** The core of scaled dot-product attention is two batched matrix multiplications: $QK^\top$ and the weighted sum of $V$. Both are dense GEMM (General Matrix-Matrix Multiply) operations, which are exactly the type of workload that GPU tensor cores are designed to maximise. On a CUDA GPU, PyTorch dispatches these through cuBLAS, achieving near-theoretical peak FLOP/s. All `num_heads` attention heads are fused into one batched call `torch.bmm` over a `(B * H, N, d_k)` tensor, meaning the GPU executes all heads in parallel with zero sequential overhead between them. This is fundamentally different from CPU execution, where heads would be processed with thread-level parallelism subject to cache contention and memory bandwidth limits.

### Pre-LayerNorm vs Post-LayerNorm

The `TransformerEncoderBlock` uses **Pre-LayerNorm** (also called Pre-LN): normalisation is applied before each sublayer rather than after. Concretely:

```
Pre-LN:  x' = x + Sublayer(LayerNorm(x))
Post-LN: x' = LayerNorm(x + Sublayer(x))
```

Post-LN is the original Vaswani et al. (2017) design. Pre-LN was introduced by Xiong et al. (2020) and has since become the dominant choice for smaller models and shorter training runs because it produces more stable gradients from the start of training. With Post-LN, the residual path passes through LayerNorm, which can cause the gradient to explode or vanish during the first few hundred iterations. Pre-LN keeps the gradient well-conditioned throughout training, which is especially important here because we only train for 300 epochs.

### GELU Activation

The feed-forward sublayer inside each Transformer block uses **GELU (Gaussian Error Linear Unit)** activation:

$$\text{GELU}(x) = x \cdot \Phi(x) \approx 0.5x\left(1 + \tanh\!\left[\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right]\right)$$

where $\Phi(x)$ is the standard Gaussian CDF. GELU was chosen over ReLU because it is smooth (differentiable everywhere, including at zero), stochastically gates inputs based on their relative magnitude, and is the standard activation used in BERT, GPT, and ViT-family Transformers. ReLU produces a hard zero for all negative inputs, which can cause "dead neurons" when weights drift into permanently negative territory. GELU's smooth gating avoids this while still providing the non-linearity needed to model complex functions.

### Adam Optimiser

Training uses **Adam (Adaptive Moment Estimation)** with default parameters `beta1=0.9`, `beta2=0.999`, `eps=1e-8`, and `lr=1e-3`. Adam maintains per-parameter exponential moving averages of both the gradient (first moment) and the squared gradient (second moment), using them to normalise each parameter update:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1-\beta_1^t} \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t} \qquad \theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Adam was chosen over plain SGD because it is self-tuning: the effective learning rate adapts per-parameter based on gradient history, making it far less sensitive to the choice of global learning rate. For a small model training for only 300 epochs, the adaptive behaviour means the model converges reliably without requiring a learning rate schedule. SGD can match or exceed Adam in generalisation on large datasets with tuned momentum and schedules, but that level of tuning is not appropriate for a didactic project.

### Spectral Clustering

Spectral Clustering constructs a similarity graph over the data, computes the graph Laplacian, extracts the top-k eigenvectors of the Laplacian, and then runs K-Means in that eigen-space. The `affinity="nearest_neighbors"` setting builds the graph by connecting each point to its 10 nearest neighbours, which naturally follows the arc topology of the two moons. The graph Laplacian eigenvectors essentially encode connectivity: points on the same connected arc get similar eigenvector representations, making K-Means trivially effective in that space.

Spectral Clustering was included as a baseline because it is the classical gold standard for non-convex cluster detection and consistently achieves near-perfect ARI on the two-moons dataset. Its weakness is computational: eigendecomposition scales as O(N^3) in the worst case, making it infeasible for datasets with tens of thousands of points.

### DBSCAN

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) defines clusters as dense regions of points separated by low-density gaps. A point is a **core point** if at least `min_samples` other points fall within radius `eps`. Core points within `eps` of each other form a cluster, and **border points** are reachable from a core point but are not core points themselves. Points that are neither core nor border are labelled as noise (`-1`).

DBSCAN was included because it requires no assumption about the number of clusters (it finds K automatically from density structure) and it follows the arc-shaped density of each moon naturally. Its weakness is parameter sensitivity: the right `eps` value depends on the data density and must be tuned empirically. The default `eps=0.3` works well for the standard two-moons noise level of 0.1.

### Gaussian Mixture Model

GMM models the data as samples drawn from a weighted sum of K multivariate Gaussian distributions, fitting parameters (means, covariances, mixture weights) by Expectation-Maximisation (EM). GMM was included deliberately because it **fails** on raw two-moons data - crescents are not Gaussian - but succeeds in the latent space where the Transformer encoder has unrolled the manifold. This contrast between raw-GMM (ARI ~0.5) and Latent-GMM (ARI ~0.80+) is one of the most instructive results the project produces. It demonstrates concretely that representation learning enables algorithms that were structurally incapable of solving a problem to become effective once they receive better features.

| # | Algorithm | Core Formula / Approach | Time Complexity | Chosen Over | Key Weakness |
|---|-----------|------------------------|----------------|-------------|-------------|
| <sub>1</sub> | <sub>Scaled Dot-Product Attention</sub> | <sub>softmax(QK^T / sqrt(d_k)) V</sub> | <sub>O(N^2 d_k) per head per layer</sub> | <sub>Additive attention, CNN encoder, LSTM encoder</sub> | <sub>Quadratic in sequence length N</sub> |
| <sub>2</sub> | <sub>Pre-LayerNorm residual</sub> | <sub>x + Sublayer(LayerNorm(x))</sub> | <sub>O(N d_model) per layer</sub> | <sub>Post-LayerNorm (original Vaswani design)</sub> | <sub>Slight accuracy gap vs Post-LN at very large scale</sub> |
| <sub>3</sub> | <sub>GELU activation</sub> | <sub>x * Phi(x), smooth gating</sub> | <sub>O(1) per element</sub> | <sub>ReLU, Swish, Mish</sub> | <sub>Slightly more compute than ReLU</sub> |
| <sub>4</sub> | <sub>Adam optimiser</sub> | <sub>Adaptive per-param lr via gradient moments</sub> | <sub>O(params) per step</sub> | <sub>SGD with momentum, AdamW, RMSProp</sub> | <sub>Can overfit faster than SGD on small datasets</sub> |
| <sub>5</sub> | <sub>MSE reconstruction loss</sub> | <sub>mean((x - x_hat)^2)</sub> | <sub>O(N d) per batch</sub> | <sub>L1 loss, BCE loss, cosine similarity loss</sub> | <sub>Sensitive to outliers due to squared term</sub> |
| <sub>6</sub> | <sub>Spectral Clustering</sub> | <sub>kNN graph + Laplacian eigenvectors + K-Means</sub> | <sub>O(N^3) eigendecomp</sub> | <sub>Kernel K-Means, normalised cuts</sub> | <sub>Does not scale to large N</sub> |
| <sub>7</sub> | <sub>DBSCAN</sub> | <sub>eps-neighbourhood density reachability</sub> | <sub>O(N log N) with kd-tree</sub> | <sub>HDBSCAN, OPTICS, MeanShift</sub> | <sub>Struggles with varying density clusters</sub> |
| <sub>8</sub> | <sub>Gaussian Mixture Model</sub> | <sub>EM on weighted Gaussian components</sub> | <sub>O(K N d^2) per EM step</sub> | <sub>Dirichlet Process GMM, K-Means alone</sub> | <sub>Assumes elliptical cluster geometry</sub> |

> [!IMPORTANT]
> The algorithm comparison table above shows **why GMM on raw data is included as a negative result**. The project would be less instructive if only methods that succeed were shown. The contrast between GMM-raw (~0.5 ARI) and Latent-GMM (~0.80+ ARI) is the single most important result: it proves the latent space is doing real work, not just passing the clustering problem along unchanged.

---

## Architecture

### Why a Transformer for 2D Clustering?

A natural question is: why use a Transformer - a sequence model designed for language - on a 2D point cloud? The answer lies in the self-attention mechanism's relational inductive bias. Unlike a simple MLP autoencoder, which processes each point in complete isolation (the output for point `i` is a function only of point `i`'s features), a Transformer encoder allows every point to attend to every other point in the batch. This means the encoder can learn that point `i` belongs to the same arc as points `j`, `k`, and `l`, and encode that relational information into the latent representation. A plain MLP encoder could not do this: it has no mechanism to compare points to each other.

Classical methods like Spectral Clustering also use pairwise relationships (via the kNN graph), but they do so in a fixed, hand-engineered way. The Transformer learns its relational weighting end-to-end from data, which makes it more flexible and generalisable. The trade-off is that it requires training data and optimisation, whereas classical methods are instant. For this project at N=500, both are fast enough that the trade-off is academic - but it would matter enormously at N=10,000,000.

### Encoder-Decoder Overview

```mermaid
flowchart TD
    A["Input Points (N, 2)"] --> B["Linear Projection\n2 dims to d_model=32"]
    B --> C["Sinusoidal Positional Encoding\nadds position signal, no learned params"]
    C --> D1["TransformerEncoderBlock 1\nMHSA + FFN + Pre-LN residuals"]
    D1 --> D2["TransformerEncoderBlock 2\nMHSA + FFN + Pre-LN residuals"]
    D2 --> E["Latent Projection\nd_model=32 to latent_dim=8"]
    E --> F["Latent Space (N, 8)\nbottleneck - where clustering happens"]
    F --> G1["MLP Decoder Layer 1\n8 to 64, GELU"]
    G1 --> G2["MLP Decoder Layer 2\n64 to 32, GELU"]
    G2 --> G3["MLP Decoder Layer 3\n32 to 2, linear output"]
    G3 --> H["Reconstructed Points (N, 2)"]

    style F fill:#f0ad4e,color:#000,stroke:#d68910
    style A fill:#5bc0de,color:#000
    style H fill:#5cb85c,color:#000
    style E fill:#d9534f,color:#fff
```

> The bottleneck (amber, centre) is where clustering is performed after training. The encoder path (blue to amber) compresses 2D input through attention layers into 8D latent vectors. The decoder path (amber to green) reconstructs 2D output from those latent vectors to generate the training signal.

### Transformer Encoder Block

Each of the two stacked `TransformerEncoderBlock` modules applies the Pre-LayerNorm variant of the Transformer encoder. The block first normalises the input, runs Multi-Head Self-Attention, and adds the result back to the input via a residual connection. It then normalises again, runs a two-layer feed-forward network with GELU activation, and adds another residual. The residual connections serve a dual purpose: they allow gradients to flow directly from the loss to early layers without passing through the attention computation (essential for stable training), and they ensure that each block only needs to learn a residual correction rather than the full transformation (which makes learning easier).

```mermaid
flowchart LR
    X["x (B, N, d_model)"] --> LN1["LayerNorm\nnormalise before attention"]
    LN1 --> MHSA["Multi-Head Self-Attention\n4 heads, d_k=8 each head"]
    MHSA --> ADD1(("+\nresidual"))
    X --> ADD1
    ADD1 --> LN2["LayerNorm\nnormalise before FFN"]
    LN2 --> FF1["Linear 32 to 64\nGELU activation"]
    FF1 --> FF2["Linear 64 to 32\nno activation"]
    FF2 --> ADD2(("+\nresidual"))
    ADD1 --> ADD2
    ADD2 --> OUT["x' (B, N, d_model)\nsame shape as input"]
```

### Multi-Head Self-Attention Internals

Self-attention computes a weighted combination of all value vectors in the sequence, where the weights are derived from pairwise query-key dot products. Multiple heads run this computation in parallel, each in its own learned subspace, giving the model the capacity to track multiple different types of relationships simultaneously.

```mermaid
flowchart TD
    IN["Input x (B, N, d_model=32)"] --> WQ["W_Q projection\n(32 x 32, weight-only)"]
    IN --> WK["W_K projection\n(32 x 32, weight-only)"]
    IN --> WV["W_V projection\n(32 x 32, weight-only)"]
    WQ --> SH1["Split into 4 heads\n(B, 4, N, d_k=8)"]
    WK --> SH2["Split into 4 heads\n(B, 4, N, d_k=8)"]
    WV --> SH3["Split into 4 heads\n(B, 4, N, d_k=8)"]
    SH1 --> SCORES["QK^T / sqrt(8)\nscaled dot-product scores (B, 4, N, N)"]
    SH2 --> SCORES
    SCORES --> SM["Softmax row-wise\nattention weights summing to 1 per row"]
    SM --> AV["Weighted sum of V\n(B, 4, N, d_k=8)"]
    SH3 --> AV
    AV --> CONCAT["Concatenate all 4 heads\n(B, N, d_model=32)"]
    CONCAT --> WO["W_O output projection\n(B, N, d_model=32)"]
```

### Full Pipeline Flow

The complete pipeline from raw data generation through metric evaluation is orchestrated by `src/main.py` and can be run with a single command.

```mermaid
flowchart LR
    A["generate_two_moons()\n500 pts, noise=0.1, seed=42"] --> B["StandardScaler\nzero-mean, unit-variance normalisation"]
    B --> C["Classical Branch\nSpectral / DBSCAN / GMM on raw X"]
    B --> D["Train Autoencoder\n300 epochs, batch=64, Adam lr=1e-3, MSE loss"]
    D --> E["Extract Latents\nencoder forward pass, (N, 8) array"]
    E --> F["Latent Clustering\nK-Means k=2 and GMM n=2 on latents"]
    C --> G["Evaluate All 5 Methods\nARI and NMI vs withheld ground-truth"]
    F --> G
    G --> H["Print Metrics Table\nto console"]
    G --> VIZ["Write 5 Plot Files\nto outputs/plots/"]
    D --> VIZ
```

### Training Loss Curve

The autoencoder trains for 300 epochs using full-batch gradient descent over mini-batches of 64 points. The loss drops steeply in the first 50 epochs as the model learns the gross structure of the data, then plateaus into a slow refinement phase. The latent space typically becomes cluster-friendly well before epoch 300; the remaining epochs refine reconstruction accuracy without significantly improving clustering quality.

```mermaid
xychart-beta
    title "Typical MSE Training Loss Curve (seed=42)"
    x-axis ["Ep 0", "Ep 50", "Ep 100", "Ep 150", "Ep 200", "Ep 250", "Ep 300"]
    y-axis "MSE Loss" 0 --> 0.5
    line [0.45, 0.18, 0.09, 0.05, 0.03, 0.02, 0.015]
```

> The steep initial drop reflects the model quickly learning that points cluster in two arcs. The long tail from epoch 100 to 300 refines fine-grained reconstruction accuracy within each arc. For clustering purposes the latent space is already useful by epoch 100, but 300 epochs ensure the representations are well-converged.

> [!TIP]
> You can reduce training to 150 epochs (`--epochs 150`) and typically still achieve ARI > 0.75 on latent clustering. This is useful when iterating quickly on hyperparameters. Use the full 300 epochs for final evaluation runs.

---

## Project Structure

The repository follows the standard Python `src/` layout, which separates importable library code from project-level files like configuration, notebooks, and outputs. The `classical/` and `model/` sub-packages are completely isolated: each has its own `__init__.py`, depends only on external libraries and `src/utils.py`, and can be imported and tested independently without loading the other sub-package.

```
unsupervised-two-moons/
├── README.md                         - this file
├── requirements.txt                  - pinned minimum dependency versions
├── .gitignore                        - excludes outputs/, __pycache__/, .venv/
├── .github/
│   ├── workflows/ci.yml              - GitHub Actions: import checks on push/PR
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   └── PULL_REQUEST_TEMPLATE.md
├── docs/
│   └── assets/                       - README images (two_moons_data.png, etc.)
├── src/
│   ├── __init__.py
│   ├── data.py                       - make_moons generation + StandardScaler
│   ├── utils.py                      - set_seed, cluster_metrics, ensure_dir
│   ├── train_autoencoder.py          - training loop, Adam, MSE loss, checkpoint
│   ├── cluster_latents.py            - latent extraction, K-Means, GMM on latents
│   ├── visualize.py                  - all 5 plot functions
│   ├── main.py                       - CLI entry point, CONFIG dict, full pipeline
│   ├── classical/
│   │   ├── __init__.py
│   │   ├── spectral.py               - SpectralClustering(affinity=nearest_neighbors)
│   │   ├── dbscan.py                 - DBSCAN(eps=0.3, min_samples=5)
│   │   └── gmm.py                   - GaussianMixture(n_components=2)
│   └── model/
│       ├── __init__.py
│       ├── attention.py              - MultiHeadSelfAttention, scaled dot-product
│       ├── transformer_block.py      - TransformerEncoderBlock, Pre-LN, GELU FFN
│       └── autoencoder.py            - TransformerAutoencoder: encode + decode
├── notebooks/
│   └── attention_clustering.ipynb   - interactive walk-through with inline plots
└── outputs/                         - generated at runtime, excluded from git
    ├── autoencoder.pt                - saved model checkpoint (state_dict)
    └── plots/
        ├── 01_original.png           - raw data scatter coloured by true label
        ├── 02_clustering.png         - 5-panel comparison of all clustering results
        ├── 03_latent_clusters.png    - PCA(2D) projection of 8D latent space
        ├── 04_attention_heatmaps.png - per-layer per-head N x N attention matrices
        └── 05_reconstruction.png     - original vs reconstructed point overlay
```

> [!NOTE]
> The `outputs/` directory is excluded from version control via `.gitignore`. Running `python src/main.py` creates it automatically. If you want to share results, copy individual plot files rather than committing the entire `outputs/` directory.

---

## Methods

Five distinct unsupervised methods are implemented and compared. Understanding why each one behaves the way it does on two-moons geometry is the core educational goal of this project.

### Classical Methods (no training required)

Classical methods operate directly on the normalised 2D input coordinates. They require no training phase, produce results in milliseconds, and have no learnable parameters. Their limitation is that they encode fixed assumptions about cluster shape or density that may not match the actual data distribution. When those assumptions align with the data (as with Spectral Clustering on moons), they work brilliantly. When they do not (as with GMM on moons), they fail structurally and no amount of hyperparameter tuning can fix the underlying mismatch.

> [!IMPORTANT]
> **GPU note - classical methods do not use the GPU.** Spectral Clustering, DBSCAN, and GMM in scikit-learn are CPU-only. scikit-learn does not have a CUDA backend. The eigendecomposition inside Spectral Clustering uses LAPACK (via NumPy/SciPy) on CPU cores. DBSCAN's kd-tree neighbour search is also CPU-bound. If you want GPU-accelerated approximate equivalents at large scale, consider RAPIDS cuML (`cuml.cluster.SpectralClustering`, `cuml.cluster.DBSCAN`) which mirrors the scikit-learn API but runs on CUDA. For this project at N=500, the CPU versions complete in under 100ms and GPU overhead would actually make them slower.

| # | Method | Core Assumption | Strength on Moons | Weakness on Moons | Typical ARI |
|---|--------|----------------|------------------|------------------|------------|
| <sub>1</sub> | <sub>Spectral Clustering</sub> | <sub>Clusters are well-connected subgraphs of the kNN similarity graph</sub> | <sub>kNN graph naturally traces each crescent arc; eigenvectors perfectly separate them</sub> | <sub>O(N^3) eigen-decomp; does not generalise to new unseen points</sub> | <sub>~1.00</sub> |
| <sub>2</sub> | <sub>DBSCAN</sub> | <sub>Clusters are dense regions separated by sparse gaps</sub> | <sub>Arc density is uniform; epsilon ball correctly captures arc neighbourhood</sub> | <sub>Requires tuned eps; fails if noise level is high enough to bridge the two arcs</sub> | <sub>~0.95</sub> |
| <sub>3</sub> | <sub>GMM (raw 2D)</sub> | <sub>Data is drawn from a mixture of K multivariate Gaussians</sub> | <sub>Works well on any elliptical blob dataset</sub> | <sub>Crescents are not Gaussian; EM converges to wrong elliptical boundaries</sub> | <sub>~0.50</sub> |

### Deep Latent Methods (Transformer encoder as feature extractor)

After the autoencoder is trained for 300 epochs, the encoder is used purely as a feature extractor: it takes the 2D input and outputs an 8-dimensional latent vector per point, with no decoding step. These latent vectors are then passed to simple clustering algorithms. The autoencoder has learned to unroll the crescent shapes into a more linearly-separable manifold, so even K-Means - which fails on the raw 2D data - becomes effective in the latent space.

| # | Method | Pipeline Steps | Why It Works | Typical ARI |
|---|--------|---------------|-------------|------------|
| <sub>4</sub> | <sub>Transformer AE + K-Means</sub> | <sub>Encode (N,2) to (N,8) latents, run K-Means k=2 on latents</sub> | <sub>Latent space linearises the manifold; K-Means Voronoi boundaries now align with moon separation</sub> | <sub>~0.80+</sub> |
| <sub>5</sub> | <sub>Transformer AE + GMM</sub> | <sub>Encode (N,2) to (N,8) latents, fit GMM n=2 on latents</sub> | <sub>Gaussian assumption is less violated in latent space; soft assignments handle boundary ambiguity</sub> | <sub>~0.80+</sub> |

> [!IMPORTANT]
> All five methods are **fully unsupervised** throughout their fitting steps. Ground-truth labels from `make_moons` are set aside before any fitting begins and are only used at the very end to compute ARI and NMI. This means the evaluation is honest: the labels serve as a post-hoc verification tool, not a training signal.

> [!NOTE]
> The gap between Latent K-Means / Latent GMM (~0.80) and Spectral Clustering (~1.00) is expected and meaningful. Spectral Clustering has a structural advantage because it directly uses the pairwise distance matrix of the raw 2D data, which happens to contain exactly the information needed to separate two crescents. The Transformer must learn this implicitly from reconstruction pressure, which is a harder problem. The fact that the learned latent space gets to ~0.80 ARI with no distance-matrix access is the impressive result.

---

## Quick Start

### Prerequisites

You need Python 3.10 or newer. A GPU is optional - the model has approximately 15,000 parameters and trains to convergence in under 30 seconds on a modern CPU. If you do have a CUDA-capable GPU, PyTorch will automatically use it once the model and data tensors are moved to the GPU device (see the GPU note below). Training time drops to 2-5 seconds on a mid-range GPU, which is only meaningful if you scale up `n_samples` or `num_layers` well beyond the defaults.

```bash
# 1. Clone the repository and enter the project directory
git clone https://github.com/hkevin01/unsupervised-two-moons.git
cd unsupervised-two-moons

# 2. Create an isolated virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows PowerShell

# 3. Install all dependencies from the pinned requirements file
pip install -r requirements.txt

# 4. Check whether PyTorch can see your GPU (optional)
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU detected - CPU will be used')"

# 5. Run the complete pipeline: generate data, train, cluster, visualise, print metrics
python src/main.py
```

> [!NOTE]
> **GPU acceleration** - The default pipeline runs on CPU and is fast enough for N=500. To enable GPU training, open `src/train_autoencoder.py` and add these two lines immediately after model construction:
> ```python
> device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
> model = model.to(device)
> ```
> Then move each batch inside the training loop with `X_batch = X_batch.to(device)`. The loss computation and backprop are identical - PyTorch handles the device routing automatically. For inference (latent extraction), the same `.to(device)` pattern applies in `cluster_latents.py`. Note that **classical methods (Spectral, DBSCAN, GMM) in scikit-learn always run on CPU** regardless of GPU availability, since scikit-learn does not use CUDA.

Outputs are written to `outputs/plots/`. The console prints a results table:

```
Method                      ARI      NMI
-----------------------------------------
Spectral Clustering       1.0000   1.0000
DBSCAN                    0.9512   0.9021
GMM (raw 2D)              0.4873   0.3941
Latent K-Means            0.8234   0.7190
Latent GMM                0.8310   0.7250
```

### Train the Autoencoder Only

If you want to iterate quickly on model hyperparameters without re-running all clustering methods each time:

```bash
python src/train_autoencoder.py \
    --epochs 300 \
    --lr 1e-3 \
    --latent_dim 8 \
    --d_model 32 \
    --num_heads 4 \
    --num_layers 2 \
    --d_ff 64
```

### Cluster Latents Only

Assumes a model checkpoint already exists at `outputs/autoencoder.pt` from a previous training run:

```bash
python src/cluster_latents.py
```

### Interactive Notebook

The Jupyter notebook walks through every step interactively with inline plots. It is the best place to experiment with attention hyperparameters and watch how the latent space evolves:

```bash
jupyter notebook notebooks/attention_clustering.ipynb
```

> [!TIP]
> Run `python src/main.py --help` to see all available CLI flags. Every key in the `CONFIG` dictionary in `main.py` has a corresponding `--flag`, so you can override any default value without editing source files. For example: `python src/main.py --epochs 500 --noise 0.2 --latent_dim 4`.

---

## Configuration Reference

The pipeline is controlled by a `CONFIG` dictionary in `src/main.py`. All keys are also exposed as CLI flags parsed by `argparse`. The tables below document every configurable option.

### Data Generation Options

| # | CLI Flag | Default | Type | Valid Range | What It Controls |
|---|----------|---------|------|------------|-----------------|
| <sub>1</sub> | <sub>`--n_samples`</sub> | <sub>500</sub> | <sub>int</sub> | <sub>> 0</sub> | <sub>Total number of 2D points to generate. Points are split 50/50 between the two moons. More points give a smoother, denser arc but increase training time and clustering memory.</sub> |
| <sub>2</sub> | <sub>`--noise`</sub> | <sub>0.1</sub> | <sub>float</sub> | <sub>[0.0, 1.0)</sub> | <sub>Standard deviation of Gaussian noise added to each point coordinate. At 0.0 the moons are perfect arcs. At 0.3+ the inter-moon gap closes and even Spectral Clustering begins to fail.</sub> |
| <sub>3</sub> | <sub>`--seed`</sub> | <sub>42</sub> | <sub>int</sub> | <sub>any int</sub> | <sub>Global random seed applied to Python random, NumPy, and PyTorch before any computation. Guarantees bit-for-bit reproducible results across runs.</sub> |

### Training Options

| # | CLI Flag | Default | Type | Valid Range | What It Controls |
|---|----------|---------|------|------------|-----------------|
| <sub>1</sub> | <sub>`--epochs`</sub> | <sub>300</sub> | <sub>int</sub> | <sub>> 0</sub> | <sub>Number of full passes over the training dataset. One epoch processes all N/batch_size mini-batches. Reducing to 150 still gives good latent structure; below 50 the model is under-trained.</sub> |
| <sub>2</sub> | <sub>`--lr`</sub> | <sub>0.001</sub> | <sub>float</sub> | <sub>(0, 0.1)</sub> | <sub>Adam learning rate (global step size scale). Values above 0.01 cause training instability on this dataset. Values below 0.0001 converge too slowly within 300 epochs.</sub> |
| <sub>3</sub> | <sub>`--batch_size`</sub> | <sub>64</sub> | <sub>int</sub> | <sub>[1, n_samples]</sub> | <sub>Number of points per mini-batch. Self-attention is O(N^2), so large batches are more expensive. At batch_size=500 (full batch) training is stable but slow on CPU; at 32 the gradient noise adds useful regularisation.</sub> |
| <sub>4</sub> | <sub>`--output_dir`</sub> | <sub>outputs</sub> | <sub>str</sub> | <sub>any path</sub> | <sub>Root directory for all generated files: model checkpoint (.pt) and plot images (.png). Created automatically if it does not exist.</sub> |

### Model Architecture Options

| # | CLI Flag | Default | Type | Constraint | What It Controls |
|---|----------|---------|------|-----------|-----------------|
| <sub>1</sub> | <sub>`--d_model`</sub> | <sub>32</sub> | <sub>int</sub> | <sub>Must be divisible by `num_heads`</sub> | <sub>Transformer embedding dimension. Every point is projected from 2D to this dimensionality before entering the Transformer blocks. Controls model capacity: 32 is sufficient for 500 points; increase to 64 for larger datasets.</sub> |
| <sub>2</sub> | <sub>`--num_heads`</sub> | <sub>4</sub> | <sub>int</sub> | <sub>Must divide `d_model` evenly</sub> | <sub>Number of parallel attention heads. Each head operates in a d_k = d_model/num_heads = 8 dimensional subspace. More heads allow more types of relational patterns to be captured simultaneously.</sub> |
| <sub>3</sub> | <sub>`--d_ff`</sub> | <sub>64</sub> | <sub>int</sub> | <sub>> 0</sub> | <sub>Hidden size of the two-layer feed-forward sublayer inside each Transformer block. Conventionally set to 2x or 4x d_model. Controls how much non-linear transformation is applied after attention.</sub> |
| <sub>4</sub> | <sub>`--num_layers`</sub> | <sub>2</sub> | <sub>int</sub> | <sub>>= 1</sub> | <sub>Number of stacked TransformerEncoderBlocks. Each additional layer allows the encoder to build more abstract representations. Two layers is sufficient for 2D data; deeper stacks risk overfitting at N=500.</sub> |
| <sub>5</sub> | <sub>`--latent_dim`</sub> | <sub>8</sub> | <sub>int</sub> | <sub>[2, d_model)</sub> | <sub>Bottleneck dimensionality. Clustering runs in this space. Must be smaller than d_model to provide a compression bottleneck. Reducing to 2 enables direct 2D latent visualisation without PCA; increasing to 16 reduces compression but may improve ARI slightly.</sub> |
| <sub>6</sub> | <sub>`--dropout`</sub> | <sub>0.0</sub> | <sub>float</sub> | <sub>[0.0, 1.0)</sub> | <sub>Dropout probability applied in attention weights and positional encoding. Disabled by default because the dataset is small (N=500) and dropout adds unnecessary variance to the latent representations. Enable (0.1-0.2) if experimenting with larger, noisier datasets.</sub> |

> [!WARNING]
> `d_model` must be exactly divisible by `num_heads` or the model constructor raises a `ValueError` immediately. For example: `--d_model 32 --num_heads 5` is invalid (32 / 5 = 6.4), while `--d_model 32 --num_heads 8` is valid (32 / 8 = 4). Always verify your combination before starting a training run.

### GPU Acceleration Reference

This table summarises which parts of the pipeline benefit from a GPU, by how much, and what you need to change in the code to enable it. The project ships CPU-only by default so it works out of the box on any machine, but GPU support is a one-line change per component.

| # | Pipeline Stage | GPU Benefit | Speedup Estimate | How to Enable | Notes |
|---|---------------|-------------|-----------------|--------------|-------|
| <sub>1</sub> | <sub>Transformer forward pass (encoder + decoder)</sub> | <sub>Very high - GEMM-heavy, fills tensor cores</sub> | <sub>5x-15x at N=500; 50x+ at N=10000</sub> | <sub>`model.to('cuda')` + `X_batch.to('cuda')` in training loop</sub> | <sub>All 4 attention heads run as one batched matmul; GPU saturates quickly</sub> |
| <sub>2</sub> | <sub>Adam gradient update</sub> | <sub>Moderate - parameter updates are element-wise</sub> | <sub>2x-5x depending on param count</sub> | <sub>Automatic once model is on GPU; PyTorch optimizer follows device</sub> | <sub>At 15k params this is fast on CPU too; GPU benefit grows with model size</sub> |
| <sub>3</sub> | <sub>MSE loss computation</sub> | <sub>Low to moderate - simple element-wise ops</sub> | <sub>2x-3x</sub> | <sub>Automatic once tensors are on GPU</sub> | <sub>Bottleneck is rarely the loss at N=500; becomes relevant at N=100000+</sub> |
| <sub>4</sub> | <sub>Latent extraction (encoder inference)</sub> | <sub>High - same GEMM as training forward pass</sub> | <sub>5x-10x</sub> | <sub>`model.to('cuda')` + `X_tensor.to('cuda')` in `cluster_latents.py`; call `.cpu().numpy()` on result before passing to scikit-learn</sub> | <sub>Must move result back to CPU before scikit-learn clustering</sub> |
| <sub>5</sub> | <sub>Spectral Clustering (scikit-learn)</sub> | <sub>None - CPU only</sub> | <sub>1x (no change)</sub> | <sub>Use RAPIDS cuML for GPU version</sub> | <sub>O(N^3) eigendecomp via LAPACK; dominant cost for N > 5000</sub> |
| <sub>6</sub> | <sub>DBSCAN (scikit-learn)</sub> | <sub>None - CPU only</sub> | <sub>1x (no change)</sub> | <sub>Use RAPIDS cuML for GPU version</sub> | <sub>kd-tree is already fast on CPU for N=500; GPU would be overkill</sub> |
| <sub>7</sub> | <sub>GMM / K-Means (scikit-learn)</sub> | <sub>None - CPU only</sub> | <sub>1x (no change)</sub> | <sub>Use RAPIDS cuML for GPU version; or `torch.cdist` for K-Means on GPU</sub> | <sub>EM steps are fast at N=500 but slow for N > 50000 without GPU</sub> |
| <sub>8</sub> | <sub>Matplotlib / Seaborn plots</sub> | <sub>None - always CPU/RAM</sub> | <sub>1x (no change)</sub> | <sub>N/A - rendering is CPU-bound by design</sub> | <sub>Plot generation is I/O bound; GPU would not help even if supported</sub> |

---

## Metrics and Typical Results

### How the Metrics Work

**Adjusted Rand Index (ARI)** measures the agreement between the predicted cluster assignments and the ground-truth labels, corrected for the agreement expected by chance. ARI = 1.0 is a perfect match between predicted and true partitioning. ARI = 0.0 is what a random partition would score on average. ARI can be slightly negative if the partition is worse than random. It is computed by counting the number of point pairs that are either in the same cluster in both assignments (true positives) or in different clusters in both (true negatives), normalised by the expected count under a hypergeometric random model.

**Normalised Mutual Information (NMI)** measures how much information the predicted clusters share with the true labels, normalised so that a perfect prediction scores 1.0 and an uninformative prediction scores 0.0. NMI is derived from information theory: $\text{NMI}(U, V) = 2 \cdot I(U;V) / (H(U) + H(V))$, where $I$ is mutual information and $H$ is entropy. NMI is symmetric and does not depend on the specific label assignments (swapping cluster 0 and cluster 1 does not change the score).

Both metrics are computed using scikit-learn's implementation and are evaluated only after all fitting is complete. The ground-truth labels are never used during fitting.

| # | Method | ARI (typical) | NMI (typical) | Interpretation |
|---|--------|--------------|--------------|---------------|
| <sub>1</sub> | <sub>Spectral Clustering</sub> | <sub>~1.00</sub> | <sub>~1.00</sub> | <sub>Near-perfect on every seed. The kNN graph with n_neighbors=10 perfectly traces each arc; the resulting Laplacian eigenvectors are trivially separated by K-Means.</sub> |
| <sub>2</sub> | <sub>DBSCAN</sub> | <sub>~0.95</sub> | <sub>~0.90</sub> | <sub>Excellent for default noise=0.1. A few boundary points near the tips of the crescents may be classified as noise or swapped; this accounts for the ~5% gap from perfect.</sub> |
| <sub>3</sub> | <sub>GMM (raw 2D)</sub> | <sub>~0.50</sub> | <sub>~0.40</sub> | <sub>Near-chance performance. EM converges to two horizontal Gaussian blobs that bisect each moon rather than separating them. This is a structural failure, not a hyperparameter issue.</sub> |
| <sub>4</sub> | <sub>Latent K-Means</sub> | <sub>~0.80+</sub> | <sub>~0.70+</sub> | <sub>Strong and consistent. The Transformer latent space unrolls the arcs enough that K-Means Voronoi boundaries correctly separate the two populations.</sub> |
| <sub>5</sub> | <sub>Latent GMM</sub> | <sub>~0.80+</sub> | <sub>~0.70+</sub> | <sub>Comparable to Latent K-Means. Soft EM assignments occasionally outperform hard K-Means centroids on seeds where a few points sit ambiguously between the two latent clusters.</sub> |

> [!NOTE]
> Exact numbers vary with the random seed. The values shown are representative for `--seed 42` with default hyperparameters. The key observation is the **ordering**: Spectral > DBSCAN >> GMM-raw, and Latent-methods >> GMM-raw, conclusively demonstrating that the learned representation enables algorithms that were structurally incapable of solving the problem on raw coordinates.

---

## Visualisations Produced

Running the full pipeline writes five PNG files to `outputs/plots/`. Each plot is designed to answer a specific question about what the algorithm is doing.

| # | File | What It Shows | Question It Answers |
|---|------|--------------|-------------------|
| <sub>1</sub> | <sub>`01_original.png`</sub> | <sub>Scatter plot of the raw normalised 2D data coloured by ground-truth class label. Includes axis labels showing the normalised coordinate ranges.</sub> | <sub>"What does the raw input look like? Can a human see the two clusters?" - establishes the geometric baseline</sub> |
| <sub>2</sub> | <sub>`02_clustering.png`</sub> | <sub>A 5-panel side-by-side comparison of all clustering method results. Each panel shows the same 500 points coloured by the predicted cluster assignment for that method, with the ARI score in the title.</sub> | <sub>"How well does each method separate the two moons visually? Where does each method fail?" - the core comparison figure</sub> |
| <sub>3</sub> | <sub>`03_latent_clusters.png`</sub> | <sub>The 8-dimensional latent vectors projected down to 2D via PCA, coloured by cluster assignment from latent K-Means. Includes the explained-variance ratio of the first two principal components.</sub> | <sub>"Did the encoder actually unroll the crescents into a separable representation?" - validates the latent space hypothesis</sub> |
| <sub>4</sub> | <sub>`04_attention_heatmaps.png`</sub> | <sub>A grid of N x N attention weight matrices, one panel per layer per head (2 layers x 4 heads = 8 panels). Each cell shows how strongly query point i attends to key point j, averaged over the batch.</sub> | <sub>"What relational structure did the model learn? Does it attend within moons or across moons?" - the most interpretable output</sub> |
| <sub>5</sub> | <sub>`05_reconstruction.png`</sub> | <sub>Original 2D points (circles) overlaid with decoder reconstructions (crosses), connected by arrows showing the per-point error. The total MSE is reported in the title.</sub> | <sub>"Did training converge? Is the decoder producing accurate reconstructions?" - validates that the latent code retains sufficient information</sub> |

> [!TIP]
> The attention heatmap (`04_attention_heatmaps.png`) is the most intellectually rich output. Before plotting, sort the points by their ground-truth label (moon 0 first, then moon 1). With this ordering, well-trained heads show a clear block-diagonal pattern in the N x N attention matrix: each point attends strongly to points on its own moon and weakly to points on the opposite moon. This block structure emerges entirely from reconstruction pressure - the model was never told anything about moon membership.

---

## API Reference

<details>
<summary><strong>Click to expand the full API reference for all public functions and classes</strong></summary>

---

### `src/data.py`

#### `generate_two_moons(n_samples, noise, random_state) -> tuple[np.ndarray, np.ndarray, torch.Tensor]`

Generates the two-moons dataset using `sklearn.datasets.make_moons` and applies `StandardScaler` normalisation (zero mean, unit variance per feature dimension). Returns three objects: `X_np` (float32 NumPy array, shape `(N, 2)`), `y_np` (int NumPy array, shape `(N,)`, values 0 or 1), and `X_tensor` (float32 PyTorch tensor, shape `(N, 2)`).

The normalisation step is essential because all downstream components - neural network weight initialisers, K-Means distance calculations, and DBSCAN epsilon thresholds - are sensitive to feature scale. A feature with a larger raw range would dominate Euclidean distances unfairly if normalisation were skipped.

**Parameters:**
- `n_samples` (int, default 500) - Total number of points; split 50/50 between the two arcs
- `noise` (float, default 0.1) - Gaussian noise standard deviation applied to each coordinate
- `random_state` (int, default 42) - Seed for the scikit-learn random generator

**Raises:** `ValueError` if `n_samples <= 0`

---

### `src/model/attention.py`

#### `class MultiHeadSelfAttention(nn.Module)`

Implements scaled dot-product multi-head self-attention as described in Vaswani et al. (2017), "Attention Is All You Need". The projection matrices `W_Q`, `W_K`, `W_V` are bias-free linear layers, which is a common convention in Transformer implementations that marginally reduces parameter count without affecting model quality.

**Constructor parameters:**
- `d_model` (int) - Total embedding dimension; must be divisible by `num_heads`
- `num_heads` (int) - Number of parallel attention heads; each head uses `d_k = d_model // num_heads` dimensions
- `dropout` (float, default 0.1) - Dropout probability applied to attention weights before the V multiplication

**`forward(x, return_weights=False)`**
- `x`: `FloatTensor` of shape `(B, N, d_model)` where B is batch size, N is sequence length
- `return_weights`: if `True`, returns a tuple `(out, attn_weights)` where `attn_weights` has shape `(B, num_heads, N, N)`
- Returns: `out: FloatTensor (B, N, d_model)` - the attended output with the same shape as the input

**Raises:** `ValueError` at construction if `d_model % num_heads != 0`

---

### `src/model/transformer_block.py`

#### `class TransformerEncoderBlock(nn.Module)`

A single Pre-LayerNorm Transformer encoder block. Contains one `MultiHeadSelfAttention` sublayer and one two-layer feed-forward network sublayer, both surrounded by residual connections. The feed-forward network uses GELU activation in the hidden layer and no activation in the output layer.

**Constructor parameters:**
- `d_model` (int) - Embedding dimension (must be consistent with attention layer)
- `num_heads` (int) - Passed through to the inner `MultiHeadSelfAttention` module
- `d_ff` (int, default 64) - Hidden layer size of the feed-forward network
- `dropout` (float, default 0.1) - Applied in both attention and feed-forward sublayers

**`forward(x, return_weights=False)`**
- `x`: `FloatTensor (B, N, d_model)`
- Returns: `x_out: FloatTensor (B, N, d_model)` - same shape as input, enabling stacking of multiple blocks

---

### `src/model/autoencoder.py`

#### `class TransformerAutoencoder(nn.Module)`

The full encoder-decoder model. The encoder consists of a linear input projection, sinusoidal positional encoding, N stacked `TransformerEncoderBlock` modules, and a final linear projection to `latent_dim`. The decoder is a 3-layer MLP (`latent_dim -> 64 -> 32 -> input_dim`) with GELU activations in the first two layers.

**Constructor parameters:**
- `input_dim` (int, default 2) - Raw input feature dimension
- `d_model` (int, default 32) - Transformer embedding dimension
- `num_heads` (int, default 4) - Attention heads per block
- `d_ff` (int, default 64) - FFN hidden size
- `num_layers` (int, default 2) - Number of stacked encoder blocks
- `latent_dim` (int, default 8) - Bottleneck dimensionality
- `dropout` (float, default 0.1) - Dropout probability

**`encode(x, return_weights=False) -> tuple`**
- `x`: `FloatTensor (B, N, input_dim)`
- Returns: `latent: FloatTensor (B, N, latent_dim)` and optionally `all_weights: list[Tensor]` (one per encoder block)

**`decode(z) -> torch.Tensor`**
- `z`: `FloatTensor (B, N, latent_dim)`
- Returns: `FloatTensor (B, N, input_dim)` - reconstruction of the original input

**`forward(x, return_weights=False) -> tuple`**
- Returns: `(reconstruction, latent)` or `(reconstruction, latent, all_weights)` depending on `return_weights`

---

### `src/train_autoencoder.py`

#### `train(args) -> TransformerAutoencoder`

Runs the full training loop. Constructs a `TransformerAutoencoder` from `args`, wraps the dataset in a `DataLoader` with shuffling, and runs `args.epochs` epochs of Adam optimisation with MSE loss. Prints the current loss every 50 epochs. Saves the final model `state_dict` to `{args.output_dir}/autoencoder.pt` and returns the trained model in eval mode.

**Key implementation details:** The `DataLoader` uses `drop_last=False` so no data is wasted on the final partial batch. The model is moved to CPU explicitly before saving to ensure the checkpoint is portable.

---

### `src/cluster_latents.py`

#### `extract_latents(model, X_tensor) -> np.ndarray`

Sets the model to eval mode, disables gradient computation with `torch.no_grad()`, runs a single encoder forward pass on the full dataset, and returns the latent representation as a float32 NumPy array of shape `(N, latent_dim)`. The batch dimension is squeezed out before returning.

#### `cluster_latents(latents, method='kmeans', n_clusters=2, random_state=42) -> np.ndarray`

Applies the specified clustering algorithm to the `(N, latent_dim)` latent array. `method='kmeans'` uses `sklearn.cluster.KMeans` with `n_init=10` restarts. `method='gmm'` uses `sklearn.mixture.GaussianMixture` with full covariance matrices. Returns an integer label array of shape `(N,)` with values in `[0, n_clusters-1]`.

---

### `src/utils.py`

#### `set_seed(seed: int) -> None`

Sets random seeds for Python's built-in `random` module, NumPy's global random state, `torch.manual_seed`, and `torch.cuda.manual_seed_all`. Call this at the start of any experiment to ensure reproducibility across all libraries.

#### `cluster_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict`

Computes and returns `{'ARI': float, 'NMI': float}` using `sklearn.metrics.adjusted_rand_score` and `normalized_mutual_info_score` respectively. Both functions are label-permutation invariant, meaning swapping which cluster is labelled 0 vs 1 does not change the score.

#### `ensure_dir(path: str) -> None`

Creates the directory at `path` including all missing parent directories. Equivalent to `os.makedirs(path, exist_ok=True)`. Does not raise an error if the directory already exists.

---

### `src/visualize.py`

All plot functions accept a `save_path: str` keyword argument. When provided, the figure is saved at the given path using `plt.savefig(save_path, dpi=150, bbox_inches='tight')` and the plot is not displayed interactively. When `save_path` is `None`, the figure is shown via `plt.show()`.

| # | Function | Output Description | Key Arguments |
|---|----------|--------------------|--------------|
| <sub>1</sub> | <sub>`plot_original(X, y, save_path=None)`</sub> | <sub>Scatter of raw normalised data coloured by ground-truth label. Two-panel: unlabelled (training view) and labelled (evaluation view).</sub> | <sub>`save_path` str or None</sub> |
| <sub>2</sub> | <sub>`plot_clustering_results(X, results, save_path=None)`</sub> | <sub>Multi-panel comparison showing all clustering assignments side-by-side with ARI in each panel title.</sub> | <sub>`results` dict of `{method_name: label_array}`</sub> |
| <sub>3</sub> | <sub>`plot_latent_space(latents, labels, save_path=None)`</sub> | <sub>PCA projection of the 8D latent space down to 2D, coloured by cluster assignment. Explained variance shown in axis labels.</sub> | <sub>`latents` (N, latent_dim) array; `labels` (N,) int array</sub> |
| <sub>4</sub> | <sub>`plot_attention_heatmap(weights, save_path=None)`</sub> | <sub>Grid of attention weight matrices, one panel per (layer, head) combination. Uses a sequential colour map with high contrast for sparse patterns.</sub> | <sub>`weights` list of tensors from `encode(return_weights=True)`</sub> |
| <sub>5</sub> | <sub>`plot_reconstruction(X, X_recon, save_path=None)`</sub> | <sub>Original points (circles) overlaid with reconstructions (crosses) connected by error arrows. Total MSE printed in the title.</sub> | <sub>`X` and `X_recon` both (N, 2) float32 arrays</sub> |

</details>

---

## CI Pipeline

The project uses GitHub Actions to run automated checks on every push and pull request to the `master` branch. The workflow is defined in `.github/workflows/ci.yml` and tests across a matrix of Python versions to verify compatibility.

```mermaid
flowchart LR
    PUSH["git push / PR opened"] --> TRIGGER["GitHub Actions triggered"]
    TRIGGER --> PY310["Python 3.10 runner"]
    TRIGGER --> PY311["Python 3.11 runner"]
    PY310 --> INSTALL["pip install -r requirements.txt"]
    PY311 --> INSTALL
    INSTALL --> IMPORT["Import verification:\nsrc, src.data, src.model,\nsrc.classical, src.utils"]
    IMPORT --> PASS["All imports succeed\nCI status: green"]
    IMPORT --> FAIL["ImportError raised\nCI status: red, blocks merge"]
```

The CI steps executed in each runner are:

1. Check out the repository at the current commit
2. Set up the specified Python version using `actions/setup-python`
3. Install all dependencies from `requirements.txt` using `pip install --upgrade`
4. Verify that all public modules import without errors using `python -c "import src; import src.data; ..."` style checks
5. Report pass/fail status back to the pull request

> [!IMPORTANT]
> The CI pipeline does **not** run a full training pass. A complete training run requires either a GPU runner (paid) or several minutes on a CPU runner, which is disproportionate for a simple import check. Import verification is sufficient to catch the most common categories of errors: missing dependencies, broken `__init__.py` re-exports, Python syntax errors, and circular import bugs. If you add a new dependency, update `requirements.txt` and verify CI passes before merging.

---

## Requirements

All dependencies are pinned with minimum versions in `requirements.txt`. The table below explains why each version lower bound was chosen and what breaking change it protects against.

| # | Package | Min Version | Why This Lower Bound |
|---|---------|------------|---------------------|
| <sub>1</sub> | <sub>torch</sub> | <sub>2.0.0</sub> | <sub>PyTorch 2.0 introduced stable `torch.compile()` support, fixed several autograd edge cases in complex model graphs, and stabilised the `nn.MultiheadAttention` weight layout. Earlier versions have subtle tensor serialisation differences that affect checkpoint portability.</sub> |
| <sub>2</sub> | <sub>numpy</sub> | <sub>1.24.0</sub> | <sub>Fixes multiple type-promotion edge cases (NEP 50) that affect the `float32` vs `float64` behaviour of `StandardScaler.fit_transform`. Earlier NumPy may silently upcast to `float64`, causing a dtype mismatch when converting to PyTorch tensors.</sub> |
| <sub>3</sub> | <sub>scikit-learn</sub> | <sub>1.3.0</sub> | <sub>The default value of `n_components` in `SpectralClustering` changed in 1.3 to match `n_clusters`, fixing a latent bug where the eigenvector count was wrong for two-class problems with certain affinity settings.</sub> |
| <sub>4</sub> | <sub>matplotlib</sub> | <sub>3.7.0</sub> | <sub>The subfigure and mosaic layout API used in the multi-panel clustering comparison plot was stabilised in 3.7. Earlier versions may silently produce incorrect panel spacing or fail with a `NotImplementedError`.</sub> |
| <sub>5</sub> | <sub>seaborn</sub> | <sub>0.12.0</sub> | <sub>The `color_palette()` API and the way seaborn registers its styles with Matplotlib was substantially reworked in 0.12. The `colorblind`-safe palette used in this project requires 0.12+.</sub> |
| <sub>6</sub> | <sub>jupyter</sub> | <sub>1.0.0</sub> | <sub>Meta-package that pins compatible versions of `notebook`, `ipykernel`, `ipywidgets`, and `jupyter_client`. Installing this instead of individual components avoids dependency conflicts in the Jupyter stack.</sub> |
| <sub>7</sub> | <sub>notebook</sub> | <sub>7.0.0</sub> | <sub>Notebook 7.0 switched to the JupyterLab-based rendering engine which fixes inline plot rendering issues that affected Matplotlib figures with `bbox_inches='tight'` in notebook 6.x.</sub> |

---

## License

This project is released under the [MIT License](LICENSE). You are free to use, modify, and distribute it for any purpose - commercial or non-commercial - with attribution. If you use this codebase as a starting point for research or a course project, a citation or acknowledgement is appreciated but not required.
