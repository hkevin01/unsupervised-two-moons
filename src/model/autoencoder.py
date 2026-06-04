"""
# ID: AE-001
# Requirement: Transformer-based autoencoder for the 2-moons 2D dataset.
# Purpose: Learn a compressed latent representation via self-attention encoding
#          and MLP decoding, enabling manifold-aware clustering.
# References: Vaswani 2017; standard autoencoder design.
"""

import torch
import torch.nn as nn
import math
from src.model.transformer_block import TransformerEncoderBlock


class PositionalEncoding(nn.Module):
    """
    # ID: PE-001
    # Purpose: Add sinusoidal positional encoding to the token sequence.
    # Inputs: x - FloatTensor (B, N, d_model)
    # Outputs: FloatTensor (B, N, d_model) with positional signal added.
    # Preconditions: N <= max_len.
    # Side Effects: None - encoding is fixed (not learned).
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerAutoencoder(nn.Module):
    """
    # ID: AE-CLASS-001
    # Purpose: Full autoencoder: input projection -> pos encoding -> N Transformer
    #          blocks -> latent projection -> MLP decoder -> 2D reconstruction.
    # Inputs: x - FloatTensor (B, N, 2) point cloud
    # Outputs:
    #   recon   - FloatTensor (B, N, 2) reconstruction
    #   latent  - FloatTensor (B, N, latent_dim) compressed representation
    # Preconditions: d_model % num_heads == 0.
    """

    def __init__(
        self,
        input_dim: int = 2,
        d_model: int = 32,
        num_heads: int = 4,
        d_ff: int = 64,
        num_layers: int = 2,
        latent_dim: int = 8,
        dropout: float = 0.1,
    ):
        """
        # ID: AE-INIT-001
        # Inputs:
        #   input_dim  - raw feature dimension (int, default 2 for 2D points)
        #   d_model    - transformer embedding dim (int)
        #   num_heads  - attention heads (int, divides d_model)
        #   d_ff       - FFN hidden size (int)
        #   num_layers - number of stacked Transformer blocks (int)
        #   latent_dim - bottleneck dimension (int)
        #   dropout    - dropout probability (float)
        # Failure Modes: ValueError from MultiHeadSelfAttention if d_model % num_heads != 0.
        """
        super().__init__()

        # --- Encoder ---
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        self.encoder_blocks = nn.ModuleList(
            [TransformerEncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.latent_proj = nn.Linear(d_model, latent_dim)

        # --- Decoder ---
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.GELU(),
            nn.Linear(d_model, input_dim),
        )

    def encode(self, x: torch.Tensor, return_weights: bool = False):
        """
        # ID: AE-ENCODE-001
        # Purpose: Project input -> positional encoding -> transformer blocks -> latent.
        # Inputs:
        #   x              - FloatTensor (B, N, input_dim)
        #   return_weights - if True return list of attention weight tensors per layer
        # Outputs:
        #   latent        - FloatTensor (B, N, latent_dim)
        #   (opt) weights - list of FloatTensor (B, heads, N, N), one per layer
        """
        h = self.pos_enc(self.input_proj(x))
        all_weights = []
        for block in self.encoder_blocks:
            if return_weights:
                h, w = block(h, return_weights=True)
                all_weights.append(w)
            else:
                h = block(h)
        latent = self.latent_proj(h)
        if return_weights:
            return latent, all_weights
        return latent

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        # ID: AE-DECODE-001
        # Purpose: Map latent codes back to input space.
        # Inputs: latent - FloatTensor (B, N, latent_dim)
        # Outputs: recon - FloatTensor (B, N, input_dim)
        """
        return self.decoder(latent)

    def forward(self, x: torch.Tensor):
        """
        # ID: AE-FWD-001
        # Purpose: Full encode + decode forward pass.
        # Inputs: x - FloatTensor (B, N, input_dim)
        # Outputs: recon - FloatTensor (B, N, input_dim), latent - FloatTensor (B, N, latent_dim)
        """
        latent = self.encode(x)
        recon = self.decode(latent)
        return recon, latent
