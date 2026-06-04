"""
# ID: TBLOCK-001
# Requirement: Implement a single Transformer encoder block (attention + FFN + LayerNorm).
# Purpose: Stacked building block for the self-attention autoencoder encoder.
# References: Vaswani et al. 2017.
"""

import torch
import torch.nn as nn
from src.model.attention import MultiHeadSelfAttention


class TransformerEncoderBlock(nn.Module):
    """
    # ID: TBLOCK-CLASS-001
    # Purpose: Pre-LayerNorm Transformer block with residual connections.
    # Inputs: x - FloatTensor (B, N, d_model)
    # Outputs: x - FloatTensor (B, N, d_model)
    # Preconditions: d_model % num_heads == 0; d_ff > 0.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        """
        # ID: TBLOCK-INIT-001
        # Inputs:
        #   d_model   - embedding dimension (int)
        #   num_heads - attention heads (int)
        #   d_ff      - feed-forward hidden size (int)
        #   dropout   - dropout probability (float)
        """
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        """
        # ID: TBLOCK-FWD-001
        # Purpose: Apply pre-norm self-attention + residual, then pre-norm FFN + residual.
        # Inputs:
        #   x              - FloatTensor (B, N, d_model)
        #   return_weights - propagate attention weight return
        # Outputs:
        #   x     - FloatTensor (B, N, d_model)
        #   (opt) attn_weights - FloatTensor (B, heads, N, N)
        # Side Effects: dropout applied during training.
        """
        if return_weights:
            attn_out, attn_weights = self.attn(self.norm1(x), return_weights=True)
            x = x + attn_out
            x = x + self.ff(self.norm2(x))
            return x, attn_weights

        attn_out = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x
