"""
# ID: ATTN-001
# Requirement: Implement scaled dot-product multi-head self-attention.
# Purpose: Core attention mechanism for the Transformer autoencoder encoder.
# References: Vaswani et al. 2017, "Attention Is All You Need".
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """
    # ID: ATTN-CLASS-001
    # Purpose: Multi-head self-attention layer with optional attention weight return.
    # Inputs: x - FloatTensor (B, N, d_model)
    # Outputs: out - FloatTensor (B, N, d_model), attn_weights - FloatTensor (B, heads, N, N)
    # Preconditions: d_model % num_heads == 0
    # Failure Modes: Raises ValueError if d_model not divisible by num_heads.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        # ID: ATTN-INIT-001
        # Inputs:
        #   d_model   - embedding dimension (int, must be divisible by num_heads)
        #   num_heads - number of attention heads (int, >= 1)
        #   dropout   - attention dropout probability (float, [0,1))
        # Failure Modes: ValueError if d_model % num_heads != 0.
        """
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        # ID: ATTN-SPLIT-001
        # Purpose: Reshape (B, N, d_model) -> (B, heads, N, d_k) for parallel heads.
        # Inputs: x - FloatTensor (B, N, d_model)
        # Outputs: FloatTensor (B, num_heads, N, d_k)
        """
        B, N, _ = x.shape
        x = x.view(B, N, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        """
        # ID: ATTN-FWD-001
        # Purpose: Compute multi-head self-attention and optional weight matrix.
        # Inputs:
        #   x              - FloatTensor (B, N, d_model)
        #   return_weights - if True also return attention weight tensor
        # Outputs:
        #   out          - FloatTensor (B, N, d_model)
        #   attn_weights - FloatTensor (B, heads, N, N) only if return_weights=True
        # Preconditions: x.dim() == 3, x.shape[-1] == d_model.
        # Side Effects: dropout applied during training.
        """
        Q = self._split_heads(self.W_q(x))
        K = self._split_heads(self.W_k(x))
        V = self._split_heads(self.W_v(x))

        scale = math.sqrt(self.d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights_dropped = self.dropout(attn_weights)

        context = torch.matmul(attn_weights_dropped, V)
        B, H, N, dk = context.shape
        context = context.transpose(1, 2).contiguous().view(B, N, self.d_model)

        out = self.W_o(context)

        if return_weights:
            return out, attn_weights
        return out
