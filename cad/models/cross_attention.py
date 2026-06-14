"""Cross-Attention Block / CAB (CAD contribution #3).

Three of these blocks are chained to balance the audio and visual information
on the Semantic level. Reference: Nadeem et al., WACV 2024 -- Section 3.5 and
Algorithm 2.

Algorithm 2, reproduced:

    CAB(k, v, q):
        f_a  <- Multi_Headed_Attention(q, k, v)
        fc1  <- FC(f_a)        # fully connected (512, 512)
        r1   <- relu(fc1)
        fc2  <- FC(r1)         # fully connected (512, 512)
        r2   <- relu(fc2)
        f_f  <- f_a + r2       # residual add
        f_n  <- norm(f_f)      # LayerNorm
        return f_n
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionBlock(nn.Module):
    """A single CAB: multi-head cross-attention + 2-layer FFN + residual + norm.

    All tensors are ``batch_first`` shaped ``[B, L, dim]``. The query length of
    the output equals the query length of the input.
    """

    def __init__(self, dim: int = 512, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # f_a = Multi_Headed_Attention(q, k, v)
        f_a, _ = self.attn(query, key, value, key_padding_mask=key_padding_mask, need_weights=False)
        # FFN: FC -> ReLU -> FC -> ReLU
        r1 = F.relu(self.fc1(f_a))
        r2 = F.relu(self.fc2(r1))
        # residual add + LayerNorm
        f_f = f_a + r2
        f_n = self.norm(f_f)
        return f_n
