"""Contextual Block (CAD contribution #1).

A *parameter-free* stochastic spatio-temporal block applied to the visual
features before the cross-attention stage. Its job is to keep the visual
regions that are most relevant to the query (improving Spatial-level
alignment with the audio stream) while zeroing out the rest, which also
reduces the size of the visual feature map and therefore the network's
compute (see Table 1 of the supplementary material).

Reference: Nadeem et al., "CAD - Contextual Multi-modal Alignment for
Dynamic AVQA", WACV 2024 -- Section 3.3 and Algorithm 1.

Algorithm 1 (visual branch), reproduced:

    if training then                       # sample 80% of v features
        f_m <- Mean(v, dim=c)              # c = channel
        M   <- Mask(f_m, th = Max(f_m) * 0.9)
        C_f <- sigmoid(f_m)                # contextual features
        R   <- Random(C_f, M, select_prob = 0.9)
        v   <- v * R
    end if

The constants are exposed as configurable arguments:

* ``feature_select_prob`` (paper: 80%, supp. Fig. 2) -- fraction of spatial
  tokens that are routed *through* the block; the remaining tokens are left
  untouched.
* ``threshold_ratio`` (paper: 0.9) -- ``th = max(f_m) * threshold_ratio``.
  ``M`` is 1 where ``f_m <= th`` and 0 on the highest-activation locations
  (the paper's "values greater than threshold th to be zero, otherwise one").
* ``mask_prob`` (paper: 90%, supp. Fig. 3) -- fraction of the selected
  locations whose gate is zeroed out for robustness.

The block holds **no learnable parameters** and is an identity at eval time.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ContextualBlock(nn.Module):
    """Parameter-free stochastic contextual gating of visual features.

    Expects visual features shaped ``[..., N, C]`` where ``N`` is the number of
    spatial tokens (e.g. 14x14=196 ViT patch tokens, optionally including a
    time axis in the leading dims) and ``C`` is the channel dimension. Returns
    a tensor of identical shape.
    """

    def __init__(
        self,
        feature_select_prob: float = 0.8,
        mask_prob: float = 0.9,
        threshold_ratio: float = 0.9,
    ) -> None:
        super().__init__()
        if not 0.0 < feature_select_prob <= 1.0:
            raise ValueError("feature_select_prob must be in (0, 1]")
        if not 0.0 <= mask_prob <= 1.0:
            raise ValueError("mask_prob must be in [0, 1]")
        if not 0.0 < threshold_ratio <= 1.0:
            raise ValueError("threshold_ratio must be in (0, 1]")
        self.feature_select_prob = feature_select_prob
        self.mask_prob = mask_prob
        self.threshold_ratio = threshold_ratio

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"feature_select_prob={self.feature_select_prob}, "
            f"mask_prob={self.mask_prob}, threshold_ratio={self.threshold_ratio}"
        )

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        # The block only acts during training; at inference it is a no-op, so
        # the network sees the full (deterministic) visual feature map.
        if not self.training:
            return v
        if v.dim() < 2:
            raise ValueError(f"expected visual features of shape [..., N, C], got {tuple(v.shape)}")

        # f_m: mean over the channel dimension -> spatial activation map [..., N]
        f_m = v.mean(dim=-1)

        # M: 1 where activation is below the (per-sample) threshold, 0 on the
        # strongest activations (th = max(f_m) * threshold_ratio).
        max_per_sample = f_m.amax(dim=-1, keepdim=True)
        th = max_per_sample * self.threshold_ratio
        M = (f_m <= th).to(v.dtype)

        # C_f: soft contextual gate via sigmoid attention.
        C_f = torch.sigmoid(f_m)

        # R = Random(C_f, M, select_prob): per location, stochastically pick
        # either the soft contextual gate C_f or the hard non-contextual mask M.
        choose_cf = (torch.rand_like(f_m) < 0.5).to(v.dtype)
        R = choose_cf * C_f + (1.0 - choose_cf) * M

        # Mask out `mask_prob` of the selected locations to zero (robustness /
        # complexity reduction).
        keep = (torch.rand_like(f_m) >= self.mask_prob).to(v.dtype)
        R = R * keep

        # Only `feature_select_prob` of the spatial tokens are routed through
        # the block; the rest pass straight through (gate = 1).
        routed = (torch.rand_like(f_m) < self.feature_select_prob).to(v.dtype)
        gate = routed * R + (1.0 - routed) * 1.0

        return v * gate.unsqueeze(-1)
